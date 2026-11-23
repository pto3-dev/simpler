"""Hardware qualification of the ordinary compiler/assembly/runtime boundary."""

import argparse
import ctypes
import json
from pathlib import Path

import pypto.language as pl
import torch
import torch_npu  # noqa: F401 -- registers the NPU backend before the test allocates tensors.
from pypto.ir import CompiledProgram
from pypto.ir.compile import compile as ir_compile
from pypto.pypto_core.passes import RuntimeKind
from pypto.runtime.device_runner import _compile_and_assemble
from simpler.task_interface import (
    CallConfig,
    ChipStorageTaskArgs,
    ChipTensor,
    ChipWorker,
    DataType,
    scalar_to_uint64,
)
from simpler_setup.runtime_builder import RuntimeBuilder


@pl.program
class DependentAdd:
    @pl.function(type=pl.FunctionType.InCore)
    def add(
        self,
        x: pl.Tensor[[16, 16], pl.FP32],
        y: pl.Tensor[[16, 16], pl.FP32],
        out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
        alpha: pl.Scalar[pl.FP32],
    ) -> pl.Tensor[[16, 16], pl.FP32]:
        a = pl.load(x, [0, 0], [16, 16])
        b = pl.load(y, [0, 0], [16, 16])
        out = pl.store(pl.add(pl.add(a, b), alpha), [0, 0], out)
        return out

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(
        self,
        x: pl.Tensor[[32, 16], pl.FP32],
        y: pl.Tensor[[16, 16], pl.FP32],
        out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
        alpha: pl.Scalar[pl.FP32],
    ) -> pl.Tensor[[16, 16], pl.FP32]:
        view = pl.slice(x, [16, 16], [16, 0])
        temporary = pl.create_tensor([16, 16], dtype=pl.FP32)
        temporary, producer = pl.spmd_submit(
            self.add, view, y, temporary, alpha, core_num=1, allow_early_resolve=True
        )
        out, consumer = pl.spmd_submit(self.add, temporary, y, out, alpha, core_num=1, deps=[producer])
        return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--existing-artifact", action="store_true")
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--device-dispatch", action="store_true")
    args = parser.parse_args()
    out_dir, reused = args.output_dir.resolve(), args.existing_artifact
    if not reused and out_dir.exists():
        raise FileExistsError(
            f"Fresh compilation requires a new output directory: {out_dir}"
        )
    if reused:
        compiled = CompiledProgram.from_dir(out_dir)
    else:
        compiled = ir_compile(
            DependentAdd,
            platform="a1",
            runtime=RuntimeKind.HOST_BUILD_GRAPH,
            output_dir=str(out_dir),
            dump_passes=False,
        )
    print("COMPILED", compiled.output_dir, flush=True)
    target, name, _ = _compile_and_assemble(out_dir, "a1")
    assert name == "host_build_graph"
    print("ASSEMBLED", flush=True)
    if args.compile_only:
        print(
            json.dumps(
                {
                    "standard_compile": True,
                    "existing_source_artifact": reused,
                    "standard_assembly": True,
                    "runtime": name,
                    "hardware_executed": False,
                }
            ),
            flush=True,
        )
        return
    torch.npu.set_device(0)
    bins = RuntimeBuilder("a1").get_binaries(name, build=True)
    x = torch.arange(512, dtype=torch.float32, device="npu").reshape(32, 16)
    y = torch.full((16, 16), 3, dtype=torch.float32, device="npu")
    output = torch.empty_like(y)
    arguments = ChipStorageTaskArgs()
    for tensor in (x, y, output):
        arguments.add_tensor(
            ChipTensor.make(
                tensor.data_ptr(), tuple(tensor.shape), DataType.FLOAT32, True
            )
        )
    arguments.add_scalar(scalar_to_uint64(ctypes.c_float(0.5)))
    worker = ChipWorker()
    graph = None
    run = None
    worker.init(0, bins, borrowed_context_generation=28102026)
    try:
        handle = worker.register_callable(target)
        missing_scalar = ChipStorageTaskArgs()
        for tensor in (x, y, output):
            missing_scalar.add_tensor(
                ChipTensor.make(
                    tensor.data_ptr(), tuple(tensor.shape), DataType.FLOAT32, True
                )
            )
        try:
            worker.prepare_graph_run(handle, missing_scalar, CallConfig())
        except RuntimeError:
            pass
        else:
            raise AssertionError("missing scalar was admitted")
        strided_source = torch.zeros((32, 32), dtype=torch.float32, device="npu")
        strided_arguments = ChipStorageTaskArgs()
        for tensor in (strided_source, y, output):
            strided_arguments.add_tensor(
                ChipTensor.make(
                    tensor.data_ptr(), tuple(tensor.shape), DataType.FLOAT32, True
                )
            )
        strided_arguments.add_scalar(scalar_to_uint64(ctypes.c_float(0.5)))
        try:
            worker.prepare_graph_run(handle, strided_arguments, CallConfig())
        except RuntimeError:
            pass
        else:
            raise AssertionError("noncontiguous leaf layout was admitted")
        run = worker.prepare_graph_run(handle, arguments, CallConfig())
        nodes, edges = worker.recorded_graph_plan(run)
        assert len(nodes) == 2 and edges == [1]
        assert [node.function_id for node in nodes] == [0, 0]
        assert [node.block_count for node in nodes] == [1, 1]
        assert [node.wait_count for node in nodes] == [0, 1]
        assert [node.fanout_begin for node in nodes] == [0, 1]
        assert [node.fanout_count for node in nodes] == [1, 0]
        assert [node.early_resolve for node in nodes] == [1, 0]
        assert nodes[0].argument_slots and nodes[1].argument_slots
        assert nodes[0].argument_slots != nodes[1].argument_slots
        mailbox = None
        if args.device_dispatch:
            import os
            from simpler_setup.a1_dependency_graph import build_dependency_root
            from simpler_setup.a1_host_build_graph import dependency_dispatcher_images

            root_image, functions = build_dependency_root(
                out_dir, Path(os.environ["PTO_ISA_ROOT"]), out_dir / "dependency-root"
            )
            dispatcher, inner = dependency_dispatcher_images(bins)
            try:
                worker.prepare_dependency_graph(run, root_image, [999], dispatcher, inner)
            except RuntimeError:
                pass
            else:
                raise AssertionError("unknown root function ID was admitted")
            mailbox = worker.prepare_dependency_graph(run, root_image, functions, dispatcher, inner)
            try:
                worker.prepare_dependency_graph(run, root_image, functions, dispatcher, inner)
            except RuntimeError:
                pass
            else:
                raise AssertionError("duplicate dependency preparation was admitted")

        def check_dispatch(previous_epoch):
            if mailbox is None:
                return previous_epoch
            raw = ctypes.create_string_buffer(128)
            worker.copy_from(ctypes.addressof(raw), mailbox[0], 128)
            import struct
            epoch, done_epoch, abort_epoch = struct.unpack_from("<3Q", raw.raw, 40)
            status, completed, early = struct.unpack_from("<3I", raw.raw, 64)
            assert epoch > previous_epoch and done_epoch == epoch and abort_epoch != epoch
            assert status == 2 and completed == 2 and early == 1
            return epoch

        stream = torch.npu.current_stream()
        worker.enqueue_graph_run(run, stream.npu_stream)
        torch.npu.synchronize()
        print(
            "NUMERICAL_PROBE",
            output.cpu()[0, :8].tolist(),
            (x[16:] + 2 * y + 1).cpu()[0, :8].tolist(),
            flush=True,
        )
        assert torch.equal(output.cpu(), (x[16:] + 2 * y + 1).cpu()), (
            "ordinary execution differs"
        )
        epoch = check_dispatch(0)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            worker.enqueue_graph_run(run, torch.npu.current_stream().npu_stream)
        for value in (1, 7, -4):
            x.fill_(value)
            graph.replay()
            torch.npu.synchronize()
            assert torch.equal(output.cpu(), torch.full((16, 16), value + 7)), (
                "graph replay differs"
            )
            epoch = check_dispatch(epoch)
        del graph
        graph = None
        if args.device_dispatch:
            # A second prepared run shares the worker's dispatcher session but
            # owns different temporary tensors, mailbox storage and replay epochs.
            second = worker.prepare_graph_run(handle, arguments, CallConfig())
            try:
                second_mailbox = worker.prepare_dependency_graph(
                    second, root_image, functions, dispatcher, inner
                )
            except BaseException:
                worker.finalize_graph_run(second)
                raise
            first = run
            worker.finalize_graph_run(first)
            run = second
            assert second_mailbox[0] != mailbox[0]
            mailbox = second_mailbox
            try:
                worker.recorded_graph_plan(first)
            except RuntimeError:
                pass
            else:
                raise AssertionError("finalized first dependency run remained accessible")
            x.fill_(15)
            worker.enqueue_graph_run(run, stream.npu_stream)
            torch.npu.synchronize()
            assert torch.equal(output.cpu(), torch.full((16, 16), 22))
            epoch = check_dispatch(0)
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                worker.enqueue_graph_run(run, torch.npu.current_stream().npu_stream)
            for value in (9, -8, 1):
                x.fill_(value)
                graph.replay()
                torch.npu.synchronize()
                assert torch.equal(output.cpu(), torch.full((16, 16), value + 7))
                epoch = check_dispatch(epoch)
            del graph
            graph = None
        print(
            json.dumps(
                {
                    "standard_compile": True,
                    "existing_source_artifact": reused,
                    "standard_assembly": True,
                    "runtime": name,
                    "dependent_kernels": 2,
                    "runtime_allocated_intermediate": True,
                    "contiguous_offset_view_exact": True,
                    "scalar_forwarding_exact": True,
                    "missing_scalar_refused": True,
                    "noncontiguous_leaf_refused": True,
                    "ordinary_exact": True,
                    "graph_replay_exact": 3,
                    "recorded_plan_exact": True,
                    "explicit_and_creator_dependency_deduplicated": True,
                    "producer_early_resolve_preserved": True,
                    "owned_device_dependency_dispatch": args.device_dispatch,
                    "device_dispatch_ordinary_and_replays": 8 if args.device_dispatch else 0,
                    "serial_prepared_dependency_runs": 2 if args.device_dispatch else 0,
                }
            ),
            flush=True,
        )
    finally:
        if graph is not None:
            del graph
        if run is not None:
            worker.finalize_graph_run(run)
            try:
                worker.recorded_graph_plan(run)
            except RuntimeError:
                pass
            else:
                raise AssertionError("finalized artifact plan was accessible")
        worker.finalize()
    host_x, host_y = x.cpu(), y.cpu()
    host_output = torch.zeros_like(host_y)
    compiled(host_x, host_y, host_output, ctypes.c_float(0.5))
    assert torch.equal(host_output, host_x[16:] + 2 * host_y + 1), (
        "CompiledProgram entry differs"
    )
    print("COMPILED_PROGRAM_PUBLIC_ENTRY_EXACT", flush=True)


if __name__ == "__main__":
    main()
