# Copyright (c) PyPTO Contributors.
# SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
"""Real artifact composition, child retention and changing-input ACL graph replay."""

import gc
import importlib.util
import os
import struct
import sys
import uuid
from pathlib import Path

import pytest
import torch
from torch_npu import npu

from pypto.ir.compile import compile as ir_compile
from pypto.runtime.device_runner import _compile_and_assemble
from simpler.task_interface import ArgDirection, ChipCallable, ChipStorageTaskArgs, ChipTensor, ChipWorker, DataType
from simpler_setup.a1_dependency_graph import build_dependency_root_group
from simpler_setup.a1_host_build_graph import dependency_dispatcher_images
from simpler_setup.runtime_builder import RuntimeBuilder


@pytest.fixture(scope="module")
def group_artifacts(tmp_path_factory):
    from pypto.pypto_core.passes import RuntimeKind

    directory = tmp_path_factory.mktemp("a1-dependency-group")
    artifacts, targets = [], []
    for index, scale in enumerate([1, 2]):
        leaf = directory / f"leaf_{index}.cpp"
        leaf.write_text(
            '#include <pto/pto-inst.hpp>\n#include "tensor.h"\n'
            'extern "C" __global__ AICORE void Entry(__gm__ int64_t *args) {\n'
            ' auto *a = reinterpret_cast<__gm__ Tensor *>(args[0]);\n'
            ' auto *b = reinterpret_cast<__gm__ Tensor *>(args[1]);\n'
            ' auto *o = reinterpret_cast<__gm__ Tensor *>(args[2]);\n'
            ' auto *x = reinterpret_cast<__gm__ volatile float *>(a->buffer.addr);\n'
            ' auto *y = reinterpret_cast<__gm__ volatile float *>(b->buffer.addr);\n'
            ' auto *z = reinterpret_cast<__gm__ volatile float *>(o->buffer.addr);\n'
            ' unsigned offset = get_block_idx() * 256;\n'
            ' for (unsigned lane = 0; lane < 256; ++lane)\n'
            f'  z[o->start_offset + offset + lane] = x[a->start_offset + offset + lane] + {scale}.0f * y[b->start_offset + offset + lane];\n'
            '}\n'
        )
        declaration = directory / f"program_{index}.py"
        annotation = "pl.InOut[pl.Tensor[[2048], pl.FP32]]"
        declaration.write_text(
            'import pypto.language as pl\n@pl.program\nclass GroupFragment:\n'
            f'    @pl.function(type=pl.FunctionType.AIC, external_source={str(leaf)!r})\n'
            f'    def leaf(self, a: {annotation}, b: {annotation}, o: {annotation}) -> pl.Tensor[[2048], pl.FP32]: ...\n'
            '    @pl.function(type=pl.FunctionType.Orchestration)\n'
            f'    def main(self, a: {annotation}, b: {annotation}, o: {annotation}):\n'
            '        unused, token = pl.spmd_submit(self.leaf, a, b, o, core_num=8, allow_early_resolve=True)\n'
        )
        spec = importlib.util.spec_from_file_location(f"a1_group_fragment_{index}", declaration)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        output = directory / f"compiled_{index}"
        ir_compile(module.GroupFragment, platform="a1", runtime=RuntimeKind.HOST_BUILD_GRAPH,
                   output_dir=str(output), dump_passes=False, skip_ptoas=True)
        target, runtime, _ = _compile_and_assemble(output, "a1", isa_source_root=os.environ["PTO_ISA_ROOT"])
        assert runtime == "host_build_graph"
        artifacts.append(output)
        targets.append(target)
    image, mappings = build_dependency_root_group(artifacts, Path(os.environ["PTO_ISA_ROOT"]), directory / "root")
    return targets, image, mappings


@pytest.mark.parametrize("captured", [False, True], ids=["ordinary", "graph-replay"])
def test_a1_dependency_group_device(group_artifacts, captured):
    targets, image, mappings = group_artifacts
    npu.set_device(0)
    worker = ChipWorker()
    binaries = RuntimeBuilder("a1").get_binaries("host_build_graph")
    worker.init(0, binaries, borrowed_context_generation=(uuid.uuid4().int & (2**64 - 1)) or 1)
    handles, runs, graph = [], [], None
    inputs = torch.arange(2048, dtype=torch.float32, device="npu")
    other = torch.full_like(inputs, 3)
    middle, outputs = torch.empty_like(inputs), torch.empty_like(inputs)

    def arguments(*tensors):
        result = ChipStorageTaskArgs()
        for tensor in tensors:
            result.add_tensor(ChipTensor.make(tensor.data_ptr(), tuple(tensor.shape), DataType.FLOAT32, True))
        return result

    try:
        for target in targets:
            handles.append(worker.register_callable(target))
        handles.append(worker.register_callable(ChipCallable.build(
            [ArgDirection.INOUT], "DependencyGroupRoot", image, [], "a1.static_graph.v1")))
        runs.append(worker.prepare_graph_run(handles[0], arguments(inputs, other, middle)))
        runs.append(worker.prepare_graph_run(handles[1], arguments(middle, other, outputs)))
        runs.append(worker.prepare_graph_run(handles[2], arguments(inputs)))
        dispatcher, inner = dependency_dispatcher_images(binaries)
        count = max(case for mapping in mappings for case in mapping.values()) + 1
        # Rejection leaves both parent and children usable for a valid retry.
        with pytest.raises(RuntimeError, match="failed with code"):
            worker.prepare_dependency_graph_group(runs[-1], [runs[0], runs[0]], mappings, count, dispatcher, inner)
        with pytest.raises(RuntimeError, match="failed with code"):
            worker.prepare_dependency_graph_group(runs[-1], runs[:-1], mappings, count + 1, dispatcher, inner)
        address, size = worker.prepare_dependency_graph_group(runs[-1], runs[:-1], mappings, count, dispatcher, inner)
        with pytest.raises(RuntimeError):
            worker.finalize_graph_run(runs[0])
        with pytest.raises(RuntimeError):
            worker.unregister_callable(handles[0])
        stream = torch.npu.Stream()
        stream.wait_stream(torch.npu.current_stream())

        def enqueue():
            worker.enqueue_graph_run(runs[-1], torch.npu.current_stream().npu_stream)

        if captured:
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=stream):
                enqueue()
        previous = 0
        for offset in [3, 19, -7, 11]:
            expected = torch.arange(2048, dtype=torch.float32) + offset
            with torch.npu.stream(stream):
                inputs.copy_(expected)
                graph.replay() if captured else enqueue()
            stream.synchronize()
            assert torch.equal(outputs.cpu(), expected + 9)
            # Read device telemetry only outside capture and all timed regions.
            import ctypes
            host = ctypes.create_string_buffer(size)
            acl = ctypes.CDLL("libascendcl.so")
            acl.aclrtMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
            assert acl.aclrtMemcpy(host, size, address, size, 2) == 0
            epoch, done, abort, status, completed, early = struct.unpack_from("<QQQIII", host.raw, 40)
            assert epoch > previous and done == epoch and abort == 0 and status == 2 and completed == 2
            assert early == 1
            previous = epoch
    finally:
        if graph is not None:
            graph.reset()
            del graph
            gc.collect()
        torch.npu.synchronize()
        for run in reversed(runs):
            worker.finalize_graph_run(run)
        for handle in reversed(handles):
            worker.unregister_callable(handle)
        worker.finalize()


@pytest.fixture(scope="module", params=[(1, False), (2, False), (2, True)],
                ids=["word-v1", "leased-v2", "leased-v2-gated-control"])
def per_core_group_artifacts(tmp_path_factory, request):
    from pypto.pypto_core.passes import RuntimeKind
    from simpler_setup.a1_per_core_graph import build_per_core_dependency_root_group

    command_version, defer_gate_control = request.param
    directory = tmp_path_factory.mktemp("a1-per-core-owned-group")
    artifacts, targets = [], []
    for index, (scale, blocks) in enumerate(((1, 4), (2, 8))):
        declaration = directory / f"fragment_{index}.py"
        declaration.write_text(
            "import pypto.language as pl\n@pl.program\nclass TypedFragment:\n"
            "    @pl.function(type=pl.FunctionType.InCore)\n"
            "    def leaf(self, a: pl.Tensor[[8, 256], pl.FP32], b: pl.Tensor[[8, 256], pl.FP32], "
            "o: pl.InOut[pl.Tensor[[8, 256], pl.FP32]]) -> pl.Tensor[[8, 256], pl.FP32]:\n"
            "        logical = pl.tile.get_block_idx()\n"
            "        count = pl.tile.get_block_num()\n"
            "        source = pl.tensor.view(a, shape=[1, 2048])\n"
            "        other = pl.tensor.view(b, shape=[1, 2048])\n"
            "        output = pl.tensor.view(o, shape=[1, 2048])\n"
            f"        if count == {blocks}:\n"
            f"            for part in pl.range({blocks}):\n"
            "                if logical == part:\n"
            f"                    x = pl.tile.load(source, [0, part * {2048 // blocks}], [1, {2048 // blocks}])\n"
            f"                    y = pl.tile.load(other, [0, part * {2048 // blocks}], [1, {2048 // blocks}])\n"
            f"                    z = pl.tile.add(x, pl.tile.muls(y, {scale}.0))\n"
            f"                    pl.tile.store(z, [0, part * {2048 // blocks}], output)\n"
            "        return o\n"
            "    @pl.function(type=pl.FunctionType.Orchestration)\n"
            "    def main(self, a: pl.InOut[pl.Tensor[[8, 256], pl.FP32]], "
            "b: pl.InOut[pl.Tensor[[8, 256], pl.FP32]], "
            "o: pl.InOut[pl.Tensor[[8, 256], pl.FP32]]):\n"
            f"        unused, token = pl.spmd_submit(self.leaf, a, b, o, core_num={blocks}, allow_early_resolve=True)\n"
        )
        spec = importlib.util.spec_from_file_location(f"a1_typed_group_fragment_{index}", declaration)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        output = directory / f"compiled_{index}"
        ir_compile(module.TypedFragment, platform="a1", runtime=RuntimeKind.HOST_BUILD_GRAPH,
                   output_dir=str(output), dump_passes=False)
        target, runtime, _ = _compile_and_assemble(output, "a1", isa_source_root=os.environ["PTO_ISA_ROOT"])
        assert runtime == "host_build_graph"
        artifacts.append(output)
        targets.append(target)
    image, mappings, kinds = build_per_core_dependency_root_group(
        artifacts, Path(os.environ["PTO_ISA_ROOT"]), directory / "root",
        command_version=command_version, defer_gate_control=defer_gate_control)
    import json
    metadata = json.loads((directory / "root/per_core_root.json").read_bytes())
    assert metadata["command_version"] == command_version
    assert metadata["defer_gate_control"] is defer_gate_control
    assert kinds == [1, 1]
    return targets, image, mappings, kinds, command_version


@pytest.mark.parametrize("profile", [False, True], ids=["normal", "chip-swimlane"])
@pytest.mark.parametrize("captured", [False, True], ids=["ordinary", "graph-replay"])
def test_a1_per_core_owned_group_device(per_core_group_artifacts, captured, profile, tmp_path):
    targets, image, mappings, kinds, command_version = per_core_group_artifacts
    npu.set_device(0)
    worker = ChipWorker()
    binaries = RuntimeBuilder("a1").get_binaries("host_build_graph")
    worker.init(0, binaries, borrowed_context_generation=(uuid.uuid4().int & (2**64 - 1)) or 1)
    handles, runs, graph = [], [], None
    inputs = torch.arange(2048, dtype=torch.float32, device="npu").reshape(8, 256)
    other = torch.full_like(inputs, 3)
    middle, outputs = torch.empty_like(inputs), torch.empty_like(inputs)

    def arguments(*tensors):
        result = ChipStorageTaskArgs()
        for tensor in tensors:
            result.add_tensor(ChipTensor.make(tensor.data_ptr(), tuple(tensor.shape), DataType.FLOAT32, True))
        return result

    try:
        for target in targets:
            handles.append(worker.register_callable(target))
        handles.append(worker.register_callable(ChipCallable.build(
            [ArgDirection.INOUT], "DependencyGroupRoot", image, [],
            "a1.per_core.leased.v2" if command_version == 2 else "a1.static_graph.v1")))
        runs.append(worker.prepare_graph_run(handles[0], arguments(inputs, other, middle)))
        runs.append(worker.prepare_graph_run(handles[1], arguments(middle, other, outputs)))
        runs.append(worker.prepare_graph_run(handles[2], arguments(inputs)))
        from simpler_setup.a1_host_build_graph import per_core_dispatcher_images
        dispatcher, inner = per_core_dispatcher_images(binaries)
        count = max(case for mapping in mappings for case in mapping.values()) + 1
        # Rejection leaves both parent and children usable for a valid retry.
        with pytest.raises(RuntimeError, match="failed with code"):
            worker.prepare_dependency_graph_group(runs[-1], [runs[0], runs[0]], mappings, count, dispatcher, inner, logical_task_kinds=kinds)
        with pytest.raises(RuntimeError, match="failed with code"):
            worker.prepare_dependency_graph_group(runs[-1], runs[:-1], mappings, count + 1, dispatcher, inner, logical_task_kinds=kinds + [1])
        address, size = worker.prepare_dependency_graph_group(runs[-1], runs[:-1], mappings, count, dispatcher, inner, logical_task_kinds=kinds)

        profile_buffer = None
        if profile:
            from simpler.task_interface import CallConfig
            config = CallConfig()
            config.enable_chip_swimlane = 4
            config.output_prefix = str(tmp_path / "native")
            profile_buffer = worker.prepare_chip_swimlane(runs[-1], config)
            with pytest.raises(RuntimeError):
                worker.prepare_chip_swimlane(runs[-1], config)
        with pytest.raises(RuntimeError):
            worker.finalize_graph_run(runs[0])
        with pytest.raises(RuntimeError):
            worker.unregister_callable(handles[0])
        stream = torch.npu.Stream()
        stream.wait_stream(torch.npu.current_stream())

        def enqueue():
            worker.enqueue_graph_run(runs[-1], torch.npu.current_stream().npu_stream)

        if captured:
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=stream):
                enqueue()
        previous = 0
        for offset in [3, 19, -7, 11]:
            expected = torch.arange(2048, dtype=torch.float32).reshape(8, 256) + offset
            with torch.npu.stream(stream):
                inputs.copy_(expected)
                graph.replay() if captured else enqueue()
            stream.synchronize()
            assert torch.equal(outputs.cpu(), expected + 9)
            # Read device telemetry only outside capture and all timed regions.
            import ctypes
            host = ctypes.create_string_buffer(size)
            acl = ctypes.CDLL("libascendcl.so")
            acl.aclrtMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
            assert acl.aclrtMemcpy(host, size, address, size, 2) == 0
            from simpler_setup.a1_per_core_graph import decode_per_core_status
            status = decode_per_core_status(host.raw)
            assert status["epoch"] > previous and status["done"] == status["epoch"] and status["abort"] == 0
            assert status["status"] == 2 and status["completed"] == status["tasks"] == 2
            assert status["completed_parts"] == status["parts"] == 12
            assert status["command_version"] == command_version
            assert status["cores"] == 8 and status["functions"] == 2 and status["edges"] == 1
            assert 0 < status["early_parts"] <= 8

            if profile_buffer:
                from simpler_setup.tools.a1_native_chip_swimlane import export_chip_swimlane
                profile_address, profile_size = profile_buffer
                profile_host = ctypes.create_string_buffer(profile_size)
                assert acl.aclrtMemcpy(profile_host, profile_size, profile_address, profile_size, 2) == 0
                deps = {"runtime": "host_build_graph", "tasks": [
                    {"task_id": str(i), "scope": "auto", "early_dispatch": True,
                     "kernel_ids": [mappings[i][0], -1, -1], "block_num": blocks, "args": []}
                    for i, blocks in enumerate((4, 8))],
                    "edges": [{"pred": "0", "succ": "1"}], "tensors": []}
                names = {"callable_id_to_name": {str(mappings[i][0]): f"leaf_{i}" for i in range(2)}}
                exported = export_chip_swimlane(profile_host.raw, deps, names, tmp_path / "native")
                assert exported["metadata"]["run_epoch"] == status["epoch"]
                assert len(exported["aicore_tasks"]) == 12
            previous = status["epoch"]
    finally:
        if graph is not None:
            graph.reset()
            del graph
            gc.collect()
        torch.npu.synchronize()
        for run in reversed(runs):
            worker.finalize_graph_run(run)
        for handle in reversed(handles):
            worker.unregister_callable(handle)
        worker.finalize()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
