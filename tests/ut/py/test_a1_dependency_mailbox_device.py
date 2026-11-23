# Copyright (c) PyPTO Contributors.
# SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
"""A1 AICPU dependency dispatch, cross-core visibility and captured replay."""

import ctypes
import hashlib as _gm_hashlib
import json as _gm_json
import gc
import os
import struct
import subprocess
import uuid
from pathlib import Path

import pypto.language as pl
import pytest
from pypto import backend as _gm_backend
from pypto.backend import BackendType as _gm_BackendType
from pypto.runtime import RunConfig as _gm_RunConfig
from pypto.runtime import a1_runner as _gm_runner
import torch
from torch_npu import npu

from pypto.runtime.kernel_compiler import KernelCompiler
from simpler.task_interface import (
    ArgDirection,
    ChipCallable,
    ChipStorageTaskArgs,
    ChipTensor,
    ChipWorker,
    DataType,
)
from simpler_setup.a1_device_program_codegen import (
    compose_dependency_root,
    compose_leaf,
)
from simpler_setup.a1_kernel_plan import A1KernelPlan
from simpler_setup.runtime_builder import RuntimeBuilder


@pytest.fixture(scope="module", params=["dma", "scalar-cache"])
def dependency_images(tmp_path_factory, request):
    root = Path(__file__).resolve().parents[3]
    directory = tmp_path_factory.mktemp("a1-dependency-mailbox-device")
    source = directory / "leaf.cpp"
    original = Path(__file__).with_name("kernels").joinpath("a1_static_graph_add.cpp")
    if request.param == "scalar-cache":
        # Direct GM scalar loads/stores exercise cached cross-core visibility.
        # Volatile prevents the compiler from replacing this scene with DMA.
        source.write_text(
            '#include <pto/pto-inst.hpp>\n#include "tensor.h"\n'
            'extern "C" __global__ AICORE void ScalarCacheAdd(__gm__ int64_t *args) {\n'
            "    auto *source = reinterpret_cast<__gm__ Tensor *>(args[0]);\n"
            "    auto *other = reinterpret_cast<__gm__ Tensor *>(args[1]);\n"
            "    auto *output = reinterpret_cast<__gm__ Tensor *>(args[2]);\n"
            "    auto *x = reinterpret_cast<__gm__ volatile float *>(source->buffer.addr);\n"
            "    auto *y = reinterpret_cast<__gm__ volatile float *>(other->buffer.addr);\n"
            "    auto *z = reinterpret_cast<__gm__ volatile float *>(output->buffer.addr);\n"
            "    const unsigned offset = get_block_idx() * 256;\n"
            "    for (unsigned lane = 0; lane < 256; ++lane)\n"
            "        z[output->start_offset + offset + lane] =\n"
            "            x[source->start_offset + (offset + lane + 256) % 2048] +\n"
            "            y[other->start_offset + offset + lane];\n"
            "}\n"
        )
    else:
        source.write_text(
            original.read_text().replace(
                "source->start_offset + offset",
                "source->start_offset + ((offset + 256) % 2048)",
            )
        )
    compiler = KernelCompiler("a1")

    def compile_kernel(path, name):
        build = directory / name
        build.mkdir()
        return compiler.compile_incore(
            str(path),
            core_type="aic",
            runtime_name="host_build_graph",
            extra_include_dirs=[str(root / "src/a1/runtime/host_build_graph/runtime")],
            pto_isa_root=os.environ["PTO_ISA_ROOT"],
            build_dir=str(build),
        )

    leaf_image = compile_kernel(source, "leaf")
    body, includes = compose_leaf(source, [], 0)
    root_source = directory / "root.cpp"
    root_source.write_text(compose_dependency_root([body], includes))
    root_image = compile_kernel(root_source, "root")
    cann = Path(os.environ["ASCEND_HOME_PATH"])
    common = root / "src/common"
    runtime = root / "src/a1/runtime/host_build_graph/runtime"
    hcc = cann / "tools/hcc/bin/aarch64-target-linux-gnu-g++"
    inner = directory / "dependency-aicpu.so"
    dispatcher = directory / "dispatcher.so"
    host = directory / "host.so"
    commands = [
        [
            str(hcc),
            "-shared",
            "-fPIC",
            "-std=c++17",
            "-O2",
            f"-I{runtime}",
            str(root / "src/a1/platform/onboard/aicpu/dependency_dispatcher.cpp"),
            "-o",
            str(inner),
        ],
        [
            str(hcc),
            "-shared",
            "-fPIC",
            "-std=c++17",
            "-O2",
            f"-I{common}",
            str(common / "aicpu_loader/device/aicpu_dispatcher.cpp"),
            "-ldl",
            "-o",
            str(dispatcher),
        ],
        [
            "c++",
            "-shared",
            "-fPIC",
            "-std=c++17",
            "-O2",
            f"-I{runtime}",
            f"-I{common}",
            f"-I{common / 'task_interface'}",
            f"-I{common / 'log/include'}",
            f"-I{common / 'platform/include'}",
            f"-I{common / 'platform/include/host'}",
            f"-I{common / 'platform/include/common'}",
            f"-I{common / 'worker'}",
            f"-I{cann / 'include'}",
            f"-I{cann / 'pkg_inc'}",
            f"-I{cann / 'pkg_inc/runtime'}",
            f"-I{cann / 'pkg_inc/runtime/runtime'}",
            str(Path(__file__).with_name("kernels") / "a1_dependency_mailbox_host.cpp"),
            str(common / "aicpu_loader/host/load_aicpu_op.cpp"),
            str(common / "log/host_log.cpp"),
            str(common / "log/unified_log_host.cpp"),
            f"-L{cann / 'lib64'}",
            "-lascendcl",
            "-lruntime",
            "-ldl",
            "-lpthread",
            "-o",
            str(host),
        ],
    ]
    for command in commands:
        result = subprocess.run(command, capture_output=True, text=True)
        assert result.returncode == 0, result.stdout + result.stderr
    library = ctypes.CDLL(str(host))
    library.DependencyWireBytes.argtypes = [ctypes.c_uint32, ctypes.c_uint32]
    library.DependencyWireBytes.restype = ctypes.c_uint64
    library.DependencyPrepareWire.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_uint32,
    ]
    library.DependencyLoaderCreate.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    library.DependencyLoaderEnqueue.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint64,
    ]
    library.DependencyLoaderClose.argtypes = [ctypes.c_void_p]
    return leaf_image, root_image, library, dispatcher.read_bytes(), inner.read_bytes()


@pytest.mark.parametrize("captured", [False, True], ids=["ordinary", "graph-replay"])
def test_a1_dependency_mailbox_device(dependency_images, captured):
    leaf_image, root_image, loader, dispatcher, inner = dependency_images
    npu.set_device(0)
    inputs = torch.arange(2048, dtype=torch.float32, device="npu")
    other = torch.full_like(inputs, 3)
    outputs = [torch.empty_like(inputs) for _ in range(4)]
    plan = A1KernelPlan(leaf_image)
    bindings = []
    current = inputs
    for output in outputs:
        bindings.append(plan.prepare(current, other, output, blocks=8))
        current = output
    plan.close()
    worker = ChipWorker()
    worker.init(
        0,
        RuntimeBuilder("a1").get_binaries("static_graph"),
        borrowed_context_generation=(uuid.uuid4().int & (2**64 - 1)) or 1,
    )
    handles, children, root, handle, graph = [], [], None, ctypes.c_void_p(), None
    aux = torch.npu.Stream()
    try:
        leaf = ChipCallable.build(
            [ArgDirection.INOUT] * 3, "leaf", leaf_image, [], "a1.static_graph.v1"
        )
        handles.append(worker.register_callable(leaf))
        target = ChipCallable.build(
            [ArgDirection.INOUT],
            "DependencyModelRoot",
            root_image,
            [],
            "a1.static_graph.v1",
        )
        handles.append(worker.register_callable(target))
        addresses = []
        for binding in bindings:
            arguments, blocks = binding.to_chip_arguments()
            assert blocks == 8
            children.append(worker.prepare_graph_run(handles[0], arguments))
            address, cores = worker.static_graph_binding(children[-1])
            assert cores == 8
            addresses.append(address)
        # A non-monotonic DAG forces the AICPU to choose 3 -> 1 -> 0 -> 2.
        tasks = struct.pack(
            "<24I",
            0,
            1,
            1,
            8,
            1,
            0,
            1,
            1,
            1,
            8,
            1,
            0,
            2,
            0,
            1,
            8,
            0,
            0,
            2,
            1,
            0,
            8,
            1,
            0,
        )
        edges = struct.pack("<3I", 2, 0, 1)
        invocations = b"".join(
            struct.pack("<QII", addresses[i], 0, 0) for i in (2, 1, 3, 0)
        )
        wire_bytes = loader.DependencyWireBytes(4, 3)
        wire_storage = ctypes.create_string_buffer(wire_bytes + 127)
        wire_cpu = (ctypes.c_char * wire_bytes).from_buffer(
            wire_storage, -ctypes.addressof(wire_storage) % 128
        )
        assert (
            loader.DependencyPrepareWire(
                wire_cpu, len(wire_cpu), tasks, 4, edges, 3, invocations, 1
            )
            == 0
        )
        wire = torch.frombuffer(wire_cpu, dtype=torch.int32).clone().to("npu")
        arguments = ChipStorageTaskArgs()
        arguments.add_tensor(
            ChipTensor.make(wire.data_ptr(), tuple(wire.shape), DataType.INT32, True)
        )
        root = worker.prepare_graph_run(handles[-1], arguments)
        worker.pin_static_graph_children(root, children)
        torch.npu.synchronize()
        assert (
            loader.DependencyLoaderCreate(
                aux.npu_stream,
                0,
                dispatcher,
                len(dispatcher),
                inner,
                len(inner),
                ctypes.byref(handle),
            )
            == 0
        )

        def enqueue():
            stream = torch.npu.current_stream()
            aux.wait_stream(stream)
            assert (
                loader.DependencyLoaderEnqueue(handle, aux.npu_stream, wire.data_ptr())
                == 0
            )
            worker.enqueue_graph_run(root, stream.npu_stream)
            stream.wait_stream(aux)

        stream = torch.npu.Stream()
        stream.wait_stream(torch.npu.current_stream())
        if captured:
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=stream):
                enqueue()
        previous_epoch = 0
        for offset in (3, 19, -7, 11):
            expected = torch.arange(2048, dtype=torch.float32) + offset
            with torch.npu.stream(stream):
                inputs.copy_(expected)
                graph.replay() if captured else enqueue()
            stream.synchronize()
            for _ in range(4):
                expected = torch.roll(expected, -256) + 3
            assert torch.equal(outputs[-1].cpu(), expected)
            raw = wire.cpu().numpy().tobytes()
            epoch, done, abort, status, completed, early = struct.unpack_from(
                "<QQQIII", raw, 40
            )
            assert done == epoch and epoch > previous_epoch and abort == 0
            assert status == 2 and completed == 4 and early == 3
            previous_epoch = epoch
    finally:
        if graph is not None:
            graph.reset()
            del graph
            gc.collect()
        torch.npu.synchronize()
        assert loader.DependencyLoaderClose(handle) == 0
        if root is not None:
            worker.finalize_graph_run(root)
        for child in reversed(children):
            worker.finalize_graph_run(child)
        for child_handle in reversed(handles):
            worker.unregister_callable(child_handle)
        worker.finalize()


@pytest.fixture(scope="module")
def per_core_gm_images(tmp_path_factory, request):
    root = Path(__file__).resolve().parents[3]
    kernels = Path(__file__).with_name("kernels")
    directory = tmp_path_factory.mktemp("a1-per-core-gm")
    private = root / "src/a1/runtime/per_core/runtime"
    legacy = root / "src/a1/runtime/host_build_graph/runtime"
    compiler = KernelCompiler("a1")
    public_leaves = None
    if getattr(request, "param", None) == "public-dsl":
        image, public_leaves = _compile_per_core_public_dsl(directory, compiler, root, kernels, private)
    else:
        build = directory / "worker"
        build.mkdir()
        image = compiler.compile_incore(
            str(kernels / "a1_per_core_gm_worker.cpp"),
            core_type="aic",
            runtime_name="host_build_graph",
            extra_include_dirs=[str(private), str(kernels)],
            pto_isa_root=os.environ["PTO_ISA_ROOT"],
            build_dir=str(build),
        )
    cann = Path(os.environ["ASCEND_HOME_PATH"])
    common = root / "src/common"
    inner = directory / "per-core-aicpu.so"
    dispatcher = directory / "dispatcher.so"
    host = directory / "host.so"
    hcc = cann / "tools/hcc/bin/aarch64-target-linux-gnu-g++"
    commands = [
        [
            str(hcc),
            "-shared",
            "-fPIC",
            "-std=c++17",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{private}",
            f"-I{legacy}",
            f"-I{kernels}",
            str(kernels / "a1_per_core_gm_aicpu.cpp"),
            "-o",
            str(inner),
        ],
        [
            str(hcc),
            "-shared",
            "-fPIC",
            "-std=c++17",
            "-O2",
            f"-I{common}",
            str(common / "aicpu_loader/device/aicpu_dispatcher.cpp"),
            "-ldl",
            "-o",
            str(dispatcher),
        ],
        [
            "c++",
            "-shared",
            "-fPIC",
            "-std=c++17",
            "-O2",
            f"-I{private}",
            f"-I{legacy}",
            f"-I{kernels}",
            f"-I{common}",
            f"-I{common / 'task_interface'}",
            f"-I{common / 'log/include'}",
            f"-I{common / 'platform/include'}",
            f"-I{common / 'platform/include/host'}",
            f"-I{common / 'platform/include/common'}",
            f"-I{common / 'worker'}",
            f"-I{cann / 'include'}",
            f"-I{cann / 'pkg_inc'}",
            f"-I{cann / 'pkg_inc/runtime'}",
            f"-I{cann / 'pkg_inc/runtime/runtime'}",
            str(kernels / "a1_dependency_mailbox_host.cpp"),
            str(kernels / "a1_per_core_gm_host.cpp"),
            str(common / "aicpu_loader/host/load_aicpu_op.cpp"),
            str(common / "log/host_log.cpp"),
            str(common / "log/unified_log_host.cpp"),
            f"-L{cann / 'lib64'}",
            "-lascendcl",
            "-lruntime",
            "-ldl",
            "-lpthread",
            "-o",
            str(host),
        ],
    ]
    for index, command in enumerate(commands):
        result = subprocess.run(command, capture_output=True, text=True, timeout=300)
        (directory / f"compile-{index}.log").write_text(result.stdout + result.stderr)
        assert result.returncode == 0, result.stdout + result.stderr
    library = ctypes.CDLL(str(host))
    for name in ("WireBytes", "TraceOffset", "ReportOffset", "ReplyOffset"):
        function = getattr(library, f"PerCoreProbe{name}")
        function.argtypes = []
        function.restype = ctypes.c_uint64
    library.PerCoreProbePrepare.argtypes = (
        [ctypes.c_void_p] + [ctypes.c_uint64] * 6 + [ctypes.c_uint32]
    )
    library.PerCoreProbePrepare.restype = ctypes.c_int
    library.PerCoreProbeSetTensorArguments.argtypes = [ctypes.c_void_p] + [ctypes.c_uint64] * 4
    library.PerCoreProbeSetTensorArguments.restype = ctypes.c_int
    library.DependencyLoaderCreate.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    library.DependencyLoaderEnqueue.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint64,
    ]
    library.DependencyLoaderClose.argtypes = [ctypes.c_void_p]
    result = image, library, dispatcher.read_bytes(), inner.read_bytes()
    return result if public_leaves is None else (*result, public_leaves)


def _run_per_core_gm(images, captured, abort):
    image, loader, dispatcher, inner = images[:4]
    public_leaves = images[4] if len(images) == 5 else None
    public = public_leaves is not None
    payload_dtype = torch.float32 if public else torch.int32
    npu.set_device(0)
    sentinel, guard, elements = -9191, 32, 512
    buffers = [
        torch.full(((2048 if public and index == 0 else elements) + 2 * guard,),
                   sentinel, dtype=payload_dtype, device="npu")
        for index in range(4)
    ]
    payload = [buffer[guard:-guard] for buffer in buffers]
    weight_storage = weight = weight_before = None
    if public:
        weight_storage = torch.full((256 + 128,), sentinel, dtype=torch.float16, device="npu")
        weight = weight_storage[64:-64].reshape(16, 16)
        columns = torch.arange(16)
        weight_cpu = torch.zeros((16, 16), dtype=torch.float16)
        weight_cpu[(columns + 3) % 16, columns] = torch.tensor(
            [2.0 ** (column % 3 - 1) for column in range(16)], dtype=torch.float16)
        weight.copy_(weight_cpu)
        weight_before = weight_storage.cpu().clone()
    wire_bytes = loader.PerCoreProbeWireBytes()
    wire = torch.zeros(wire_bytes // 4, dtype=torch.int32, device="npu")
    storage = ctypes.create_string_buffer(wire_bytes + 127)
    host_wire = (ctypes.c_char * wire_bytes).from_buffer(
        storage, -ctypes.addressof(storage) % 128
    )
    assert (
        loader.PerCoreProbePrepare(
            host_wire,
            wire_bytes,
            wire.data_ptr(),
            *(value.data_ptr() for value in payload),
            int(abort),
        )
        == 0
    )
    wire.copy_(torch.frombuffer(host_wire, dtype=torch.int32).clone().to("npu"))
    worker = ChipWorker()
    worker.init(
        0,
        RuntimeBuilder("a1").get_binaries("static_graph"),
        borrowed_context_generation=(uuid.uuid4().int & (2**64 - 1)) or 1,
    )
    registered, run, graph = None, None, None
    leaf_handles, children, bindings = [], [], []
    handle = ctypes.c_void_p()
    aux = torch.npu.Stream()
    stream = torch.npu.Stream()
    try:
        if public:
            for leaf in public_leaves:
                directions = [ArgDirection.IN] * (len(leaf["params"]) - 1) + [ArgDirection.INOUT]
                callable_ = ChipCallable.build(directions, "PublicLogicalLeaf", leaf["image"], [], "a1.static_graph.v1")
                leaf_handles.append(worker.register_callable(callable_))
        target = ChipCallable.build(
            [ArgDirection.INOUT], "PerCoreGmRoot", image, [], "a1.static_graph.v1"
        )
        registered = worker.register_callable(target)
        if public:
            values = ((payload[0].reshape(8, 256), payload[1].reshape(8, 64)),
                      (payload[0].reshape(8, 256), weight, payload[2].reshape(8, 64)),
                      (payload[1].reshape(8, 64), payload[2].reshape(8, 64), payload[3].reshape(8, 64)))
            frames = []
            for index, (leaf, values_) in enumerate(zip(public_leaves, values, strict=True)):
                count = 4 if index == 0 else 8
                plan = A1KernelPlan(leaf["image"])
                try:
                    binding = plan.prepare(*values_, blocks=count)
                finally:
                    plan.close()
                bindings.append(binding)
                child_args, child_blocks = binding.to_chip_arguments()
                assert child_blocks == count
                child = worker.prepare_graph_run(leaf_handles[index], child_args)
                children.append(child)
                frame, frame_blocks = worker.static_graph_binding(child)
                # static_graph_binding reports the serializer's fixed8 physical grid.
                # These children own Tensor-ABI frames only and are never launched.
                # child_blocks/count above remain the distinct logical4/8 contract.
                assert frame != 0 and frame % 8 == 0 and frame_blocks == 8
                frames.append(frame)
            assert loader.PerCoreProbeSetTensorArguments(host_wire, wire_bytes, *frames) == 0
            wire.copy_(torch.frombuffer(host_wire, dtype=torch.int32).clone().to("npu"))
        arguments = ChipStorageTaskArgs()
        arguments.add_tensor(
            ChipTensor.make(wire.data_ptr(), tuple(wire.shape), DataType.INT32, True)
        )
        run = worker.prepare_graph_run(registered, arguments)
        if public:
            worker.pin_static_graph_children(run, children)
        _, blocks = worker.static_graph_binding(run)
        assert blocks == 8
        torch.npu.synchronize()
        assert (
            loader.DependencyLoaderCreate(
                aux.npu_stream,
                0,
                dispatcher,
                len(dispatcher),
                inner,
                len(inner),
                ctypes.byref(handle),
            )
            == 0
        )

        def enqueue():
            current = torch.npu.current_stream()
            aux.wait_stream(current)
            assert (
                loader.DependencyLoaderEnqueue(handle, aux.npu_stream, wire.data_ptr())
                == 0
            )
            worker.enqueue_graph_run(run, current.npu_stream)
            current.wait_stream(aux)

        stream.wait_stream(torch.npu.current_stream())
        if captured:
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=stream):
                enqueue()
        previous_epoch = None
        offsets = (3,) if abort else (3, 19, -7)
        for offset in offsets:
            expected = ((torch.arange(2048, dtype=torch.float32) % 256) * 0.25 + offset
                        if public else torch.arange(elements, dtype=torch.int32) + offset)
            with torch.npu.stream(stream):
                payload[0].copy_(expected)
                for value in buffers[1:]:
                    value.fill_(sentinel)
                graph.replay() if captured else enqueue()
            stream.synchronize()
            raw = wire.cpu().numpy().tobytes()
            values = struct.unpack_from("<Q12I", raw, loader.PerCoreProbeReportOffset())
            (
                epoch,
                status,
                line,
                hello,
                pending,
                ack,
                fin,
                issued,
                completed,
                n0,
                n1,
                n2,
                _,
            ) = values
            assert line == 0, f"AICPU probe failed at C++ line {line}, status={status}"
            assert epoch > 0 and hello == 0xFF
            if previous_epoch is not None:
                assert epoch == previous_epoch + 1
            previous_epoch = epoch
            if abort:
                assert status == 3 and pending == ack == fin == issued == completed == 0
                assert (n0, n1, n2) == (0, 0, 0)
                for value in payload[1:]:
                    assert torch.equal(
                        value.cpu(),
                        torch.full((elements,), sentinel, dtype=torch.int32),
                    )
            else:
                assert status == 2 and pending == 0xF and ack == 3 and fin == 12
                assert issued == completed == (1 << 20) - 1 and (n0, n1, n2) == (
                    4,
                    8,
                    8,
                )
                if public:
                    expected_a = expected[:512] + 1
                    # One binary-scaled nonzero per column gives an exact oracle
                    # without CPU matmul and detects a transposed weight path.
                    matrix = (expected.reshape(8, 16, 16)[:, :4, :] - 2).half().float()
                    columns = torch.arange(16)
                    scales = torch.tensor([2.0 ** (column % 3 - 1) for column in range(16)])
                    expected_b = (matrix[..., (columns + 3) % 16] * scales).reshape(512)
                    expected_out = torch.roll(expected_a, -64) + torch.roll(expected_b, -192)
                    for value, golden in zip(payload[1:], (expected_a, expected_b, expected_out), strict=True):
                        assert torch.equal(value.cpu().contiguous().view(torch.uint8), golden.contiguous().view(torch.uint8))
                    assert torch.equal(weight_storage.cpu().view(torch.uint8), weight_before.view(torch.uint8))
                else:
                    assert torch.equal(payload[1].cpu(), expected + 1)
                    assert torch.equal(payload[2].cpu(), expected - 2)
                    assert torch.equal(
                        payload[3].cpu(),
                        torch.roll(expected, -64) + torch.roll(expected, -192) - 1,
                    )
                for task in range(20):
                    trace = struct.unpack_from(
                        "<Q8I", raw, loader.PerCoreProbeTraceOffset() + task * 128
                    )
                    (
                        trace_epoch,
                        physical,
                        logical,
                        count,
                        function,
                        kind,
                        sequence,
                        phase,
                        _,
                    ) = trace
                    node = 0 if task < 4 else 1 if task < 12 else 2
                    logical_expected = task - (
                        0 if node == 0 else 4 if node == 1 else 12
                    )
                    physical_expected = (logical_expected + (5 if node == 1 else 3)) % (
                        4 if node == 0 else 8
                    )
                    stride = 3 if physical < 4 else 2
                    position = (
                        1
                        if node == 0
                        else (2 if physical < 4 else 1)
                        if node == 1
                        else stride
                    )
                    assert trace_epoch == epoch and phase == 2
                    assert physical == physical_expected and logical == logical_expected
                    assert count == (4 if node == 0 else 8) and function == node
                    assert kind == (0 if node == 1 else 1)
                    assert sequence == (epoch - 1) * stride + position
            for core in range(8):
                word, reply_epoch, done, error, _ = struct.unpack_from(
                    "<QQQII", raw, loader.PerCoreProbeReplyOffset() + core * 128
                )
                assert reply_epoch == done == epoch and error == (2 if abort else 0)
                if abort:
                    assert word == 0
                else:
                    assert word >> 32 == epoch * (3 if core < 4 else 2)
                    assert word & (1 << 31)
                    assert word & ((1 << 31) - 1) == 12 + (core + 5) % 8
            if public:
                assert torch.equal(payload[0].cpu().view(torch.uint8), expected.view(torch.uint8))
            else:
                assert torch.equal(payload[0].cpu(), expected)
            for value in buffers:
                assert torch.equal(
                    value[:guard].cpu(),
                    torch.full((guard,), sentinel, dtype=payload_dtype),
                )
                assert torch.equal(
                    value[-guard:].cpu(),
                    torch.full((guard,), sentinel, dtype=payload_dtype),
                )
    finally:
        if graph is not None:
            graph.reset()
            del graph
            gc.collect()
        torch.npu.synchronize()
        assert loader.DependencyLoaderClose(handle) == 0
        if run is not None:
            worker.finalize_graph_run(run)
        for child in reversed(children):
            worker.finalize_graph_run(child)
        if registered is not None:
            worker.unregister_callable(registered)
        for leaf_handle in reversed(leaf_handles):
            worker.unregister_callable(leaf_handle)
        worker.finalize()


@pytest.mark.parametrize("captured", [False, True], ids=["ordinary", "graph-replay"])
def test_a1_per_core_gm_device(per_core_gm_images, captured):
    _run_per_core_gm(per_core_gm_images, captured, abort=False)


def test_a1_per_core_gm_abort(per_core_gm_images):
    _run_per_core_gm(per_core_gm_images, captured=False, abort=True)


def _make_per_core_public_vector4():
    @pl.jit.incore
    def public_vector4(x: pl.Tensor[[8, 256], pl.FP32], a: pl.InOut[pl.Tensor[[8, 64], pl.FP32]]):
        logical = pl.tile.get_block_idx()
        count = pl.tile.get_block_num()
        source = pl.tensor.view(x, shape=[1, 2048])
        output = pl.tensor.view(a, shape=[1, 512])
        if count == 4:
            for part in pl.range(4):
                if logical == part:
                    values = pl.tile.load(source, [0, part * 128], [1, 128])
                    result = pl.tile.adds(values, 1.0)
                    pl.tile.store(result, [0, part * 128], output)
        return a

    return public_vector4


def _make_per_core_public_cube8():
    @pl.jit.incore
    def public_cube8(
        x: pl.Tensor[[8, 256], pl.FP32],
        weight: pl.Tensor[[16, 16], pl.FP16],
        b: pl.InOut[pl.Tensor[[8, 64], pl.FP32]],
    ):
        logical = pl.tile.get_block_idx()
        count = pl.tile.get_block_num()
        source = pl.tensor.view(x, shape=[128, 16])
        output = pl.tensor.view(b, shape=[32, 16])
        if count == 8:
            for part in pl.range(8):
                if logical == part:
                    values = pl.tile.load(source, [part * 16, 0], [16, 16], target_memory=pl.Mem.Vec)
                    shifted = pl.tile.adds(values, -2.0)
                    narrow = pl.tile.cast(shifted, pl.FP16, mode="none")
                    packed = pl.tile.move(
                        narrow,
                        pl.Mem.Mat,
                        blayout=pl.TileLayout.row_major,
                        slayout=pl.TileLayout.row_major,
                    )
                    left = pl.tile.extract(packed, 0, 0, [16, 16], target_memory=pl.Mem.Left)
                    bank = pl.tile.load(weight, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
                    right = pl.tile.move(
                        bank,
                        pl.Mem.Right,
                        blayout=pl.TileLayout.row_major,
                        slayout=pl.TileLayout.col_major,
                    )
                    acc = pl.tile.matmul(left, right)
                    raw = pl.tile.move(
                        acc,
                        pl.Mem.Vec,
                        blayout=pl.TileLayout.col_major,
                        slayout=pl.TileLayout.row_major,
                    )
                    rows = pl.tile.extract(raw, 0, 0, [4, 16], target_memory=pl.Mem.Vec)
                    pl.tile.store(rows, [part * 4, 0], output)
        return b

    return public_cube8


def _make_per_core_public_vector8():
    @pl.jit.incore
    def public_vector8(
        a: pl.Tensor[[8, 64], pl.FP32],
        b: pl.Tensor[[8, 64], pl.FP32],
        output: pl.InOut[pl.Tensor[[8, 64], pl.FP32]],
    ):
        logical = pl.tile.get_block_idx()
        count = pl.tile.get_block_num()
        if count == 8:
            for part in pl.range(8):
                if logical == part:
                    first = pl.tile.load(a, [(part + 1) % 8, 0], [1, 64])
                    second = pl.tile.load(b, [(part + 3) % 8, 0], [1, 64])
                    pl.tile.store(pl.tile.add(first, second), [part, 0], output)
        return output

    return public_vector8


def _compile_per_core_public_dsl(directory, compiler, root, kernels, private):
    """Use normal public compilation and the existing namespace composer only."""
    leaves, bodies, external, include_dirs = [], [], [], [str(private), str(kernels)]
    previous = _gm_backend.get_backend_type() if _gm_backend.is_backend_configured() else None
    try:
        for index, factory in enumerate(
            (
                _make_per_core_public_vector4,
                _make_per_core_public_cube8,
                _make_per_core_public_vector8,
            )
        ):
            _gm_backend.reset_for_testing()
            program = factory()
            compiled = program.compile(
                config=_gm_RunConfig(
                    arch=_gm_BackendType.Ascend310P,
                    save_kernels=True,
                    save_kernels_dir=str(directory / f"public-leaf-{index}"),
                )
            )
            work, kernel, params, _ = _gm_runner._resident_artifact(compiled)
            assert len(params) == (2 if index == 0 else 3)
            assert kernel.parent.name == ("aic" if index == 1 else "aiv")
            assert [p["shape"] for p in params] == (
                [[8, 256], [8, 64]]
                if index == 0
                else [[8, 256], [16, 16], [8, 64]]
                if index == 1
                else [[8, 64], [8, 64], [8, 64]]
            )
            image = _gm_runner._compile_image(work, kernel, os.environ["PTO_ISA_ROOT"])
            source = kernel.read_text(encoding="utf-8")
            metadata = _gm_json.loads(kernel.with_suffix(".logical-entry.json").read_text(encoding="utf-8"))
            assert metadata["source_sha256"] == _gm_hashlib.sha256(source.encode()).hexdigest()
            assert metadata["entry"] == "__pypto_a1_task_entry"
            assert metadata["entry_policy"] == "a1-typed-logical-entry.v1"
            assert metadata["completion_elision_authorized"] is False
            assert metadata["required_root_completion"] == "full"
            assert metadata["signature"]["parameters"] == ["__gm__ int64_t*", "int32_t", "int32_t"]
            inner = source.split("// --- Kernel entry point ---", 1)[0]
            assert "get_block_idx(" not in inner and "get_block_num(" not in inner
            directories = [str(kernel.parent), *_gm_runner._external_include_dirs(work)]
            body, headers = compose_leaf(kernel, directories, index, tensor_entry=True, inline_entry=True)
            assert f"namespace leaf_{index}" in body
            assert body.count("void __pypto_a1_task_entry(") == 1
            bodies.append(body)
            external.extend(headers)
            include_dirs.extend(directories)
            leaves.append({"image": image, "compiled": compiled, "source": kernel, "params": params})
    finally:
        _gm_backend.reset_for_testing()
        if previous is not None:
            _gm_backend.set_backend_type(previous)
    dispatch = """
__aicore__ inline bool RunPublicLogicalProbe(
    __gm__ int64_t *args, uint32_t function, uint32_t logical, uint32_t count) {
    if (!args || function > 2 || count != (function == 0 ? 4U : 8U) || logical >= count)
        return false;
    switch (function) {
        case 0:
            leaf_0::__pypto_a1_task_entry(args, static_cast<int32_t>(logical),
                                             static_cast<int32_t>(count));
            break;
        case 1:
            leaf_1::__pypto_a1_task_entry(args, static_cast<int32_t>(logical),
                                             static_cast<int32_t>(count));
            break;
        case 2:
            leaf_2::__pypto_a1_task_entry(args, static_cast<int32_t>(logical),
                                             static_cast<int32_t>(count));
            break;
        default: return false;
    }
    return true;
}
"""
    source = directory / "public-gm-worker.cpp"
    source.write_text(
        "\n".join(dict.fromkeys(external))
        + "\n"
        + "\n".join(bodies)
        + dispatch
        + '\nextern "C" __global__ AICORE void PerCoreGmRoot(__gm__ int64_t* args);\n'
        + '\n#define PYPTO_TEST_PUBLIC_DSL 1\n#include "a1_per_core_gm_worker.cpp"\n'
    )
    build = directory / "worker"
    build.mkdir()
    image = compiler.compile_incore(
        str(source),
        core_type="aic",
        runtime_name="host_build_graph",
        extra_include_dirs=list(dict.fromkeys(include_dirs)),
        pto_isa_root=os.environ["PTO_ISA_ROOT"],
        build_dir=str(build),
    )
    return image, leaves


@pytest.mark.parametrize("per_core_gm_images", ["public-dsl"], indirect=True)
@pytest.mark.parametrize("captured", [False, True], ids=["ordinary", "graph-replay"])
def test_a1_per_core_gm_public_dsl(per_core_gm_images, captured):
    _run_per_core_gm(per_core_gm_images, captured, abort=False)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
