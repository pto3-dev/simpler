# Copyright (c) PyPTO Contributors.
# SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
"""Canonical native ChipWorker A1 eager and multi-segment graph regression tests."""

import gc
import os
import struct
from pathlib import Path

import pytest
import torch
from torch_npu import npu

import _task_interface as native
from simpler_setup.kernel_compiler import KernelCompiler
from simpler_setup.runtime_builder import RuntimeBuilder


ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture(scope='module')
def image(tmp_path_factory):
    directory = tmp_path_factory.mktemp('a1-static-root')
    return KernelCompiler('a1').compile_single_launch(
        str(Path(__file__).with_name('kernels') / 'a1_static_graph_add.cpp'),
        os.environ['PTO_ISA_ROOT'], build_dir=str(directory))


def arguments(*tensors):
    args = native.ChipStorageTaskArgs()
    dtypes = {torch.float32: native.DataType.FLOAT32, torch.int32: native.DataType.INT32}
    for tensor in tensors:
        args.add_tensor(native.ChipTensor.make(tensor.data_ptr(), tuple(tensor.shape),
                                               dtypes[tensor.dtype], True))
    return args


def callable_for(image, config='a1.static_graph.v1'):
    return native.ChipCallable.build([native.ArgDirection.IN, native.ArgDirection.IN,
                                      native.ArgDirection.OUT], 'StaticGraphAdd', image, [], config)


@pytest.fixture
def worker():
    npu.set_device(0)
    torch.zeros(1, device='npu:0')
    worker = native._ChipWorker()
    binaries = RuntimeBuilder('a1').get_binaries('static_graph')
    worker.init(str(binaries.host_path), '', '', '', 0,
                borrowed_context_generation=1)
    try:
        yield worker
    finally:
        worker.finalize()


def test_native_chip_callable_runs_without_borrowed_launch_wrapper(worker, image):
    worker.register_callable(0, callable_for(image))
    source = torch.arange(2048, dtype=torch.float32, device='npu:0')
    other = torch.full_like(source, 2)
    output = torch.empty_like(source)
    # run() uses the worker's own execution stream. External Torch producers
    # must complete first; the graph test below uses caller-stream ordering.
    torch.npu.synchronize()
    worker.run(0, arguments(source, other, output), native.CallConfig())
    assert torch.equal(output.cpu(), source.cpu() + 2)
    source.add_(3)
    torch.npu.synchronize()
    worker.run(0, arguments(source, other, output), native.CallConfig())
    assert torch.equal(output.cpu(), source.cpu() + 2)
    worker.unregister_callable(0)


def test_one_native_worker_supports_two_serial_graph_segments(worker, image):
    worker.register_callable(0, callable_for(image))
    source = torch.arange(2048, dtype=torch.float32, device='npu:0')
    other = torch.ones_like(source)
    first = torch.empty_like(source)
    output = torch.empty_like(source)
    config = native.CallConfig()
    runs = [worker._prepare_graph_run(0, arguments(source, other, first), config),
            worker._prepare_graph_run(0, arguments(first, other, output), config)]
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    graph = None
    try:
        with pytest.raises(RuntimeError):
            worker.unregister_callable(0)
        with torch.npu.stream(stream):
            for run in runs:
                worker._enqueue_graph_run(run, stream.npu_stream)
        stream.synchronize()
        assert torch.equal(output.cpu(), source.cpu() + 2)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            for run in runs:
                worker._enqueue_graph_run(run, stream.npu_stream)
        for iteration in range(1, 6):
            with torch.npu.stream(stream):
                source.fill_(iteration * 13)
                graph.replay()
            stream.synchronize()
            assert torch.equal(output.cpu(), torch.full((2048,), iteration * 13 + 2, dtype=torch.float32))
    finally:
        if graph is not None:
            graph.reset()
            del graph
            gc.collect()
        stream.synchronize()
        for run in reversed(runs):
            worker._finalize_native_run(run)
    worker.unregister_callable(0)


def test_dynamic_orchestration_binary_is_not_misregistered_as_static_root(worker, image):
    with pytest.raises(RuntimeError):
        worker.register_callable(0, callable_for(image, config=''))
    worker.register_callable(0, callable_for(image))
    worker.unregister_callable(0)


def test_completed_warmup_can_handoff_to_one_capture_stream(worker, image):
    worker.register_callable(0, callable_for(image))
    source = torch.arange(2048, dtype=torch.float32, device='npu:0')
    other, output = torch.ones_like(source), torch.empty_like(source)
    run = worker._prepare_graph_run(0, arguments(source, other, output), native.CallConfig())
    warmup = torch.npu.current_stream()
    stream, graph = torch.npu.Stream(), None
    try:
        worker._enqueue_graph_run(run, warmup.npu_stream)
        warmup.synchronize()
        assert torch.equal(output.cpu(), source.cpu() + 1)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            worker._enqueue_graph_run(run, stream.npu_stream)
        for value in (7, -11, 23):
            with torch.npu.stream(stream):
                source.fill_(value)
                graph.replay()
            stream.synchronize()
            assert torch.equal(output.cpu(), torch.full((2048,), value + 1, dtype=torch.float32))
        with pytest.raises(RuntimeError, match='enqueue_graph_run failed'):
            worker._enqueue_graph_run(run, warmup.npu_stream)
    finally:
        if graph is not None:
            graph.reset()
            del graph
            gc.collect()
        stream.synchronize()
        worker._finalize_native_run(run)
    worker.unregister_callable(0)


def test_prepared_argument_storage_is_counted_and_released(worker, image):
    worker.register_callable(0, callable_for(image))
    source = torch.zeros(2048, dtype=torch.float32, device='npu:0')
    before = worker.committed_device_memory
    run = worker._prepare_graph_run(0, arguments(source, source, source), native.CallConfig())
    assert worker.committed_device_memory - before == 3 * 128 + 3 * 8
    worker._finalize_native_run(run)
    assert worker.committed_device_memory == before
    worker.unregister_callable(0)


@pytest.fixture(scope='module')
def static_root(tmp_path_factory):
    from simpler_setup.a1_static_graph_codegen import compose_leaf, compose_root

    directory = tmp_path_factory.mktemp('static-48-stage-root')
    body, includes = compose_leaf(Path(__file__).with_name('kernels') / 'a1_static_graph_add.cpp', [], 0)
    source = directory / 'root.cpp'
    source.write_text(compose_root([body], includes))
    binary = KernelCompiler('a1').compile_single_launch(str(source), os.environ['PTO_ISA_ROOT'],
                                                       build_dir=str(directory))
    return native.ChipCallable.build([native.ArgDirection.IN, native.ArgDirection.INOUT,
                                      native.ArgDirection.INOUT], 'DeviceModelRoot', binary, [], 'a1.static_graph.v1')


def test_canonical_device_root_runs_48_stages_and_retains_child_metadata(worker, image, static_root):
    worker.register_callable(0, callable_for(image))
    worker.register_callable(1, static_root)
    source = torch.arange(2048, dtype=torch.float32, device='npu:0')
    other = torch.ones_like(source)
    first, second = torch.empty_like(source), torch.empty_like(source)
    config = native.CallConfig()
    children = [worker._prepare_graph_run(0, arguments(*values), config)
                for values in [(source, other, first), (first, other, second), (second, other, first)]]
    rows = bytearray()
    for stage in range(48):
        child = children[0] if stage == 0 else children[1 if stage % 2 else 2]
        address, cores = worker._static_graph_binding(child)
        assert address and cores == 8
        rows.extend(struct.pack('<QII12I', address, 0, cores, *([0] * 12)))
    commands = torch.frombuffer(rows, dtype=torch.int32).reshape(48, 16).to('npu:0')
    states = torch.zeros((8, 32), dtype=torch.int32, device='npu:0')
    control = torch.tensor([48, 8, 1000000] + [0] * 13, dtype=torch.int32, device='npu:0')
    root = worker._prepare_graph_run(1, arguments(commands, states, control), config)
    worker._pin_static_graph_children(root, children)
    with pytest.raises(RuntimeError):
        worker._finalize_native_run(children[0])
    with pytest.raises(ValueError):
        worker._pin_static_graph_children(children[0], [root])
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    graph = None
    try:
        with torch.npu.stream(stream):
            worker._enqueue_graph_run(root, stream.npu_stream)
        stream.synchronize()
        assert torch.equal(second.cpu(), source.cpu() + 48)
        assert torch.equal(states[:, 1].cpu(), torch.zeros(8, dtype=torch.int32))
        assert torch.equal(states[:, 3].cpu(), torch.full((8,), 48, dtype=torch.int32))
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            worker._enqueue_graph_run(root, stream.npu_stream)
        for iteration in range(1, 6):
            with torch.npu.stream(stream):
                source.fill_(iteration * 17)
                graph.replay()
            stream.synchronize()
            assert torch.equal(second.cpu(), torch.full((2048,), iteration * 17 + 48, dtype=torch.float32))
            assert torch.equal(states[:, 1].cpu(), torch.zeros(8, dtype=torch.int32))
    finally:
        if graph is not None:
            graph.reset()
            del graph
            gc.collect()
        stream.synchronize()
        worker._finalize_native_run(root)
        for child in reversed(children):
            worker._finalize_native_run(child)
    worker.unregister_callable(1)
    worker.unregister_callable(0)


def test_public_chipworker_graph_root_keeps_refused_handles_live(image, static_root):
    from simpler.task_interface import ChipWorker
    from simpler_setup import A1BorrowedLaunch

    npu.set_device(0)
    torch.zeros(1, device='npu:0')
    worker = ChipWorker()
    worker.init(0, RuntimeBuilder('a1').get_binaries('static_graph'), borrowed_context_generation=91)
    children, handles = [], []
    root, graph, stream = None, None, None
    borrowed_owner = None
    try:
        leaf = worker.register_callable(callable_for(image))
        root_handle = worker.register_callable(static_root)
        handles = [leaf, root_handle]
        source = torch.arange(2048, dtype=torch.float32, device='npu:0')
        other = torch.ones_like(source)
        first, second = torch.empty_like(source), torch.empty_like(source)
        borrowed_owner = A1BorrowedLaunch(image, 0)
        for values in [(source, other, first), (first, other, second)]:
            cold = borrowed_owner.prepare(*values, blocks=8)
            imported, cores = cold.to_chip_arguments()
            assert cold.kernel_image == image and cores == 8
            children.append(worker.prepare_graph_run(leaf, imported))
        rows = bytearray()
        for child in children:
            address, cores = worker.static_graph_binding(child)
            rows.extend(struct.pack('<QII12I', address, 0, cores, *([0] * 12)))
        commands = torch.frombuffer(rows, dtype=torch.int32).reshape(2, 16).to('npu:0')
        states = torch.zeros((8, 32), dtype=torch.int32, device='npu:0')
        control = torch.tensor([2, 8, 1000000] + [0] * 13, dtype=torch.int32, device='npu:0')
        root = worker.prepare_graph_run(root_handle, arguments(commands, states, control))
        worker.pin_static_graph_children(root, children)
        with pytest.raises(RuntimeError):
            worker.unregister_callable(root_handle)
        stream = torch.npu.Stream()
        stream.wait_stream(torch.npu.current_stream())
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            worker.enqueue_graph_run(root, stream.npu_stream)
        for value in [3, 19, -7, 11]:
            with torch.npu.stream(stream):
                source.fill_(value)
                graph.replay()
            stream.synchronize()
            assert torch.equal(second.cpu(), torch.full((2048,), value + 2, dtype=torch.float32))
    finally:
        if graph is not None:
            graph.reset()
            del graph
            gc.collect()
        if stream is not None:
            stream.synchronize()
        if root is not None:
            worker.finalize_graph_run(root)
        for child in reversed(children):
            worker.finalize_graph_run(child)
        for handle in reversed(handles):
            worker.unregister_callable(handle)
        worker.finalize()
        if borrowed_owner is not None:
            borrowed_owner.close()


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
