# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Argument and lifetime contracts of the synchronous A1 launcher."""

import ctypes
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from simpler_setup import KernelCompiler, a1_single_launch


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_host_tensor_geometry_matches_native_descriptor(dtype):
    tensor = torch.empty((16, 128), dtype=dtype)
    arg = a1_single_launch._tensor_arg(tensor)
    assert ctypes.sizeof(arg) == 48
    assert arg.address == tensor.data_ptr()
    assert arg.bytes == tensor.numel() * tensor.element_size()
    assert arg.rank == 2
    assert list(arg.shape) == [16, 128, 0, 0, 0]
    assert arg.dtype == (1 if dtype == torch.float16 else 0)


@pytest.mark.requires_hardware("a1")
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("layout", ["row", "column", "partial_row"])
def test_native_normalization_math_graph(pytestconfig, tmp_path, dtype, layout):
    if pytestconfig.getoption("--platform") != "a1":
        pytest.skip("requires explicit A1 hardware selection")
    isa_root = Path(__file__).resolve().parents[5] / "pto-isa-a1"
    text = (Path(__file__).parent / "kernels/a1_norm_math.cpp").read_text()
    if dtype == torch.float16:
        text = text.replace("using Element = float;", "using Element = half;")
    if layout == "column":
        rows = 16 if dtype == torch.float16 else 8
        text = text.replace("constexpr unsigned ROWS = 16;", f"constexpr unsigned ROWS = {rows};")
        text = text.replace("constexpr unsigned COLS = 128;", "constexpr unsigned COLS = 1;")
        text = text.replace("Element, ROWS, COLS>;", "Element, ROWS, COLS, pto::BLayout::ColMajor>;")
        shape = (rows, 1)
    elif layout == "partial_row":
        text = text.replace("Element, ROWS, COLS>;", "Element, ROWS, COLS, pto::BLayout::RowMajor, 1, COLS>;")
        shape = (1, 128)
    else:
        shape = (16, 128)
    kernel = tmp_path / "a1_norm_math.cpp"
    kernel.write_text(text)
    image = KernelCompiler("a1").compile_single_launch(str(kernel), str(isa_root))
    count = shape[0] * shape[1]
    with a1_single_launch.A1SingleLaunch(image, device_id=0) as runner:
        source = runner.empty(shape, dtype)
        if layout == "partial_row":
            guarded = runner.upload(torch.full((3, 128), 77.0, dtype=dtype))
            output = guarded.view(shape, offset_elements=128)
        else:
            output = runner.empty(shape, dtype)
        replay = runner.prepare_graph([(0, 1, (source, output))])
        for offset in (0, 3, 7):
            roots = (torch.arange(count) + offset).remainder(16).float() + 1
            values = 2 * (roots.square() - 1)
            values[::2].neg_()
            source.copy_from(values.reshape(shape).to(dtype))
            replay()
            assert torch.equal(output.to_cpu(), roots.reshape(shape).to(dtype))
            if layout == "partial_row":
                guards = guarded.to_cpu()
                assert torch.equal(guards[[0, 2]], torch.full((2, 128), 77.0, dtype=dtype))


@pytest.mark.requires_hardware("a1")
def test_native_division_rounding_graph(pytestconfig, tmp_path):
    if pytestconfig.getoption("--platform") != "a1":
        pytest.skip("requires explicit A1 hardware selection")
    isa_root = Path(__file__).resolve().parents[5] / "pto-isa-a1"
    kernel = Path(__file__).parent / "kernels/a1_division.cpp"
    image = KernelCompiler("a1").compile_single_launch(str(kernel), str(isa_root))
    values = (torch.arange(2048, dtype=torch.float32).reshape(16, 128) + 1) / 128
    with a1_single_launch.A1SingleLaunch(image, device_id=0) as runner:
        source = runner.upload(values)
        outputs = [runner.empty((16, 128), torch.float32) for _ in range(3)]
        replay = runner.prepare_graph([(0, 1, (source, *outputs))])
        replay()
        vector, scalar, reciprocal = [output.to_cpu() for output in outputs]
    expected = torch.div(torch.full_like(values, 127), values)
    expected_reciprocal = torch.div(torch.ones_like(values), vector)
    differences = {
        "vector": (vector.view(torch.int32) - expected.view(torch.int32)),
        "scalar": (scalar.view(torch.int32) - expected.view(torch.int32)),
        "reciprocal": (reciprocal.view(torch.int32) - expected_reciprocal.view(torch.int32)),
    }
    assert all(torch.count_nonzero(value) == 0 for value in differences.values()), {
        name: {"count": torch.count_nonzero(value).item(), "max_ulp": value.abs().max().item()}
        for name, value in differences.items()
    }


@pytest.mark.requires_hardware("a1")
@pytest.mark.parametrize(("rows", "inner"), [(16, 32), (32, 64), (128, 2048)])
def test_native_int8_matmul_graph(pytestconfig, tmp_path, rows, inner):
    if pytestconfig.getoption("--platform") != "a1":
        pytest.skip("requires explicit A1 hardware selection")
    isa_root = Path(__file__).resolve().parents[5] / "pto-isa-a1"
    text = (Path(__file__).parent / "kernels/a1_int8_matmul.cpp").read_text()
    text = text.replace("constexpr unsigned ROWS = 16;", f"constexpr unsigned ROWS = {rows};")
    text = text.replace("constexpr unsigned INNER = 32;", f"constexpr unsigned INNER = {inner};")
    kernel = tmp_path / "a1_int8_matmul.cpp"
    kernel.write_text(text)
    image = KernelCompiler("a1").compile_single_launch(str(kernel), str(isa_root))
    with a1_single_launch.A1SingleLaunch(image, device_id=int(pytestconfig.getoption("--device"))) as runner:
        lhs = runner.empty((rows, inner), torch.int8)
        packed_rhs = runner.empty((inner // 32, 16, 32), torch.int8)
        guarded = runner.upload(torch.full((rows + 2, 16), 0x12345678, dtype=torch.int32))
        output = guarded.view((rows, 16), offset_elements=16)
        replay = runner.prepare_graph([(0, 1, (lhs, packed_rhs, output))])
        generator = torch.Generator().manual_seed(27)
        for iteration in range(3):
            if iteration == 0:
                a = torch.full((rows, inner), -127, dtype=torch.int8)
                b = torch.full((inner, 16), -127, dtype=torch.int8)
                b[0, 0] = -126
            else:
                a = torch.randint(-128, 128, (rows, inner), dtype=torch.int8, generator=generator)
                b = torch.randint(-128, 128, (inner, 16), dtype=torch.int8, generator=generator)
            lhs.copy_from(a)
            packed_rhs.copy_from(b.reshape(inner // 32, 32, 16).transpose(1, 2).contiguous())
            replay()
            expected = (a.to(torch.int64) @ b.to(torch.int64)).to(torch.int32)
            assert torch.equal(output.to_cpu(), expected)
            guards = guarded.to_cpu()[[0, rows + 1]]
            assert torch.equal(guards, torch.full((2, 16), 0x12345678, dtype=torch.int32))


@pytest.mark.parametrize(
    "tensor",
    [
        torch.empty((8, 8)).t(),
        torch.empty((0, 128)),
        torch.tensor(1.0),
        torch.empty((16, 128), dtype=torch.int16),
    ],
)
def test_unsupported_carriers_fail_before_native_dispatch(tensor):
    with pytest.raises(ValueError):
        a1_single_launch._tensor_arg(tensor)


def test_bf16_storage_geometry():
    tensor = torch.empty((16, 128), dtype=torch.bfloat16)
    arg = a1_single_launch._tensor_arg(tensor)
    assert arg.dtype == 6
    assert arg.bytes == 4096
    assert arg.address == tensor.data_ptr()
    geometry = a1_single_launch._geometry((16, 128), tensor.dtype)
    assert geometry.dtype == arg.dtype
    assert geometry.bytes == arg.bytes


@pytest.mark.parametrize(("dtype", "code", "width"), [(torch.int32, 2, 4), (torch.int8, 4, 1)])
def test_quantized_storage_geometry(dtype, code, width):
    tensor = torch.empty((16, 128), dtype=dtype)
    argument = a1_single_launch._tensor_arg(tensor)
    geometry = a1_single_launch._geometry(tuple(tensor.shape), dtype)
    assert argument.dtype == geometry.dtype == code
    assert argument.bytes == geometry.bytes == tensor.numel() * width


def test_session_close_failure_preserves_retryable_handle(monkeypatch):
    class Native:
        calls = 0

        def simpler_a1_create(self, _image, _size, _device, handle):
            handle._obj.value = 123
            return 0

        def simpler_a1_close(self, _handle):
            self.calls += 1
            return 1 if self.calls == 1 else 0

        def simpler_a1_last_error(self):
            return b"drain stream before close: timeout"

    native = Native()
    monkeypatch.setattr(a1_single_launch, "_load_runtime", lambda: native)
    runner = a1_single_launch.A1SingleLaunch(b"\x7fELF")
    with pytest.raises(RuntimeError, match="timeout"):
        runner.close()
    assert runner._handle.value == 123
    runner.close()
    assert runner._handle.value is None
    runner.close()
    assert native.calls == 2
    with pytest.raises(RuntimeError, match="closed"):
        runner(torch.empty((16, 128)))


@pytest.mark.parametrize("runner_type", [a1_single_launch.A1SingleLaunch, a1_single_launch.A1BorrowedLaunch])
def test_invalid_object_does_not_initialize_acl(monkeypatch, runner_type):
    def unexpected_load():
        pytest.fail("invalid ELF must not load the native runtime")

    monkeypatch.setattr(a1_single_launch, "_load_runtime", unexpected_load)
    with pytest.raises(ValueError, match="ELF"):
        runner_type(b"not an ELF")


@pytest.mark.parametrize("blocks", [0, 9, True, -1])
def test_borrowed_launch_rejects_invalid_grid_before_native_calls(blocks):
    runner = object.__new__(a1_single_launch.A1BorrowedLaunch)
    with pytest.raises(ValueError, match="blocks must be"):
        runner.prepare(object(), blocks=blocks)


def test_borrowed_close_failure_preserves_bindings_and_handle():
    class Native:
        calls = 0

        def simpler_a1_borrow_close(self, _handle):
            self.calls += 1
            return int(self.calls == 1)

        def simpler_a1_last_error(self):
            return b"borrowed context drain timeout"

    runner = object.__new__(a1_single_launch.A1BorrowedLaunch)
    runner._lock = threading.RLock()
    runner._handle = ctypes.c_void_p(123)
    runner._torch = SimpleNamespace(npu=SimpleNamespace(is_current_stream_capturing=lambda: False))
    runner._library = Native()
    runner._bindings = [(object(),)]
    runner._static_bindings = [(object(), 8)]
    with pytest.raises(RuntimeError, match="drain timeout"):
        runner.close()
    assert runner._handle.value == 123 and len(runner._bindings) == 1
    assert len(runner._static_bindings) == 1
    runner.close()
    assert runner._handle.value is None and not runner._bindings
    assert not runner._static_bindings
    runner.close()
    assert runner._library.calls == 2


@pytest.mark.requires_hardware("a1")
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_borrowed_launch_torch_graph_and_stream_order(pytestconfig, tmp_path, dtype, monkeypatch):
    if pytestconfig.getoption("--platform") != "a1":
        pytest.skip("requires explicit A1 hardware selection")
    import torch_npu  # noqa: PLC0415

    device = int(pytestconfig.getoption("--device"))
    torch.npu.set_device(device)
    torch_npu.npu.set_compile_mode(jit_compile=False)
    isa_root = Path(__file__).resolve().parents[5] / "pto-isa-a1"
    text = (Path(__file__).parent / "kernels/a1_norm_math.cpp").read_text()
    if dtype == torch.float16:
        text = text.replace("using Element = float;", "using Element = half;")
    kernel = tmp_path / "borrowed_math.cpp"
    kernel.write_text(text)
    image = KernelCompiler("a1").compile_single_launch(str(kernel), str(isa_root))
    source = torch.zeros((16, 128), dtype=dtype, device=f"npu:{device}")
    staged = torch.empty_like(source)
    guarded = torch.full((18, 128), 77.0, dtype=dtype, device=source.device)
    output = guarded[1:17]
    final = torch.empty_like(source)
    stream = torch.npu.Stream(device=device)
    stream.wait_stream(torch.npu.current_stream())
    with a1_single_launch.A1BorrowedLaunch(image, device_id=device) as runner:
        with pytest.raises(ValueError, match="contiguous tensors"):
            runner.prepare(torch.zeros((16, 128)), output)
        call = runner.prepare(staged, output)
        # All three operations use the borrowed non-default stream.
        with torch.npu.stream(stream):
            for _ in range(2):
                torch.add(source, 2, out=staged)
                call()
                torch.mul(output, 2, out=final)
        stream.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            torch.add(source, 2, out=staged)
            call()
            torch.mul(output, 2, out=final)
        captured_launch = runner._library.simpler_a1_borrow_enqueue

        def unexpected_host_launch(*_args):
            pytest.fail("graph replay must not call the Python/native enqueue entry again")

        monkeypatch.setattr(runner._library, "simpler_a1_borrow_enqueue", unexpected_host_launch)
        for offset in (0, 3, 7):
            roots = (torch.arange(2048) + offset).remainder(16).float().reshape(16, 128) + 1
            values = 2 * (roots.square() - 1)
            values[:, ::2].neg_()
            with torch.npu.stream(stream):
                source.copy_((values - 2).to(dtype))
                graph.replay()
            stream.synchronize()
            assert torch.equal(final.cpu(), (roots * 2).to(dtype))
            assert torch.equal(guarded[[0, 17]].cpu(), torch.full((2, 128), 77.0, dtype=dtype))
        monkeypatch.setattr(runner._library, "simpler_a1_borrow_enqueue", captured_launch)
        graph.reset()
    with pytest.raises(RuntimeError, match="closed"):
        call()
    assert torch.equal((source + 1).cpu(), (values - 1).to(dtype))


@pytest.mark.requires_hardware("a1")
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_native_alias_context_and_reuse(pytestconfig, tmp_path, dtype):
    if pytestconfig.getoption("--platform") != "a1":
        pytest.skip("requires explicit A1 hardware selection")
    from simpler_setup import ensure_pto_isa_root  # noqa: PLC0415

    isa_root = ensure_pto_isa_root()
    if not (Path(isa_root) / "include" / "pto" / "npu" / "a1").is_dir():
        pytest.skip("the runtime ISA pin does not yet include the A1 profile")
    _run_native_profile(tmp_path, dtype, isa_root, int(pytestconfig.getoption("--device")))


def _run_native_profile(tmp_path, dtype, isa_root, device_id):
    from simpler_setup import KernelCompiler  # noqa: PLC0415

    source = (Path(__file__).parent / "kernels" / "a1_single_launch.cpp").read_text()
    if dtype == torch.float16:
        source = source.replace("using Data = float;", "using Data = half;")
    entry = tmp_path / "entry.cpp"
    entry.write_text(source)
    image = KernelCompiler("a1").compile_single_launch(str(entry), isa_root)
    lhs = (torch.arange(2048).reshape(16, 128) % 17 - 8).to(dtype)
    rhs = ((torch.arange(2048).reshape(16, 128) * 3) % 17 - 8).to(dtype)
    out = torch.full_like(lhs, float("nan"))
    with a1_single_launch.A1SingleLaunch(image, device_id) as first:
        first(lhs, rhs, out)
        torch.testing.assert_close(out, lhs + rhs, rtol=0, atol=0)
        context = ctypes.c_void_p()
        query = first._library.aclrtGetCurrentContext
        query.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        query.restype = ctypes.c_int
        assert query(ctypes.byref(context)) == 0
        caller_context = context.value
        expected = lhs + rhs
        with a1_single_launch.A1SingleLaunch(image, device_id) as second:
            second(lhs, rhs, lhs)
            torch.testing.assert_close(lhs, expected, rtol=0, atol=0)
            assert query(ctypes.byref(context)) == 0
            assert context.value == caller_context
        assert query(ctypes.byref(context)) == 0
        assert context.value == caller_context
        storage = torch.empty(4096, dtype=dtype)
        with pytest.raises(RuntimeError, match="partially overlapping"):
            first(storage[:2048].reshape(16, 128), storage[128:2176].reshape(16, 128), out)
        first(lhs, rhs, out)
        torch.testing.assert_close(out, lhs + rhs, rtol=0, atol=0)
