# SPDX-License-Identifier: Apache-2.0
"""Physical binding contracts without NPU contexts or native ELF registration."""

import gc
import weakref
from types import SimpleNamespace

import pytest
import torch
import torch_npu
from simpler_setup import a1_single_launch
from simpler_setup.a1_kernel_plan import A1KernelPlan
from simpler_setup.a1_tensor_binding import (
    _geometry,
    _HostTensorArg,
    prepare_tensor_geometry,
)


class Tensor:
    def __init__(self, shape=(16, 32), dtype=torch.float16, storage_format=2):
        self.shape = shape
        self.dtype = dtype
        self.ndim = len(shape)
        self.device = SimpleNamespace(type="npu", index=0)
        self.storage_format = storage_format
        self.contiguous = True
        self.offset = 0
        self.extra_bytes = 0

    def is_contiguous(self):
        return self.contiguous

    def storage_offset(self):
        return self.offset

    def numel(self):
        value = 1
        for dimension in self.shape:
            value *= dimension
        return value

    def element_size(self):
        return {
            torch.int8: 1,
            torch.float16: 2,
            torch.bfloat16: 2,
            torch.int32: 4,
            torch.float32: 4,
        }[self.dtype]

    def untyped_storage(self):
        return SimpleNamespace(
            nbytes=lambda: self.numel() * self.element_size() + self.extra_bytes
        )

    def data_ptr(self):
        return 0x100000


@pytest.fixture(autouse=True)
def no_native_runtime(monkeypatch):
    def forbidden():
        pytest.fail("Declarative binding must not load the native launch runtime")

    monkeypatch.setattr(a1_single_launch, "_load_runtime", forbidden)
    monkeypatch.setattr(torch, "Tensor", Tensor)
    monkeypatch.setattr(torch.npu, "current_device", lambda: 0)
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(
        torch_npu, "get_npu_format", lambda tensor: tensor.storage_format
    )


def test_shared_native_tensor_abi():
    assert a1_single_launch._HostTensorArg is _HostTensorArg
    assert a1_single_launch._geometry is _geometry
    assert a1_single_launch.prepare_tensor_geometry is prepare_tensor_geometry


@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.float32, torch.bfloat16, torch.int32, torch.int8]
)
def test_plan_has_no_execution_session_and_preserves_canonical_arguments(dtype):
    tensor = Tensor(dtype=dtype)
    with A1KernelPlan(b"\x7fELF") as factory:
        binding = factory.prepare(tensor, blocks=8)
    assert not callable(binding)
    assert not hasattr(factory, "_library") and not hasattr(factory, "_handle")
    arguments, blocks = binding.to_chip_arguments()
    value = arguments.tensor(0)
    assert (
        blocks == 8 and arguments.tensor_count() == 1 and arguments.scalar_count() == 0
    )
    assert value.data == tensor.data_ptr() and tuple(value.shapes) == tensor.shape


@pytest.mark.parametrize(
    "shape,pa,expected",
    [
        ((128, 1536, 2048), False, (128 * 1536 * 2048 // 32, 32)),
        ((4, 32, 128, 16), True, (4, 32, 128, 16)),
    ],
)
def test_qualified_native_storage_remains_borrowed(shape, pa, expected):
    tensor = Tensor(shape, torch.float16 if pa else torch.int8, 29)
    with A1KernelPlan(b"\x7fELF") as factory:
        binding = factory.prepare(
            tensor,
            native_pa_caches=(0,) if pa else (),
            native_nz_weights=() if pa else (0,),
        )
    assert binding.tensors[0] is tensor
    geometry = binding.geometry[0]
    assert tuple(geometry.shape[: geometry.rank]) == expected
    assert geometry.address == tensor.data_ptr()


@pytest.mark.parametrize("blocks", [0, 9, True, 1.5])
def test_invalid_blocks_rejected(blocks):
    with A1KernelPlan(b"\x7fELF") as factory, pytest.raises(ValueError, match="blocks"):
        factory.prepare(Tensor(), blocks=blocks)


@pytest.mark.parametrize("indices", [(1,), (-1,), (0, 0), (True,), (0.5,)])
def test_invalid_native_argument_indices_rejected(indices):
    with (
        A1KernelPlan(b"\x7fELF") as factory,
        pytest.raises(ValueError, match="unique argument indices"),
    ):
        factory.prepare(Tensor(), native_nz_weights=indices)


def test_overlapping_native_storage_roles_rejected():
    with (
        A1KernelPlan(b"\x7fELF") as factory,
        pytest.raises(ValueError, match="overlap"),
    ):
        factory.prepare(Tensor(), native_nz_weights=(0,), native_pa_caches=(0,))


@pytest.mark.parametrize(
    "field,value",
    [("offset", 1), ("extra_bytes", 32), ("shape", (17, 32)), ("dtype", torch.float16)],
)
def test_unqualified_nz_storage_rejected(field, value):
    tensor = Tensor((16, 32), torch.int8, 29)
    setattr(tensor, field, value)
    with (
        A1KernelPlan(b"\x7fELF") as factory,
        pytest.raises(ValueError, match="NZ borrowing"),
    ):
        factory.prepare(tensor, native_nz_weights=(0,))


def test_unlabelled_internal_format_rejected():
    with (
        A1KernelPlan(b"\x7fELF") as factory,
        pytest.raises(ValueError, match="ND tensor storage"),
    ):
        factory.prepare(Tensor(storage_format=29))


def test_noncontiguous_tensor_rejected():
    tensor = Tensor()
    tensor.contiguous = False
    with (
        A1KernelPlan(b"\x7fELF") as factory,
        pytest.raises(ValueError, match="contiguous"),
    ):
        factory.prepare(tensor)


def test_binding_owns_storage_after_factory_closes():
    tensor = Tensor()
    reference = weakref.ref(tensor)
    factory = A1KernelPlan(b"\x7fELF")
    binding = factory.prepare(tensor)
    factory.close()
    del tensor
    gc.collect()
    assert reference() is binding.tensors[0]
    with pytest.raises(RuntimeError, match="closed"):
        factory.prepare(Tensor())
    del binding
    gc.collect()
    assert reference() is None


def test_capture_rejected_before_geometry_binding(monkeypatch):
    factory = A1KernelPlan(b"\x7fELF")
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: True)
    with pytest.raises(ValueError, match="outside capture"):
        factory.prepare(Tensor())
    with pytest.raises(ValueError, match="outside capture"):
        A1KernelPlan(b"\x7fELF")


@pytest.mark.parametrize("device", [-1, True, 2**31, 1.5])
def test_invalid_device_rejected(device):
    with pytest.raises(ValueError, match="device_id"):
        A1KernelPlan(b"\x7fELF", device)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
