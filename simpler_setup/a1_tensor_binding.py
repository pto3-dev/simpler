# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Shared A1 physical tensor ABI and ND/NZ/PA admission."""

import ctypes
from typing import Any


class _HostTensorArg(ctypes.Structure):
    _fields_ = [
        ("address", ctypes.c_uint64),
        ("bytes", ctypes.c_uint64),
        ("dtype", ctypes.c_uint32),
        ("rank", ctypes.c_uint32),
        ("shape", ctypes.c_uint32 * 5),
    ]


def _dtype_descriptor(dtype: Any) -> tuple[int, int]:
    import torch  # noqa: PLC0415

    descriptors = {
        torch.float32: (0, 4),
        torch.float16: (1, 2),
        torch.bfloat16: (6, 2),
        torch.int32: (2, 4),
        torch.int8: (4, 1),
        torch.int64: (7, 8),
    }
    if dtype not in descriptors:
        raise ValueError(
            f"A1 tensor storage requires FP16, FP32, BF16, INT32, INT8 or INT64, got {dtype}"
        )
    return descriptors[dtype]


def _geometry(shape: tuple[int, ...], dtype: Any, address: int = 1) -> _HostTensorArg:
    dtype_code, element_bytes = _dtype_descriptor(dtype)
    if not 1 <= len(shape) <= 5 or any(
        isinstance(x, bool) or not isinstance(x, int) or not 0 < x <= 0xFFFFFFFF
        for x in shape
    ):
        raise ValueError("resident tensor shape exceeds the A1 kernel ABI")
    elements = 1
    for size in shape:
        elements *= size
    if elements > 0xFFFFFFFF:
        raise ValueError("resident tensor element count exceeds the A1 kernel ABI")
    return _HostTensorArg(
        address,
        elements * element_bytes,
        dtype_code,
        len(shape),
        (ctypes.c_uint32 * 5)(*shape),
    )


def validate_binding_request(
    tensor_count: int,
    blocks: int,
    native_nz_weights: tuple[int, ...],
    native_pa_caches: tuple[int, ...],
) -> None:
    """Reject malformed requests before touching native state or device tensors."""
    if not 1 <= tensor_count <= 64:
        raise ValueError("borrowed launch requires 1..64 tensors")
    if isinstance(blocks, bool) or not isinstance(blocks, int) or not 1 <= blocks <= 8:
        raise ValueError("A1 launch blocks must be in 1..8")
    for name, indices in (
        ("native_nz_weights", native_nz_weights),
        ("native_pa_caches", native_pa_caches),
    ):
        if any(
            isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < tensor_count
            for i in indices
        ) or len(set(indices)) != len(indices):
            raise ValueError(f"{name} must contain unique argument indices")
    if set(native_nz_weights) & set(native_pa_caches):
        raise ValueError("native NZ weight and PA cache indices must not overlap")


def prepare_tensor_geometry(
    tensors: tuple[Any, ...],
    blocks: int,
    native_nz_weights: tuple[int, ...],
    native_pa_caches: tuple[int, ...],
    device_id: int,
) -> list[_HostTensorArg]:
    """Validate borrowed physical storage without registering or launching ELF."""
    import torch
    import torch_npu

    validate_binding_request(len(tensors), blocks, native_nz_weights, native_pa_caches)
    arguments = []
    for index, tensor in enumerate(tensors):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError("borrowed launch arguments must be torch NPU tensors")
        if (
            tensor.device.type != "npu"
            or tensor.device.index != device_id
            or not tensor.is_contiguous()
        ):
            raise ValueError(
                "borrowed launch requires contiguous tensors on its NPU device"
            )
        shape = tuple(tensor.shape)
        storage_format = torch_npu.get_npu_format(tensor)
        if index in native_nz_weights:
            if (
                storage_format != 29
                or tensor.dtype != torch.int8
                or tensor.ndim not in (2, 3)
                or shape[-2] % 16
                or shape[-1] % 32
                or tensor.storage_offset() != 0
                or tensor.untyped_storage().nbytes() != tensor.numel()
            ):
                raise ValueError(
                    "NZ borrowing requires full aligned contiguous INT8 NZ weight storage"
                )
            shape = (tensor.numel() // 32, 32)
        elif index in native_pa_caches:
            if (
                storage_format != 29
                or tensor.dtype != torch.float16
                or tensor.ndim != 4
                or shape[1:] != (32, 128, 16)
                or tensor.storage_offset() != 0
                or tensor.untyped_storage().nbytes()
                != tensor.numel() * tensor.element_size()
            ):
                raise ValueError(
                    "PA borrowing requires full FP16 NZ [pages,32,128,16] storage"
                )
        elif storage_format != 2:
            raise ValueError(
                "borrowed launch requires ND tensor storage, not internal NPU formats"
            )
        arguments.append(_geometry(shape, tensor.dtype, tensor.data_ptr()))
    return arguments
