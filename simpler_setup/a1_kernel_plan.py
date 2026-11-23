# SPDX-License-Identifier: Apache-2.0
"""Immutable A1 kernel bindings for standard callable assembly.

Planning validates physical storage and retains tensors. It never loads the
legacy launch runtime, registers ELF handles, allocates device metadata, or
enqueues work. Execution belongs exclusively to the assembled ChipWorker.
"""

from dataclasses import dataclass
from typing import Any

from .a1_tensor_binding import prepare_tensor_geometry


@dataclass(frozen=True)
class A1KernelRole:
    """A symbolic binding identity. Direct layer JIT supplies the executable."""

    name: str


@dataclass(frozen=True)
class A1KernelBinding:
    """Retain an ELF identity and canonical arguments, without execution state."""

    kernel_image: bytes | A1KernelRole
    tensors: tuple[Any, ...]
    geometry: tuple[Any, ...]
    blocks: int

    def to_chip_arguments(self) -> tuple[Any, int]:
        """Materialize canonical CPU metadata for standard callable assembly."""
        from simpler.task_interface import ChipStorageTaskArgs, ChipTensor, DataType

        arguments = ChipStorageTaskArgs()
        for value in self.geometry:
            arguments.add_tensor(
                ChipTensor.make(
                    value.address,
                    tuple(value.shape[: value.rank]),
                    DataType(value.dtype),
                    True,
                )
            )
        return arguments, self.blocks


class A1KernelPlan:
    """A cold-path binding factory; the context owns no native launch session."""

    def __init__(self, kernel: bytes | A1KernelRole, device_id: int = 0) -> None:
        if not isinstance(kernel, A1KernelRole) and (
            not isinstance(kernel, bytes) or not kernel.startswith(b"\x7fELF")
        ):
            raise ValueError("kernel must be a CANN-loadable ELF object")
        if (
            isinstance(device_id, bool)
            or not isinstance(device_id, int)
            or not 0 <= device_id <= 0x7FFFFFFF
        ):
            raise ValueError("device_id must be a nonnegative int32")
        import torch

        if (
            torch.npu.current_device() != device_id
            or torch.npu.is_current_stream_capturing()
        ):
            raise ValueError(
                "create A1 kernel bindings on the current device outside capture"
            )
        self.kernel = kernel
        self.device_id = device_id
        self.closed = False

    def prepare(
        self,
        *tensors: Any,
        blocks: int = 1,
        native_nz_weights: tuple[int, ...] = (),
        native_pa_caches: tuple[int, ...] = (),
    ) -> A1KernelBinding:
        """Validate and retain the same physical ND/NZ/PA contract as native calls."""
        import torch

        if self.closed:
            raise RuntimeError("A1 kernel plan is closed")
        if (
            torch.npu.current_device() != self.device_id
            or torch.npu.is_current_stream_capturing()
        ):
            raise ValueError(
                "prepare A1 kernel bindings on the current device outside capture"
            )
        geometry = prepare_tensor_geometry(
            tensors, blocks, native_nz_weights, native_pa_caches, self.device_id
        )
        return A1KernelBinding(self.kernel, tuple(tensors), tuple(geometry), blocks)

    def close(self) -> None:
        """Close the factory; bindings independently retain their backing tensors."""
        self.closed = True

    def __enter__(self) -> "A1KernelPlan":
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()
