# SPDX-License-Identifier: Apache-2.0
"""Prepare one device-dispatched root using canonical ChipWorker resources."""

import hashlib
import struct
import uuid
from typing import Any


class A1DeviceProgram:
    """Own child descriptors and one static device root on the caller's stream.

    The compiled root must implement the ProgramCommand/ProgramCoreState ABI.
    It contains all numerical functions; child callables provide canonical tensor
    serialization only. No legacy launch session or per-child host enqueue runs.
    All caller graphs must be destroyed before close().
    """

    def __init__(
        self,
        bindings: list[Any],
        root_image: bytes,
        function_ids: dict[str, int],
        device_id: int,
        *,
        poll_limit: int = 10_000_000,
    ) -> None:
        import torch
        from simpler.task_interface import (
            ArgDirection,
            ChipCallable,
            ChipStorageTaskArgs,
            ChipTensor,
            ChipWorker,
            DataType,
        )
        from simpler_setup.runtime_builder import RuntimeBuilder

        if not 1 <= len(bindings) <= 65536:
            raise ValueError(
                f"A1 device program requires 1..65536 stages, got {len(bindings)}"
            )
        if (
            isinstance(poll_limit, bool)
            or not isinstance(poll_limit, int)
            or not 0 < poll_limit < 2**31
        ):
            raise ValueError(
                f"A1 barrier poll limit must be positive int32, got {poll_limit}"
            )
        if (
            torch.npu.current_device() != device_id
            or torch.npu.is_current_stream_capturing()
        ):
            raise ValueError(
                "prepare the device root on its current device outside capture"
            )
        plans = []
        for binding in bindings:
            digest = hashlib.sha256(binding.kernel_image).hexdigest()
            arguments, blocks = binding.to_chip_arguments()
            if digest not in function_ids or blocks != 8 or arguments.scalar_count():
                raise ValueError(
                    "A1 root requires registered eight-core tensor-only functions"
                )
            plans.append((digest, arguments))
        self.bindings = tuple(bindings)
        self.worker = ChipWorker()
        self.handles, self.children = [], []
        self.root = None
        self.captures = 0
        self.stages = len(plans)
        self.worker.init(
            device_id,
            RuntimeBuilder("a1").get_binaries("static_graph"),
            borrowed_context_generation=(uuid.uuid4().int & (2**64 - 1)) or 1,
        )
        try:
            cache = {}
            for binding, (digest, arguments) in zip(bindings, plans, strict=True):
                key = (digest, arguments.tensor_count())
                if key not in cache:
                    target = ChipCallable.build(
                        [ArgDirection.INOUT] * arguments.tensor_count(),
                        f"leaf_{digest[:16]}",
                        binding.kernel_image,
                        [],
                        "a1.static_graph.v1",
                    )
                    cache[key] = self.worker.register_callable(target)
                    self.handles.append(cache[key])
            target = ChipCallable.build(
                [ArgDirection.INOUT] * 3,
                "DeviceModelRoot",
                root_image,
                [],
                "a1.static_graph.v1",
            )
            root_handle = self.worker.register_callable(target)
            self.handles.append(root_handle)
            commands = bytearray()
            for digest, arguments in plans:
                child = self.worker.prepare_graph_run(
                    cache[(digest, arguments.tensor_count())], arguments
                )
                self.children.append(child)
                address, cores = self.worker.static_graph_binding(child)
                if cores != 8:
                    raise ValueError(
                        "A1 root and all children must use the same eight-core grid"
                    )
                commands.extend(
                    struct.pack(
                        "<QII12I", address, function_ids[digest], cores, *([0] * 12)
                    )
                )
            self.commands = (
                torch.frombuffer(commands, dtype=torch.int32)
                .reshape(self.stages, 16)
                .to(f"npu:{device_id}")
            )
            self.states = torch.zeros(
                (8, 32), dtype=torch.int32, device=f"npu:{device_id}"
            )
            self.control = torch.tensor(
                [self.stages, 8, poll_limit] + [0] * 13,
                dtype=torch.int32,
                device=f"npu:{device_id}",
            )
            arguments = ChipStorageTaskArgs()
            for tensor in (self.commands, self.states, self.control):
                arguments.add_tensor(
                    ChipTensor.make(
                        tensor.data_ptr(), tuple(tensor.shape), DataType.INT32, True
                    )
                )
            self.root = self.worker.prepare_graph_run(root_handle, arguments)
            self.worker.pin_static_graph_children(self.root, self.children)
        except BaseException:
            self.close()
            raise

    def enqueue(self) -> None:
        """Enqueue exactly one root; the stage loop and barriers execute on device."""
        import torch

        if self.root is None:
            raise RuntimeError("A1 device program is closed")
        self.worker.enqueue_graph_run(self.root, torch.npu.current_stream().npu_stream)
        if torch.npu.is_current_stream_capturing():
            self.captures += 1

    def completion(self) -> dict[str, Any]:
        """Read completion evidence outside capture and outside performance timing."""
        state = self.states.cpu().tolist()
        return {
            "completed": [row[3] for row in state],
            "errors": [row[1] for row in state],
            "stages": self.stages,
            "captures": self.captures,
        }

    def close(self) -> None:
        """Drain the root before releasing its pinned child metadata and ELF handles."""
        if self.worker is None:
            return
        if self.root is not None:
            self.worker.finalize_graph_run(self.root)
            self.root = None
        while self.children:
            self.worker.finalize_graph_run(self.children[-1])
            self.children.pop()
        while self.handles:
            self.worker.unregister_callable(self.handles[-1])
            self.handles.pop()
        self.worker.finalize()
        self.worker = None
