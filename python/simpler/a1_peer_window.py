"""Rank-local ownership of a 310P TP2 ACL IPC window and its device fences."""

import ctypes as c
from pathlib import Path


class _Keys(c.Structure):
    _fields_ = [("window_bytes", c.c_uint64), ("rank", c.c_uint32), ("owner_pid", c.c_int32),
                ("memory", c.c_char * 65), ("ready", c.c_char * 65), ("consumed", c.c_char * 65)]


def _library(path):
    lib = c.CDLL(str(Path(path).resolve(strict=True)))
    ptr, key, pid = c.c_void_p, c.POINTER(_Keys), c.c_int32
    signatures = {
        "create": [c.c_uint32, c.c_size_t, c.POINTER(ptr), key, c.POINTER(pid), c.POINTER(ptr)],
        "authorize": [ptr, pid], "connect": [ptr, key, c.POINTER(ptr), c.POINTER(ptr)],
        "publish": [ptr, ptr, c.c_size_t, ptr, c.c_uint32], "fence": [ptr, c.c_uint32, ptr, c.c_uint32],
        "disconnect": [ptr], "destroy": [ptr],
    }
    signatures["create_memory"] = signatures["create"]
    for name, args in signatures.items():
        function = getattr(lib, "a1_peer_window_" + name)
        function.argtypes, function.restype = args, c.c_int
    # Older runtime libraries still support the original window operations.
    if hasattr(lib, "a1_peer_window_exchange_tensor"):
        lib.a1_peer_window_exchange_tensor.argtypes = [ptr, ptr, ptr, c.c_size_t, ptr, c.c_uint32]
        lib.a1_peer_window_exchange_tensor.restype = c.c_int
    return lib


class A1PeerWindow:
    """One TP pair and one ordered stream. Call close after synchronizing replay."""

    def __init__(self, host_path, rank, size, exchange, *, memory_only=False):
        # exchange sends only bootstrap data to the other TP rank through the CPU group.
        self.lib = _library(host_path)
        self.handle = c.c_void_p()
        self.local, self.remote, self.device_context = (c.c_void_p() for _ in range(3))
        self.rank = rank
        self.exchange = exchange
        keys, pid = _Keys(), c.c_int32()
        def handshake(name, args, payload):
            # Exchange ACL status along with bootstrap data. If only one rank fails,
            # its peer must not advance to the next collective or enqueue a device wait.
            rc = self._status(name, *args)
            try:
                other_rc, result = exchange((rc, payload() if not rc else None))
            except BaseException:
                # A broken control group cannot take part in coordinated teardown.
                if self.handle.value:
                    self._call("disconnect")
                    self._call("destroy")
                    self.handle = c.c_void_p()
                raise
            if rc or other_rc:
                local_release = self._status("disconnect") if self.handle.value else 0
                peer_release = exchange(local_release)
                # Both imported mappings must be released before either export is freed.
                if local_release or peer_release:
                    raise RuntimeError(f"A1 TP2 disconnect after {name} failed: local={local_release}, peer={peer_release}")
                if self.handle.value:
                    self._call("destroy")
                    self.handle = c.c_void_p()
                failed_rank, status = (rank, rc) if rc else (1 - rank, other_rc)
                raise RuntimeError(f"A1 TP2 {name} failed on rank {failed_rank}: ACL error {status}")
            return result

        create = "create_memory" if memory_only else "create"
        args = (rank, size, c.byref(self.handle), c.byref(keys), c.byref(pid), c.byref(self.local))
        peer_pid = handshake(create, args, lambda: pid.value)
        raw_keys = handshake("authorize", (peer_pid,), lambda: bytes(keys))
        peer = _Keys.from_buffer_copy(raw_keys)
        handshake("connect", (c.byref(peer), c.byref(self.remote), c.byref(self.device_context)), lambda: None)

    def _status(self, name, *args):
        function = getattr(self.lib, "a1_peer_window_" + name)
        return function(*args) if name in ("create", "create_memory") else function(self.handle, *args)

    def _call(self, name, *args):
        rc = self._status(name, *args)
        if rc:
            raise RuntimeError(f"A1 TP2 {name} returned ACL error {rc}")

    @property
    def rank_pointers(self):
        pair = (self.local.value, self.remote.value)
        return pair if self.rank == 0 else pair[::-1]

    def publish(self, tensor, stream, timeout_ms):
        self._call("publish", tensor.data_ptr(), tensor.numel() * tensor.element_size(), stream, timeout_ms)

    def exchange_tensor(self, source, received, stream, timeout_ms):
        """Copy the peer shard into local storage before a rank-local compute leaf."""
        if (source.device.type != "npu" or source.device != received.device or source.dtype != received.dtype
                or source.shape != received.shape or not source.is_contiguous() or not received.is_contiguous()):
            raise ValueError("A1 peer exchange requires matching contiguous NPU tensors")
        self._call("exchange_tensor", source.data_ptr(), received.data_ptr(),
                   source.numel() * source.element_size(), stream, timeout_ms)

    def consumed(self, stream, timeout_ms):
        self._call("fence", 1, stream, timeout_ms)

    def close(self):
        if self.handle.value:
            rc = self._status("disconnect")
            peer_rc = self.exchange(rc)
            if rc or peer_rc:
                raise RuntimeError(f"A1 TP2 disconnect failed: local={rc}, peer={peer_rc}")
            self._call("destroy")
            self.handle = c.c_void_p()
