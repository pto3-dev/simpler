# Copyright (c) PyPTO Contributors.
# SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
"""Cross-process P2P qualification on two externally assigned, idle 310P devices."""
import os
import socket
import subprocess
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def ipc_binary(tmp_path_factory):
    toolkit = os.environ.get("ASCEND_HOME_PATH")
    if not toolkit:
        pytest.skip("requires CANN development headers and libraries")
    binary = tmp_path_factory.mktemp("a1-ipc") / "ipc_window_replay"
    runtime = Path(__file__).resolve().parents[3]
    host = runtime / "src/a1/runtime/static_graph/host"
    library = os.environ.get("PYPTO_A1_IPC_RUNTIME")
    link = [str(host / "peer_window.cpp")]
    if library:
        runtime_so = Path(library).resolve(strict=True)
        link = [str(runtime_so), f"-Wl,-rpath,{runtime_so.parent}"]
    subprocess.run([
        os.environ.get("CXX", "c++"), "-std=c++17", "-Wall", "-Wextra", "-Werror",
        str(Path(__file__).with_name("ipc_window_replay.cpp")),
        *link, f"-I{host}", f"-I{runtime}/src/common",
        f"-I{toolkit}/include", f"-L{toolkit}/lib64", "-lascendcl", "-o", str(binary),
    ], check=True)
    return binary


def test_ipc_window_build(ipc_binary):
    assert ipc_binary.is_file()


def test_local_p2p_window_and_notifications(ipc_binary):
    device = os.environ.get("PYPTO_A1_IPC_EXPORT_DEVICE")
    if device is None:
        pytest.skip("requires one assigned local ACL device ordinal")
    subprocess.run([str(ipc_binary), str(int(device))], check=True, timeout=40)


def test_cross_rank_push_pull_notify_replay(ipc_binary):
    selected = os.environ.get("PYPTO_A1_IPC_TEST_DEVICES")
    if not selected:
        pytest.skip("requires two explicitly assigned local ACL device ordinals")
    devices = [int(value) for value in selected.split(",")]
    assert len(devices) == 2 and devices[0] != devices[1]
    _run_pair(ipc_binary, devices, "push=pull=exact", 4)


def test_memory_only_cross_process_window(ipc_binary):
    device = os.environ.get("PYPTO_A1_IPC_EXPORT_DEVICE")
    if device is None:
        pytest.skip("requires one assigned ACL device and two separate processes")
    _run_pair(ipc_binary, [int(device)] * 2, "two-process memory window payload matched", 1)


def _run_pair(ipc_binary, devices, message, count):
    sockets = socket.socketpair(type=socket.SOCK_SEQPACKET)
    workers = []
    try:
        for rank, endpoint in enumerate(sockets):
            fd = endpoint.fileno()
            workers.append(subprocess.Popen(
                [str(ipc_binary), str(devices[rank]), str(devices[1 - rank]), str(rank), str(fd)],
                pass_fds=(fd,), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            ))
        for endpoint in sockets:
            endpoint.close()
        reports = [worker.communicate(timeout=90)[0] for worker in workers]
        assert all(worker.returncode == 0 for worker in workers), reports
        for report in reports:
            assert report.count(message) == count, report
    finally:
        for endpoint in sockets:
            endpoint.close()
        for worker in workers:
            if worker.poll() is None:
                worker.kill()
            worker.wait()
