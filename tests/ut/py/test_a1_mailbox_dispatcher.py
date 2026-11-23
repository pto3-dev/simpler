# Copyright (c) PyPTO Contributors.
# SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
"""Host protocol checks for the A1 AICPU dependency mailbox dispatcher."""

import ctypes
import subprocess
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def mailbox_library(tmp_path_factory):
    root = Path(__file__).resolve().parents[3]
    output = tmp_path_factory.mktemp("a1-mailbox") / "checks.so"
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-shared",
            "-fPIC",
            "-I",
            str(root / "src/a1/runtime/host_build_graph/runtime"),
            "-I",
            str(root / "src/a1/runtime/per_core/runtime"),
            str(Path(__file__).with_name("kernels") / "a1_mailbox_dispatcher.cpp"),
            "-o",
            str(output),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return ctypes.CDLL(str(output))


@pytest.fixture(scope="module")
def mailbox_checks(mailbox_library):
    function = mailbox_library.CheckMailboxDispatcher
    function.argtypes = [ctypes.c_uint]
    function.restype = ctypes.c_int
    return function


@pytest.mark.parametrize(
    "case",
    range(9),
    ids=[
        "early-ring-wrap",
        "ready-only",
        "replay-epochs",
        "dag-order",
        "invalid-plan",
        "bounded-timeout",
        "worker-failure",
        "diamond",
        "publication-fence-batching",
    ],
)
def test_a1_mailbox_dispatcher(mailbox_checks, case):
    failure_line = mailbox_checks(case)
    assert failure_line == 0, f"mailbox invariant failed at C++ line {failure_line}"


@pytest.fixture(scope="module")
def core_slot_checks(mailbox_library):
    function = mailbox_library.CheckCoreTaskSlots
    function.argtypes = [ctypes.c_uint]
    function.restype = ctypes.c_int
    return function


@pytest.mark.parametrize(
    "case",
    range(10),
    ids=[
        "hello-admission",
        "ack-pending-credit",
        "running-fin-promotion",
        "pending-ack-captures-old-kind",
        "pending-fin-completes-both",
        "epoch-replay-stale-responses",
        "invalid-responses-no-mutation",
        "invalid-tickets-and-sequence-boundary",
        "independent-eight-core-mixed-kinds",
        "coalesced-ack-chain-exactly-once",
    ],
)
def test_a1_core_task_slots(core_slot_checks, case):
    failure_line = core_slot_checks(case)
    assert failure_line == 0, (
        f"core task slot invariant failed at C++ line {failure_line}"
    )


@pytest.fixture(scope="module")
def gm_task_checks(mailbox_library):
    function = mailbox_library.CheckGmTaskMaster
    function.argtypes = [ctypes.c_uint]
    function.restype = ctypes.c_int
    return function


@pytest.mark.parametrize(
    "case",
    range(8),
    ids=[
        "gm-word-boundaries",
        "gm-hello-before-issue",
        "gm-coalesced-mixed-kinds",
        "gm-replay-quiescence",
        "gm-invalid-replies-abort",
        "gm-invalid-descriptors",
        "gm-metadata-isolation",
        "gm-timeout-stale-error",
    ],
)
def test_a1_gm_task_master(gm_task_checks, case):
    failure_line = gm_task_checks(case)
    assert failure_line == 0, (
        f"GM task master invariant failed at C++ line {failure_line}"
    )


@pytest.fixture(scope="module")
def gm_dag_checks(mailbox_library):
    function = mailbox_library.CheckGmDag
    function.argtypes = [ctypes.c_uint]
    function.restype = ctypes.c_int
    return function


@pytest.mark.parametrize(
    "case",
    range(9),
    ids=[
        "per-core-dag-817-early-gates",
        "per-core-dag-mixed-count-diamond",
        "per-core-dag-persistent-replay",
        "per-core-dag-invalid-plan",
        "per-core-dag-quiescent-before-reset",
        "per-core-dag-bounded-timeout",
        "per-core-dag-bounded-poll-batch",
        "per-core-dag-publish-after-release",
        "per-core-dag-fast-parent-early-window",
    ],
)
def test_a1_gm_dag(gm_dag_checks, case):
    failure_line = gm_dag_checks(case)
    assert failure_line == 0, (
        f"per-core DAG invariant failed at C++ line {failure_line}"
    )


@pytest.fixture(scope="module")
def gm_owned_plan_checks(mailbox_library):
    function = mailbox_library.CheckGmOwnedPlan
    function.argtypes = [ctypes.c_uint]
    function.restype = ctypes.c_int
    return function


@pytest.mark.parametrize("case", range(4), ids=[
    "owned-plan-rejects-invalid-geometry", "owned-plan-equivalent-replay",
    "owned-plan-keeps-live-guards", "owned-plan-rejects-invalid-replies",
])
def test_a1_gm_owned_plan(gm_owned_plan_checks, case):
    failure_line = gm_owned_plan_checks(case)
    assert failure_line == 0, f"owned GM plan invariant failed at C++ line {failure_line}"


@pytest.fixture(scope="module")
def gm_owned_ticket_checks(mailbox_library):
    function = mailbox_library.CheckGmOwnedTicket
    function.argtypes = [ctypes.c_uint]
    function.restype = ctypes.c_int
    return function


@pytest.mark.parametrize("case", range(4), ids=[
    "owned-ticket-eight-core-replay-chain", "owned-ticket-rejected-issue-preserves-credit",
    "owned-ticket-rejects-unowned-issue", "owned-ticket-rejects-substitution",
])
def test_a1_gm_owned_ticket(gm_owned_ticket_checks, case):
    failure_line = gm_owned_ticket_checks(case)
    assert failure_line == 0, f"owned ticket invariant failed at C++ line {failure_line}"


@pytest.fixture(scope="module")
def gm_kernel_result_checks(mailbox_library):
    function = mailbox_library.CheckGmDagKernelResult
    function.argtypes = [ctypes.c_uint]
    function.restype = ctypes.c_int
    return function


@pytest.mark.parametrize("case", range(5), ids=[
    "complete-is-cann-success", "invalid-plan-is-cann-failure",
    "timeout-is-cann-failure", "nonquiescent-replay-is-cann-failure", "null-header-is-cann-failure",
])
def test_a1_gm_kernel_return_status(gm_kernel_result_checks, case):
    failure_line = gm_kernel_result_checks(case)
    assert failure_line == 0, f"kernel return invariant failed at C++ line {failure_line}"


@pytest.mark.parametrize("case", range(3), ids=["zero-sequence-before-hello", "peer-error", "owner-epoch"])
def test_a1_gm_poll_failure_latch(mailbox_library, case):
    function = mailbox_library.CheckGmPollFailureLatch
    function.argtypes = [ctypes.c_uint]
    function.restype = ctypes.c_int
    failure_line = function(case)
    assert failure_line == 0, f"original poll failure was lost at C++ line {failure_line}"


@pytest.mark.parametrize("case", range(6), ids=[
    "staged-hello-never-issues-work", "hello-poll-rejects-live-ticket", "peer-error-is-fatal",
    "future-epoch-is-fatal", "non-hello-remains-deadline-bounded", "active-poll-remains-strict",
])
def test_a1_gm_hello_phase(mailbox_library, case):
    function = mailbox_library.CheckGmHelloPhase
    function.argtypes = [ctypes.c_uint]
    function.restype = ctypes.c_int
    failure_line = function(case)
    assert failure_line == 0, f"HELLO/task phase boundary failed at C++ line {failure_line}"


@pytest.mark.parametrize("case", range(11), ids=[
    "pair-credit-and-fin-protected-reuse", "reject-ack", "reject-substituted-id",
    "reject-unissued-sequence", "reject-future-epoch", "reject-worker-error",
    "pair-replay-and-stale-fin", "wire-version-isolation", "leased-dag-817",
    "leased-dag-heterogeneous-logical-shards", "leased-dag-seven-replays",
])
def test_a1_gm_leased_commands(mailbox_library, case):
    function = mailbox_library.CheckGmLeasedCommands
    function.argtypes = [ctypes.c_uint]
    function.restype = ctypes.c_int
    failure_line = function(case)
    assert failure_line == 0, f"leased-command invariant failed at C++ line {failure_line}"


@pytest.fixture(scope="module")
def core_receive_checks(tmp_path_factory):
    root = Path(__file__).resolve().parents[3]
    kernels = Path(__file__).with_name("kernels")
    output = tmp_path_factory.mktemp("a1-core-receive") / "checks.so"
    subprocess.run(
        ["c++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC",
         "-D__CPU_SIM", "-I", str(kernels / "a1_core_receive"),
         "-I", str(root / "src/a1/runtime/host_build_graph/runtime"),
         "-I", str(root / "src/a1/runtime/per_core/runtime"),
         str(kernels / "a1_core_receive.cpp"), "-o", str(output)],
        check=True, capture_output=True, text=True,
    )
    library = ctypes.CDLL(str(output))
    function = library.CheckGatedCoreReceive
    function.argtypes = [ctypes.c_uint, ctypes.c_uint]
    function.restype = ctypes.c_int
    return function


@pytest.mark.parametrize("deferred", [False, True], ids=["immediate-control", "gate-control"])
@pytest.mark.parametrize("case", range(9), ids=[
    "ready-control-read-count", "abort-after-command", "stop-after-command",
    "epoch-after-command", "future-gate", "gate-deadline", "stop-precedes-abort",
    "v1-remains-immediate", "direct-receive-remains-immediate",
])
def test_a1_gated_core_receive(core_receive_checks, deferred, case):
    failure_line = core_receive_checks(case, deferred)
    assert failure_line == 0, f"gated receive invariant failed at C++ line {failure_line}"


@pytest.mark.parametrize("version,deferred", [(1, False), (2, False), (2, True)])
def test_a1_gated_root_selector(version, deferred):
    from simpler_setup.a1_per_core_graph import _compose_root

    source = _compose_root([], [], command_version=version, defer_gate_control=deferred)
    receive = "GmDagCoreReceive<true>" if deferred else "GmDagCoreReceive"
    assert f"pc::{receive}(header, session, invocation)" in source


@pytest.mark.parametrize("version,deferred", [(1, True), (2, 1), (2, "true"), (True, False)])
def test_a1_gated_root_rejects_invalid_policy(version, deferred):
    from simpler_setup.a1_per_core_graph import _compose_root

    with pytest.raises(ValueError):
        _compose_root([], [], command_version=version, defer_gate_control=deferred)


@pytest.mark.parametrize("version", [1, 2], ids=["ack-slots", "leased-slots"])
@pytest.mark.parametrize("case", range(3), ids=[
    "one-block-parent-releases-before-scan-tail", "four-block-parent-releases-before-scan-tail",
    "unread-peer-error-is-still-detected",
])
def test_a1_prompt_gate_release(mailbox_library, version, case):
    function = mailbox_library.CheckGmDagPromptGate
    function.argtypes = [ctypes.c_uint, ctypes.c_uint]
    function.restype = ctypes.c_int
    failure_line = function(case, version)
    assert failure_line == 0, f"prompt gate/fairness invariant failed at C++ line {failure_line}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
