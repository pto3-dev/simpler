# Copyright (c) PyPTO Contributors.
# SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
"""Host checks for the state machine shared by the A1 device scheduler."""

import ctypes
import subprocess
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def scheduler_checks(tmp_path_factory):
    root = Path(__file__).resolve().parents[3]
    directory = tmp_path_factory.mktemp("a1-dependency-scheduler")
    output = directory / "scheduler-checks.so"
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
            str(Path(__file__).with_name("kernels") / "a1_dependency_scheduler.cpp"),
            "-o",
            str(output),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    library = ctypes.CDLL(str(output))
    function = library.CheckDependencyScheduler
    function.argtypes = [ctypes.c_uint]
    function.restype = ctypes.c_int
    return function


@pytest.mark.parametrize(
    "case",
    range(8),
    ids=[
        "diamond-full-publication-and-gated-chain",
        "idempotence-and-invalid-transitions",
        "unflagged-producer",
        "predicate-exclusion",
        "stale-entry-and-replay-reset",
        "malformed-plan",
        "cycle",
        "mixed-producers-and-data-ready-gate",
    ],
)
def test_a1_dependency_scheduler(scheduler_checks, case):
    failure_line = scheduler_checks(case)
    assert failure_line == 0, f"C++ scheduling invariant failed at line {failure_line}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
