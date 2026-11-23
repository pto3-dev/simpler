# Copyright (c) PyPTO Contributors.
# SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
"""View-sensitive RAW/WAR/WAW dependencies for standard A1 artifacts."""

import ctypes
import subprocess
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def plan_checks(tmp_path_factory):
    root = Path(__file__).resolve().parents[3]
    output = tmp_path_factory.mktemp("a1-dependency-plan") / "checks.so"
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
            *[item for directory in ("src/common", "src/common/task_interface", "src/common/platform/include", "src/common/platform/include/common", "src/common/log/include") for item in ("-I", str(root / directory))],
         *[str(root / source) for source in ("src/common/host_build_graph/host/tensormap.cpp", "src/common/task_interface/assert_compat.cpp", "src/common/log/unified_log_host.cpp", "src/common/log/host_log.cpp")],
         str(Path(__file__).with_name("kernels") / "a1_dependency_plan_builder.cpp"),
            "-o",
            str(output),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    function = ctypes.CDLL(str(output)).CheckDependencyPlanBuilder
    function.argtypes = [ctypes.c_uint]
    function.restype = ctypes.c_int
    return function


@pytest.mark.parametrize(
    "case",
    range(10),
    ids=[
        "raw-war-waw",
        "split-shared-reader-history",
        "same-task-aliases",
        "explicit-dependencies",
        "invalid-ranges",
        "randomized-view-oracle",
        "ordered-generation-dedup",
        "reset-and-live-growth", "typed-pointer-alias-and-owner", "wide-interval-and-null",
    ],
)
def test_a1_dependency_plan_builder(plan_checks, case):
    failure_line = plan_checks(case)
    assert failure_line == 0, (
        f"dependency plan invariant failed at C++ line {failure_line}"
    )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
