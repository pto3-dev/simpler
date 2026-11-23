# Copyright (c) PyPTO Contributors.
# SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
"""Serial fragment composition preserves complete DAGs and input ownership."""

import importlib
import subprocess
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def plan_group_checks(tmp_path_factory):
    root = Path(__file__).resolve().parents[3]
    output = tmp_path_factory.mktemp("a1-plan-group") / "checks"
    subprocess.run([
        "c++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
        "-I", str(root / "src/a1/runtime/host_build_graph/runtime"),
        str(Path(__file__).with_name("kernels") / "a1_dependency_plan_group.cpp"),
        "-o", str(output),
    ], check=True, capture_output=True, text=True)
    return output


@pytest.mark.parametrize("case", [
    "basic", "fork-join", "disconnected", "non-monotonic", "flags", "full-817",
    "randomized", "early-gate", "malformed", "limits", "empty", "input-ownership", "aliased-output",
])
def test_a1_dependency_plan_group(plan_group_checks, case):
    subprocess.run([str(plan_group_checks), case], check=True, capture_output=True, text=True)


def test_group_linker_preserves_native_signature_enums(tmp_path, monkeypatch):
    import json
    from pypto.runtime import a1_runner, kernel_compiler
    from simpler_setup.a1_dependency_graph import build_dependency_root_group

    source = tmp_path / "leaf.cpp"
    source.write_text('extern "C" __global__ AICORE void Entry(__gm__ int64_t *args) {}')
    artifacts = []
    for direction in ["INOUT", "IN"]:
        artifact = tmp_path / direction
        artifact.mkdir()
        (artifact / "compiled_meta.json").write_text(json.dumps({"platform": "a1", "backend_type": "Ascend310P"}))
        (artifact / "kernel_config.py").write_text(
            'from simpler.task_interface import ArgDirection\n'
            'RUNTIME_CONFIG = {"runtime": "host_build_graph"}\n'
            f'KERNELS = [{{"func_id": 19, "source": {str(source)!r}, "signature": [ArgDirection.{direction}]}}]\n'
        )
        artifacts.append(artifact)

    class SourceContractCompiler:
        def __init__(self, platform):
            assert platform == "a1"

        def compile_incore(self, source, **kwargs):
            generated = Path(source).read_text()
            assert generated.count("::device_entry(child_args)") == 2
            assert generated.count("__attribute__((always_inline)) void device_entry") == 2
            assert "__attribute__((noinline)) void device_entry" not in generated
            return b"source-contract-only"

    monkeypatch.setattr(kernel_compiler, "KernelCompiler", SourceContractCompiler)
    monkeypatch.setattr(a1_runner, "_resolve_isa_source", lambda root: str(root))
    image, maps = build_dependency_root_group([*artifacts, artifacts[0]], tmp_path, tmp_path / "root")
    assert image == b"source-contract-only"
    assert maps == [{19: 0}, {19: 1}, {19: 0}]


@pytest.fixture
def case_identity_key():
    identity = importlib.import_module("simpler_setup.a1_dependency_graph")._case_identity

    # Synthetic identities exercise key equality only. In the actual builder,
    # only successful _CompletionImports verification supplies this argument.
    def key(kernel, proof="a" * 64, external=None, paths=None, body="same-body"):
        return identity(
            body,
            ["#include <cstdint>"] if external is None else external,
            ["/bound"] if paths is None else paths,
            kernel,
            proof,
        )

    return key


@pytest.fixture
def case_identity_descriptor():
    return {
        "func_id": 0,
        "name": "K0",
        "source": "/bound/leaf.cann.cpp",
        "core_type": "aic",
        "external": True,
        "signature": ["INOUT", "INOUT"],
        "extra_include_dirs": ["/bound"],
    }


def test_case_identity_verified_alias_ignores_only_name(case_identity_key, case_identity_descriptor):
    original = case_identity_descriptor
    alias = dict(original, func_id=7, name="K7")
    assert case_identity_key(original) == case_identity_key(alias)
    assert original["name"] == "K0"


@pytest.mark.parametrize("proof", [None, "", "not-a-verified-identity", True, {"contract": "full"}])
def test_case_identity_unknown_or_malformed_keeps_name(case_identity_key, case_identity_descriptor, proof):
    original = case_identity_descriptor
    assert case_identity_key(original, proof) != case_identity_key(dict(original, name="K7"), proof)


@pytest.mark.parametrize(
    "field,value",
    [
        ("signature", ["IN", "INOUT"]),
        ("core_type", "aiv"),
        ("source", "/other/leaf.cann.cpp"),
        ("extra_include_dirs", ["/other"]),
        ("external", False),
        ("future_descriptor_field", "must-stay-distinct"),
    ],
)
def test_case_identity_preserves_other_descriptor_fields(
    case_identity_key, case_identity_descriptor, field, value
):
    alias = dict(case_identity_descriptor, name="K7")
    alias[field] = value
    assert case_identity_key(case_identity_descriptor) != case_identity_key(alias)


@pytest.mark.parametrize(
    "change",
    [
        {"proof": "b" * 64},
        {"proof": None},
        {"external": ["#include <different.hpp>"]},
        {"paths": ["/different"]},
        {"body": "different-body"},
    ],
)
def test_case_identity_preserves_proof_body_and_external_context(
    case_identity_key, case_identity_descriptor, change
):
    alias = dict(case_identity_descriptor, name="K7")
    assert case_identity_key(case_identity_descriptor) != case_identity_key(alias, **change)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
