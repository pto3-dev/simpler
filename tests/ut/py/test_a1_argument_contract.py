# SPDX-License-Identifier: Apache-2.0
"""External task access requires matching compiler metadata and physical ABI."""

import hashlib
import json

import pytest
from simpler_setup.a1_argument_contract import compiled_tensor_contract


@pytest.fixture
def artifact(tmp_path):
    kernel = tmp_path / "kernels/aiv/probe.cpp"
    kernel.parent.mkdir(parents=True)
    wrapper = "// Unpack tensor: x__ssa_v0\n// Unpack tensor: out__ssa_v0\n"
    kernel.write_text(wrapper)
    source = kernel.with_name("probe.cann.cpp")
    source.write_text(
        wrapper
        + '\nextern "C" __global__ AICORE void PyptoA1TensorEntry(__gm__ int64_t* args) {\n'
        + "    kernel_entry(args);\n}\n"
    )
    logical = kernel.with_suffix(".logical-entry.json")
    logical.write_text(
        json.dumps(
            {
                "schema": 1,
                "target": "a1",
                "stage": "compiler-declared-entry",
                "entry_policy": "a1-typed-logical-entry.v1",
                "source_sha256": hashlib.sha256(kernel.read_bytes()).hexdigest(),
            }
        )
    )
    metadata = tmp_path / "compiled_meta.json"
    metadata.write_text(
        json.dumps(
            {
                "schema": 2,
                "platform": "a1",
                "backend_type": "Ascend310P",
                "params": [
                    {"name": "x", "shape": [16], "direction": "In"},
                    {"name": "out", "shape": [16], "direction": "Out"},
                ],
            }
        )
    )
    return source, kernel, logical, metadata


def test_matching_compiler_access_and_source_pins(artifact):
    source, wrapper, logical, metadata = artifact
    contract = compiled_tensor_contract(source)
    assert contract["directions"] == ["In", "Out"]
    for key, path in (
        ("source_sha256", source),
        ("wrapper_sha256", wrapper),
        ("logical_metadata_sha256", logical),
        ("compiled_metadata_sha256", metadata),
    ):
        assert contract[key] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert "completion_elision_authorized" not in contract


@pytest.mark.parametrize("missing", [1, 2, 3])
def test_unknown_artifact_retains_conservative_access(artifact, missing):
    artifact[missing].unlink()
    assert compiled_tensor_contract(artifact[0]) is None


def test_arbitrary_external_source_has_no_compiler_access(tmp_path):
    assert compiled_tensor_contract(tmp_path / "unknown.cpp") is None


@pytest.mark.parametrize("damage", ["source", "wrapper", "hash", "platform", "order", "count", "direction"])
def test_inconsistent_artifact_is_rejected(artifact, damage):
    source, wrapper, logical, metadata = artifact
    if damage in ("source", "wrapper"):
        path = source if damage == "source" else wrapper
        path.write_text(path.read_text() + "\nchanged();\n")
    elif damage == "hash":
        data = json.loads(logical.read_text())
        data["source_sha256"] = "0" * 64
        logical.write_text(json.dumps(data))
    else:
        data = json.loads(metadata.read_text())
        if damage == "platform":
            data["platform"] = "a2a3"
        elif damage == "order":
            data["params"].reverse()
        elif damage == "count":
            data["params"].pop()
        else:
            data["params"][0]["direction"] = "NoDep"
        metadata.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="A1 tensor contract"):
        compiled_tensor_contract(source)


def test_inout_is_preserved_and_contract_identity_changes(artifact):
    source, _, _, metadata = artifact
    before = compiled_tensor_contract(source)
    data = json.loads(metadata.read_text())
    data["params"][1]["direction"] = "InOut"
    metadata.write_text(json.dumps(data))
    after = compiled_tensor_contract(source)
    assert after["directions"] == ["In", "InOut"]
    assert after["compiled_metadata_sha256"] != before["compiled_metadata_sha256"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
