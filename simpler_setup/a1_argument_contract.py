# SPDX-License-Identifier: Apache-2.0
"""Read tensor access declarations from an adjacent compiler-owned A1 artifact."""

import hashlib
import json
import re
from pathlib import Path
from typing import Any

_CANN_ENTRY = (
    b'\nextern "C" __global__ AICORE void PyptoA1TensorEntry(__gm__ int64_t* args) {\n'
    b"    kernel_entry(args);\n}\n"
)


def compiled_tensor_contract(source: str | Path) -> dict[str, Any] | None:
    """Bind compiler parameter directions to the exact external CANN wrapper.

    Unknown external sources have no contract: callers must retain conservative
    read/write access. Present but inconsistent compiler artifacts are errors.
    Output parameters describe existing buffers, not permission to allocate or
    rebind them. This declaration grants no completion/cache-elision permission.
    """
    source = Path(source)
    if not source.name.endswith(".cann.cpp"):
        return None
    wrapper = source.with_name(source.name.removesuffix(".cann.cpp") + ".cpp")
    logical = wrapper.with_suffix(".logical-entry.json")
    metadata = source.parent.parent.parent / "compiled_meta.json"
    if not all(path.is_file() for path in (wrapper, logical, metadata)):
        return None
    wrapper_bytes = wrapper.read_bytes()
    source_bytes = source.read_bytes()
    logical_bytes = logical.read_bytes()
    metadata_bytes = metadata.read_bytes()
    declaration = json.loads(logical_bytes)
    compiled = json.loads(metadata_bytes)
    wrapper_digest = hashlib.sha256(wrapper_bytes).hexdigest()
    if (
        source_bytes != wrapper_bytes + _CANN_ENTRY
        or declaration.get("schema") != 1
        or declaration.get("target") != "a1"
        or declaration.get("stage") != "compiler-declared-entry"
        or declaration.get("entry_policy") != "a1-typed-logical-entry.v1"
        or declaration.get("source_sha256") != wrapper_digest
        or compiled.get("schema") != 2
        or compiled.get("platform") != "a1"
        or compiled.get("backend_type") != "Ascend310P"
    ):
        raise ValueError(f"A1 tensor contract does not match compiled source: {source}")
    parameters = compiled.get("params")
    if not isinstance(parameters, list) or not parameters:
        raise ValueError(f"A1 tensor contract has no parameter declarations: {metadata}")
    labels = re.findall(r"// Unpack tensor: (\w+)", wrapper_bytes.decode())
    if len(labels) != len(parameters):
        raise ValueError(f"A1 tensor contract has a different parameter count: {source}")
    directions = []
    for label, parameter in zip(labels, parameters, strict=True):
        name = parameter.get("name")
        direction = parameter.get("direction")
        if (
            not isinstance(name, str)
            or label not in (name, f"{name}__ssa_v0")
            or direction not in ("In", "Out", "InOut")
            or not isinstance(parameter.get("shape"), list)
            or not parameter["shape"]
        ):
            raise ValueError(f"A1 tensor contract has an invalid parameter {label}: {metadata}")
        directions.append(direction)
    return {
        "source_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "wrapper_sha256": wrapper_digest,
        "logical_metadata_sha256": hashlib.sha256(logical_bytes).hexdigest(),
        "compiled_metadata_sha256": hashlib.sha256(metadata_bytes).hexdigest(),
        "directions": directions,
    }
