# Copyright (c) PyPTO Contributors.
# SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
"""Compile A1 per-core roots from compiler-owned typed logical entries."""

from __future__ import annotations

import hashlib
import importlib
import json
import re
import struct
import subprocess
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .a1_dependency_graph import _artifact_kernels, _case_identity, _CompletionImports
from .a1_device_program_codegen import compose_leaf
from .elf_parser import allocated_section_fingerprints

_TENSOR_SHIM = (
    b'\nextern "C" __global__ AICORE void PyptoA1TensorEntry(__gm__ int64_t* args) {\n'
    b"    kernel_entry(args);\n}\n"
)
_HEADER = struct.Struct("<QQQ8IQ4I")
_CONTROL = struct.Struct("<4Q")
_MAGIC = 0x41314441474D504D
_CACHE_LINE = 128
_CONTROL_OFFSET = _CACHE_LINE
_MIN_TELEMETRY_BYTES = 2 * _CACHE_LINE


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _logical_entry(source: Path) -> tuple[int, dict[str, str]]:
    original = (
        source.with_name(source.name.removesuffix(".cann.cpp") + ".cpp")
        if source.name.endswith(".cann.cpp")
        else source
    )
    sidecar = original.with_suffix(".logical-entry.json")
    metadata = json.loads(sidecar.read_bytes())
    signature = {
        "return": "void",
        "parameters": ["__gm__ int64_t*", "int32_t", "int32_t"],
        "linkage": "static",
        "always_inline": True,
    }
    if (
        metadata.get("schema") != 1
        or metadata.get("target") != "a1"
        or metadata.get("stage") != "compiler-declared-entry"
        or metadata.get("entry") != "__pypto_a1_task_entry"
        or metadata.get("entry_policy") != "a1-typed-logical-entry.v1"
        or metadata.get("signature") != signature
        or metadata.get("standalone_entry") != "kernel_entry"
        or metadata.get("source_sha256") != _sha(original)
        or metadata.get("completion_elision_authorized") is not False
        or metadata.get("required_root_completion") != "full"
        or original.parent.name not in ("aic", "aiv")
    ):
        raise ValueError(f"Source has no current compiler-owned typed A1 entry: {source}")
    if source != original and source.read_bytes() != original.read_bytes() + _TENSOR_SHIM:
        raise ValueError(f"Standalone shim differs from its compiler-owned source: {source}")
    pins = {str(path): _sha(path) for path in sorted({source, original, sidecar})}
    return (0 if original.parent.name == "aic" else 1), pins


def _validate_control_policy(command_version: int, defer_gate_control: bool) -> None:
    if type(command_version) is not int or command_version not in (1, 2):
        raise ValueError(f"Unsupported per-core command version: {command_version!r}")
    if type(defer_gate_control) is not bool or (defer_gate_control and command_version != 2):
        raise ValueError("Deferred gate control requires a boolean selector and V2 leased commands")


_INDEPENDENT_WRAPPER = """
extern "C" __aicore__ __attribute__((noinline, used))
void replay_leaf(__gm__ int64_t *args, int32_t logical, int32_t count) {
    __pypto_a1_task_entry(args, logical, count);
}
extern "C" __global__ AICORE void PyptoA1TensorEntry(__gm__ int64_t *args) {
    replay_leaf(args, 0, 1);
}
"""


def _compile_independent_leaf(item, directory, isa_root):
    from pypto.runtime.elf_parser import extract_text_section
    from pypto.runtime.kernel_compiler import KernelCompiler

    index, (source, include_dirs, kind) = item
    leaf_dir = directory / f"leaf_{index:02d}"
    leaf_dir.mkdir(parents=True, exist_ok=True)
    # The compiler-checked standalone shim is equivalent to the wrapper's
    # CANN entry. Strip it before adding the addressable logical entry.
    content = source.read_bytes().removesuffix(_TENSOR_SHIM)
    leaf_source = leaf_dir / "leaf.cpp"
    leaf_source.write_bytes(content + _INDEPENDENT_WRAPPER.encode())
    image = KernelCompiler("a1").compile_incore(
        str(leaf_source), core_type=("aic", "aiv")[kind], runtime_name="host_build_graph",
        pto_isa_root=isa_root, extra_include_dirs=include_dirs, build_dir=str(leaf_dir),
    )
    elf = leaf_dir / "leaf.elf"
    elf.write_bytes(image)
    if set(allocated_section_fingerprints(image)) != {".text"}:
        raise ValueError(f"A1 leaf requires allocated data beyond .text: {source}")
    table = subprocess.check_output(["readelf", "-SWs", str(elf)], text=True)
    sections = re.findall(r"^\s*\[\s*(\d+)\]\s+\.text\s+PROGBITS", table, re.M)
    symbols = [line.split() for line in table.splitlines() if line.endswith(" replay_leaf")]
    if (len(sections) != 1 or len(symbols) != 1
            or symbols[0][3:5] != ["FUNC", "GLOBAL"] or symbols[0][6] != sections[0]):
        raise ValueError(f"A1 leaf has no global logical entry in .text: {source}")
    relocations = subprocess.check_output(["readelf", "-Wr", str(elf)], text=True)
    if re.search(r"Relocation section '\.rela?\.text", relocations):
        raise ValueError(f"A1 leaf has unapplied text relocations: {source}")
    text = extract_text_section(image)
    offset = int(symbols[0][1], 16)
    size = int(symbols[0][2])
    if offset % 4 or size <= 0 or offset + size > len(text):
        raise ValueError(f"A1 logical entry is outside its executable bytes: {source}")
    return text, offset


def _compose_root(
    bodies: list[str], includes: list[str], *, command_version: int = 1, defer_gate_control: bool = False,
    entry_table_addr: int | None = None,
) -> str:
    _validate_control_policy(command_version, defer_gate_control)
    receive = "GmDagCoreReceive<true>" if defer_gate_control else "GmDagCoreReceive"
    failure = """
            auto *base = reinterpret_cast<__gm__ uint8_t *>(header);
            auto *reply = reinterpret_cast<__gm__ pc::GmReply *>(base + session.layout.replies);
            pc::GmCoreExit(reply + session.worker.core, session.worker, pc::GmCoreStatus::Invalid);
            return;
"""
    if entry_table_addr is None:
        cases = "\n".join(
            f"        case {index}: leaf_{index}::__pypto_a1_task_entry(child_args, logical, count); break;"
            for index in range(len(bodies))
        )
        dispatch = f"""
        switch (invocation.function) {{
{cases}
        default: {{
{failure}
        }}
        }}
"""
        preamble = "\n".join(dict.fromkeys(includes)) + "\n" + "\n".join(bodies)
    else:
        preamble = '#include <pto/pto-inst.hpp>\n#include "tensor.h"\n'
        dispatch = f"""
        using Leaf = void (*)(__gm__ int64_t *, int32_t, int32_t);
        auto *entries = reinterpret_cast<__gm__ const uint64_t *>({entry_table_addr}ULL);
        if (invocation.function >= {len(bodies)} || entries[invocation.function] == 0) {{
{failure}
        }}
        reinterpret_cast<Leaf>(entries[invocation.function])(child_args, logical, count);
"""
    return (
        preamble
        + '\n#include "core_task_dag_entry.h"\n'
        + f"""
extern "C" __global__ AICORE void PerCoreDependencyModelRoot(__gm__ int64_t *args) {{
    namespace pc = simpler::a1::per_core;
    pc::GmCoreDrain();
    auto *tensor = reinterpret_cast<__gm__ Tensor *>(args[0]);
    auto *header = reinterpret_cast<__gm__ pc::GmDagHeader *>(tensor->buffer.addr);
    pc::GmCoreAcquire(header);
    if (tensor->start_offset != 0 || tensor->ndims != 1 ||
        header->capacity_bytes > static_cast<uint64_t>(tensor->shapes[0]) * 4 ||
        header->function_count != {len(bodies)}) return;
    pc::GmDagWorkerSession session;
    if (pc::GmDagCoreBegin(header, get_block_idx(), get_block_num(), session, {command_version}) != pc::GmCoreStatus::Ready)
        return;
    pc::GmInvocation invocation;
    while (pc::{receive}(header, session, invocation) == pc::GmCoreStatus::Ready) {{
        auto *child_args = reinterpret_cast<__gm__ int64_t *>(invocation.arguments);
        const int32_t logical = static_cast<int32_t>(invocation.logical_index);
        const int32_t count = static_cast<int32_t>(invocation.logical_count);
{dispatch}
        if (pc::GmDagCoreComplete(header, session) != pc::GmCoreStatus::Ready) return;
    }}
}}
"""
    )


def build_per_core_dependency_root_group(
    artifacts: list[Path],
    isa_source_root: Path,
    directory: Path,
    *,
    _completion_sources: dict | None = None,
    command_version: int = 1,
    defer_gate_control: bool = False,
    upload_leaves: Callable[[list[tuple[bytes, int]]], int] | None = None,
) -> tuple[bytes, list[dict[int, int]], list[int]]:
    """Link typed entries while preserving each recorded logical launch count.

    Standalone completion proofs may establish alias identity for deduplication.
    They never authorize logical-entry completion elision: every task drains.
    The caller passes the returned kind table to ChipWorker's grouped preparation.
    """
    runner = importlib.import_module("pypto.runtime.a1_runner")
    compiler = importlib.import_module("pypto.runtime.kernel_compiler").KernelCompiler

    _validate_control_policy(command_version, defer_gate_control)
    if not artifacts:
        raise ValueError("per-core dependency root requires at least one artifact")
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    imports = _CompletionImports(isa_source_root, _completion_sources)
    bodies, includes, extra, mappings, kinds = [], [], [], [], []
    identities, pins = {}, {}
    independent_sources = []
    generated_sources = {}
    for artifact in artifacts:
        mapping = {}
        for kernel in _artifact_kernels(artifact):
            source = Path(kernel["source"]).resolve()
            paths = [str(source.parent), *(kernel.get("extra_include_dirs") or [])]
            kind, current_pins = _logical_entry(source)
            for path, pin in current_pins.items():
                if path in pins and pins[path] != pin:
                    raise ValueError(f"Logical entry changed during composition: {path}")
                pins[path] = pin
            # Built-in generated leaves only include SDK headers and tensor.h.
            # Keep template-local headers and external provenance isolated.
            if (
                not kernel.get("external", False)
                and not kernel.get("extra_include_dirs")
                and not (source.parent / "tensor.h").exists()
                and set(re.findall(r"^\s*#include\s+([^\n]+)", source.read_text(), re.M))
                    == {'<cstdint>', '<pto/pto-inst.hpp>', '"tensor.h"'}
            ):
                key = (kind, current_pins[str(source)], source.name)
                canonical = generated_sources.setdefault(key, source)
                if canonical != source:
                    source = canonical
                    paths = [str(source.parent)]
                    kernel = {**kernel, "source": str(source)}
            proof = imports.verify(source, paths)
            normalized, external = compose_leaf(source, paths, 0, tensor_entry=True, inline_entry=True)
            if normalized.count("void __pypto_a1_task_entry(") != 1:
                raise ValueError(f"Ambiguous logical entry after composition: {source}")
            identity = (kind, _case_identity(normalized, external, paths, kernel, proof))
            case = identities.get(identity)
            if case is None:
                case = len(bodies)
                body, headers = compose_leaf(source, paths, case, tensor_entry=True, inline_entry=True)
                identities[identity] = case
                bodies.append(body)
                includes.extend(headers)
                extra.extend(paths)
                kinds.append(kind)
                if upload_leaves is not None:
                    independent_sources.append((source, paths, kind))
            mapping[kernel["func_id"]] = case
        mappings.append(mapping)
    imports.recheck()
    runtime = Path(__file__).resolve().parents[1]
    isa_root = runner._resolve_isa_source(isa_source_root)
    leaves = []
    entry_table_addr = None
    if upload_leaves is not None:
        with ThreadPoolExecutor(max_workers=2) as pool:
            leaves = list(pool.map(
                lambda item: _compile_independent_leaf(item, directory, isa_root),
                enumerate(independent_sources),
            ))
        entry_table_addr = upload_leaves(leaves)
        if entry_table_addr <= 0 or entry_table_addr % 8:
            raise ValueError("Invalid A1 device entry table address")
    source = directory / "per_core_dependency_root.cpp"
    source.write_text(
        _compose_root(
            bodies, includes, command_version=command_version, defer_gate_control=defer_gate_control,
            entry_table_addr=entry_table_addr,
        ),
        encoding="utf-8",
    )
    image = compiler("a1").compile_incore(
        str(source),
        core_type="aic",
        runtime_name="host_build_graph",
        pto_isa_root=isa_root,
        extra_include_dirs=list(
            dict.fromkeys(
                [
                    *(extra if upload_leaves is None else ()),
                    str(runtime / "src/a1/runtime/per_core/runtime"),
                    str(runtime / "src/a1/runtime/host_build_graph/runtime"),
                ]
            )
        ),
        build_dir=str(directory),
    )
    imports.recheck()
    for path, pin in pins.items():
        if _sha(Path(path)) != pin:
            raise ValueError(f"Logical entry changed during root compilation: {path}")
    from pypto.runtime.elf_parser import extract_text_section as root_text

    metadata = {
        "entry": "PerCoreDependencyModelRoot",
        "command_version": command_version,
        "defer_gate_control": defer_gate_control,
        "functions": len(bodies),
        "logical_task_kinds": kinds,
        "mappings": mappings,
        "source_pins": pins,
        "source_sha256": _sha(source),
        "object_sha256": hashlib.sha256(image).hexdigest(),
        "completion_policy": "full",
        "leaf_linkage": "independent-gm" if leaves else "linked-switch",
        "root_text_bytes": len(root_text(image)) if leaves else None,
        "independent_leaves": [
            {"offset": offset, "text_bytes": len(code), "text_sha256": hashlib.sha256(code).hexdigest()}
            for code, offset in leaves
        ],
        "standalone_proofs_used_for_elision": False,
    }
    (directory / "per_core_root.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return image, mappings, kinds


def decode_per_core_status(raw: bytes) -> dict[str, int]:
    """Decode borrowed telemetry after completion, outside capture and timing."""
    if len(raw) < _MIN_TELEMETRY_BYTES:
        raise ValueError("Truncated A1 per-core telemetry")
    fields = _HEADER.unpack_from(raw)
    (
        magic,
        capacity,
        _,
        version,
        nodes,
        edges,
        parts,
        cores,
        functions,
        _,
        reserved,
        done,
        status,
        completed,
        complete_parts,
        early_parts,
    ) = fields
    if magic != _MAGIC or version not in (1, 2) or reserved or capacity > len(raw):
        raise ValueError("Invalid A1 per-core telemetry header")
    _, epoch, abort, stop = _CONTROL.unpack_from(raw, _CONTROL_OFFSET)
    return {
        "command_version": version,
        "epoch": epoch,
        "done": done,
        "abort": abort,
        "stop": stop,
        "status": status,
        "completed": completed,
        "completed_parts": complete_parts,
        "early_parts": early_parts,
        "tasks": nodes,
        "edges": edges,
        "parts": parts,
        "cores": cores,
        "functions": functions,
    }
