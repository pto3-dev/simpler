# Copyright (c) PyPTO Contributors.
# SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
"""Compose current A1 leaf sources into a device-dispatched entry."""

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

INCLUDE = re.compile(r'^\s*#\s*include\s*([<"])([^>"\n]+)[>"]\s*$', re.MULTILINE)
ENTRY = re.compile(r'extern\s+"C"\s+__global__\s+(?:AICORE|__aicore__)\s+void\s+(\w+)')


@dataclass(frozen=True)
class _VerifiedLeafCompletion:
    """Private result of object/context verification, bound to one composed body."""

    identity: str
    body_sha256: str
    headers: tuple[tuple[str, str], ...] = ()


def compose_leaf(
    source: Path, include_dirs: list[str], index: int, *, tensor_entry: bool = False,
    inline_entry: bool = False,
) -> tuple[str, list[str]]:
    """Inline local helpers per leaf namespace while sharing external headers."""
    seen = set()
    external = []
    defines = set()

    def expand(path):
        path = path.resolve()
        if path in seen:
            return ""
        seen.add(path)
        text = path.read_text()
        text = re.sub(r"^\s*#pragma once\s*$", "", text, flags=re.MULTILINE)

        def include(match):
            delimiter, name = match.groups()
            if delimiter == "<" or name in ("tensor.h",):
                external.append(
                    f"#include {delimiter}{name}{'>' if delimiter == '<' else chr(34)}"
                )
                return ""
            for directory in (
                path.parent,
                *(Path(directory) for directory in include_dirs),
            ):
                candidate = directory / name
                if candidate.is_file():
                    return expand(candidate)
            raise FileNotFoundError(f"Cannot resolve local include {name} in {path}")

        text = INCLUDE.sub(include, text)
        defines.update(re.findall(r"^\s*#\s*define\s+(\w+)", text, re.MULTILINE))
        return text

    text = expand(source)
    entries = ENTRY.findall(text)
    if not entries and tensor_entry and re.search(r"\bvoid\s+kernel_entry\s*\(", text):
        text += ('\nextern "C" __global__ AICORE void PyptoA1TensorEntry(__gm__ int64_t *args) {\n'
                 '    kernel_entry(args);\n}\n')
        entries = ENTRY.findall(text)
    if len(entries) != 1:
        raise ValueError(f"Expected one global entry in {source}: {entries}")
    # Model roots inline the adapter to avoid an A1 out-of-line call boundary
    # that can stall vector leaves. Legacy single-artifact composition retains
    # its existing entry policy unless the caller explicitly requests inlining.
    attribute = "always_inline" if inline_entry else "noinline"
    text = ENTRY.sub(f"__aicore__ __attribute__(({attribute})) void device_entry", text)
    # Generated tensor adapters use C linkage; each namespace needs its own adapter.
    text = text.replace('extern "C" __aicore__', "__aicore__")
    if re.search(r"\b__global__\b", text):
        raise ValueError(f"Unconverted global entry in {source}")
    end = "\n".join(
        f"#undef {name}"
        for name in sorted(defines)
        if name not in ("__gm__", "__aicore__")
    )
    return f"namespace leaf_{index} {{\n{text}\n}}\n{end}\n", external


def compose_root(bodies: list[str], includes: list[str]) -> str:
    cases = "\n".join(
        f"        case {index}: leaf_{index}::device_entry(child_args); break;"
        for index in range(len(bodies))
    )
    return (
        "\n".join(dict.fromkeys(includes))
        + '\n#include "device_program.h"\n'
        + "\n".join(bodies)
        + f"""
extern "C" __global__ AICORE void DeviceModelRoot(__gm__ int64_t *args) {{
    auto *table = reinterpret_cast<__gm__ Tensor *>(args[0]);
    auto *scratch = reinterpret_cast<__gm__ Tensor *>(args[1]);
    auto *control = reinterpret_cast<__gm__ Tensor *>(args[2]);
    auto *commands = reinterpret_cast<__gm__ simpler::a1::ProgramCommand *>(table->buffer.addr);
    auto *states = reinterpret_cast<__gm__ simpler::a1::ProgramCoreState *>(scratch->buffer.addr);
    auto *config = reinterpret_cast<__gm__ int32_t *>(control->buffer.addr);
    const uint32_t core = get_block_idx();
    const uint32_t cores = get_block_num();
    simpler::a1::ProgramRefresh(states + core);
    if (config[0] <= 0 || static_cast<uint32_t>(config[0]) > table->shapes[0] ||
        config[1] != static_cast<int32_t>(cores) || config[2] <= 0) {{
        states[core].error = 0x7ffffffe;
        simpler::a1::ProgramPublish(states + core);
        return;
    }}
    if (states[core].error) return;
    uint32_t sense = states[core].arrived ^ 1;
    for (uint32_t stage = 0; stage < static_cast<uint32_t>(config[0]); ++stage) {{
        const auto *command = commands + stage;
        if (command->cores != cores || command->function >= {len(bodies)}) {{
            states[core].error = 0x7fffffff;
            simpler::a1::ProgramPublish(states + core);
            return;
        }}
        auto *child_args = reinterpret_cast<__gm__ int64_t *>(command->arguments);
        switch (command->function) {{
{cases}
        }}
        if (!simpler::a1::ProgramBarrier(states, core, cores, sense, stage + 1, config[2])) return;
        sense ^= 1;
    }}
}}
"""
    )


def compose_dependency_root(
    bodies: list[str],
    includes: list[str],
    *,
    _completion_certificates: list[_VerifiedLeafCompletion | None] | None = None,
) -> str:
    """Compose a gated AICPU-mailbox root for same-grid coupled-core leaves."""
    if not bodies:
        raise ValueError("A1 dependency root requires at least one function")
    certificates = _completion_certificates or [None] * len(bodies)
    if len(certificates) != len(bodies):
        raise ValueError("A1 completion certificates must match the deduplicated cases")
    verified = [
        isinstance(item, _VerifiedLeafCompletion)
        and re.fullmatch(r"[0-9a-f]{64}", item.identity) is not None
        and item.body_sha256 == hashlib.sha256(body.encode()).hexdigest()
        for body, item in zip(bodies, certificates, strict=True)
    ]
    cases = "\n".join(
        f"        case {index}: leaf_{index}::device_entry(child_args); break;"
        for index in range(len(bodies))
    )
    completion = "        MailboxCoreComplete(state, sequence);"
    if any(verified):
        cases = "\n".join(
            f"        case {index}: leaf_{index}::device_entry(child_args); "
            f"MailboxCoreComplete{'<true>' if certified else ''}(state, sequence); break;"
            for index, certified in enumerate(verified)
        )
        completion = ""
    return (
        "\n".join(dict.fromkeys(includes))
        + '\n#include "dependency_core.h"\n'
        + "\n".join(bodies)
        + f"""
extern "C" __global__ AICORE void DependencyModelRoot(__gm__ int64_t *args) {{
    using namespace simpler::a1;
    auto *wire = reinterpret_cast<__gm__ Tensor *>(args[0]);
    auto *header = reinterpret_cast<__gm__ DependencyMailboxHeader *>(wire->buffer.addr);
    MailboxCoreAcquire(header);
    const uint32_t core = get_block_idx();
    const uint32_t cores = get_block_num();
    if (header->version != kDependencyMailboxVersion || !header->task_count ||
        header->task_count > kDependencyMailboxMaxTasks || header->core_count != cores ||
        !cores || cores > 8 || header->function_count != {len(bodies)} ||
        wire->ndims != 1 || header->capacity_bytes > wire->shapes[0] * 4) return;
    const DependencyMailboxLayout layout(header->task_count, header->edge_count, cores);
    if (layout.bytes > header->capacity_bytes) return;
    auto *base = reinterpret_cast<__gm__ uint8_t *>(header);
    auto *state = reinterpret_cast<__gm__ DependencyMailboxCore *>(base + layout.cores) + core;
    auto *commands = reinterpret_cast<__gm__ DependencyMailboxCommand *>(base + layout.commands);
    auto *gates = reinterpret_cast<__gm__ DependencyMailboxGate *>(base + layout.gates);
    MailboxCoreAcquire(state);
    const uint64_t epoch = state->epoch + 1;
    if (!epoch || !MailboxCoreBegin(header, state, epoch)) return;
    for (uint64_t sequence = 1; sequence <= header->task_count; ++sequence) {{
        auto *command = commands + (sequence - 1) % kDependencyMailboxSlots;
        if (!MailboxCoreReceive(header, state, command, epoch, sequence)) return;
        if (command->task >= header->task_count || command->function >= {len(bodies)}) {{
            MailboxCoreFail(state, 5);
            return;
        }}
        if (!MailboxCoreGate(header, state, gates + command->task, epoch)) return;
        // Completion already drains and invalidates the entire cache after
        // each leaf. Only disjoint mailbox metadata is read between leaves;
        // the first leaf still acquires external inputs on every invocation.
        if (sequence == 1)
            dcci(static_cast<__gm__ uint64_t *>(nullptr), cache_line_t::ENTIRE_DATA_CACHE);
        auto *child_args = reinterpret_cast<__gm__ int64_t *>(command->arguments);
        switch (command->function) {{
{cases}
        }}
{completion}
    }}
}}
"""
    )
