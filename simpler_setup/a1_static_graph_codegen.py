# Copyright (c) PyPTO Contributors.
# SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
"""Link static A1 leaf sources into one canonical ChipCallable device entry."""

import re
from pathlib import Path


INCLUDE = re.compile(r'^\s*#\s*include\s*([<"])([^>"\n]+)[>"]\s*$', re.MULTILINE)
ENTRY = re.compile(r'extern\s+"C"\s+__global__\s+(?:AICORE|__aicore__)\s+void\s+(\w+)')


def compose_leaf(source: Path, include_dirs: list[str], index: int) -> tuple[str, list[str]]:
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
        text = re.sub(r'^\s*#pragma once\s*$', '', text, flags=re.MULTILINE)

        def include(match):
            delimiter, name = match.groups()
            if delimiter == '<' or name in ('tensor.h',):
                external.append(f'#include {delimiter}{name}{">" if delimiter == "<" else chr(34)}')
                return ''
            for directory in (path.parent, *(Path(directory) for directory in include_dirs)):
                candidate = directory / name
                if candidate.is_file():
                    return expand(candidate)
            raise FileNotFoundError(f"Cannot resolve local include {name} in {path}")

        text = INCLUDE.sub(include, text)
        defines.update(re.findall(r'^\s*#\s*define\s+(\w+)', text, re.MULTILINE))
        return text

    text = expand(source)
    entries = ENTRY.findall(text)
    if len(entries) != 1:
        raise ValueError(f"Expected one global entry in {source}: {entries}")
    text = ENTRY.sub('__aicore__ __attribute__((noinline)) void device_entry', text)
    # Generated tensor adapters use C linkage; each namespace needs its own adapter.
    text = text.replace('extern "C" __aicore__', '__aicore__')
    if re.search(r'\b__global__\b', text):
        raise ValueError(f"Unconverted global entry in {source}")
    end = '\n'.join(f'#undef {name}' for name in sorted(defines) if name not in ('__gm__', '__aicore__'))
    return f'namespace leaf_{index} {{\n{text}\n}}\n{end}\n', external


def compose_root(bodies: list[str], includes: list[str]) -> str:
    cases = '\n'.join(f'        case {index}: leaf_{index}::device_entry(child_args); break;'
                      for index in range(len(bodies)))
    return '\n'.join(dict.fromkeys(includes)) + '\n#include "static_graph_program.h"\n' + '\n'.join(bodies) + f'''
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
'''
