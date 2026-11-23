# Copyright (c) PyPTO Contributors.
# SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
"""Export A1 core-boundary samples using the native Chip Swimlane schema.

A1 has no supported AICore system-counter intrinsic. Each physical worker
samples an AICPU-published clock at receive/start/end. These are core-local
boundaries with quantized timestamps, not instruction-counter measurements.
"""
import json
import struct
from pathlib import Path

_MAGIC = 0x41315357494D3031
_HEADER = struct.Struct("<QQIIII4Q8Q")
_PART = struct.Struct("<4Q8I8Q")
_NODE = struct.Struct("<8Q")
_PHASE = struct.Struct("<3Q4I3Q")
_PHASE_KINDS = ("complete", "dispatch", "resolve", "bootstrap", "graph_prepare", "fanin")


def decode_chip_swimlane(raw: bytes, deps: dict, names: dict) -> dict:
    """Validate a completed, synchronized capture and return native records.

    Args:
        raw: Root-owned diagnostic bytes copied after all streams drain.
        deps: Native dependency description of this same prepared root.
        names: Native callable_id_to_name map for its actual linked functions.
    """
    if len(raw) < _HEADER.size:
        raise ValueError("Truncated A1 Chip Swimlane header")
    header = _HEADER.unpack_from(raw)
    magic, capacity, nodes, parts, cores, version = header[:6]
    _, frequency, epoch, gap, begin, end = header[10:16]
    phase_capacity = (header[16] & 0xFFFFFFFF) if version == 2 else 0
    phase_count = (header[16] >> 32) if version == 2 else 0
    phase_dropped = header[17] if version == 2 else 0
    base_bytes = 128 + parts * 128 + nodes * 64
    if (magic != _MAGIC or version not in (1, 2) or not 0 < cores <= 8 or
            not 0 < nodes <= parts <= nodes * 8 or
            capacity != len(raw) or capacity != base_bytes + phase_capacity * _PHASE.size or
            phase_count > phase_capacity or phase_dropped or
            not frequency or not epoch or not 0 < begin <= end):
        raise ValueError("Invalid or incomplete A1 Chip Swimlane header")
    tasks = deps.get("tasks", [])
    if deps.get("runtime") != "host_build_graph" or len(tasks) != nodes:
        raise ValueError("Dependencies must describe this completed host_build_graph root")
    task_map = {int(task["task_id"]): task for task in tasks}
    if set(task_map) != set(range(nodes)):
        raise ValueError("Dependency task ids must cover the exact root")
    function_map = names.get("callable_id_to_name", {})
    core_rows, scheduler_rows, identities = [], [], set()
    counts = [0] * nodes
    logical_ids = set()
    zero_duration = 0
    max_start_lag = 0
    for index in range(parts):
        record = _PART.unpack_from(raw, 128 + index * 128)
        receive, start, finish, run = record[:4]
        core, node, logical, function, sequence = record[4:9]
        dispatch, complete, scheduler_epoch = record[12:15]
        if not (core < cores and node < nodes and run == scheduler_epoch == epoch and
                begin <= receive <= start <= finish <= end and
                begin <= dispatch <= complete <= end and finish <= complete):
            raise ValueError(f"Missing, stale or noncausal physical-core record {index}")
        if str(function) not in function_map:
            raise ValueError(f"Missing linked function name {function}")
        task = task_map[node]
        if (function not in task["kernel_ids"] or
                logical >= task["block_num"] or (node, logical) in logical_ids):
            raise ValueError(f"Physical record {index} disagrees with its dependency task")
        key = (core, sequence)
        if key in identities or not sequence:
            raise ValueError(f"Duplicate/invalid physical-core sequence {key}")
        identities.add(key)
        logical_ids.add((node, logical))
        counts[node] += 1
        zero_duration += finish == start
        max_start_lag = max(max_start_lag, dispatch - receive)
        core_rows.append([core, node, sequence, start, finish, start - receive, epoch])
        scheduler_rows.append([core, sequence, dispatch, complete, epoch])
    if counts != [task_map[node]["block_num"] for node in range(nodes)]:
        raise ValueError("Incomplete logical block coverage")
    core_rows.sort(key=lambda row: (row[0], row[2]))
    scheduler_rows.sort(key=lambda row: (row[0], row[1]))
    previous = {}
    for core, _, sequence, start, finish, _, _ in core_rows:
        if core in previous and (sequence <= previous[core][0] or start < previous[core][1]):
            raise ValueError(f"Nonmonotonic physical-core lane {core}")
        previous[core] = sequence, finish
    phases = []
    orchestration = []
    node_times = []
    for node in range(nodes):
        ready, first, last, first_fin, all_fin, run, orch_start, orch_end = _NODE.unpack_from(
            raw, 128 + parts * 128 + node * 64)
        if not (run == epoch and begin <= ready <= all_fin <= end and
                begin <= first <= last <= all_fin and first <= first_fin <= all_fin):
            raise ValueError(f"Missing/incomplete AICPU node record {node}")
        # A node can publish blocks in several waves; do not call the envelope
        # CPU busy time. Export exact observed boundary instants instead.
        if version == 1:
            for kind, when in (("release", ready), ("dispatch", first), ("complete", all_fin)):
                phases.append({"start_cycles": when, "end_cycles": when, "run_epoch": epoch,
                               "loop_iter": node, "kind": kind, "tasks_processed": 1, "task_id": node})
        elif orch_start or orch_end:
            if not begin <= orch_start <= orch_end <= end:
                raise ValueError(f"Invalid orchestration interval {node}")
            orchestration.append({"submit_idx": node, "task_id": node,
                                  "start_cycles": orch_start, "end_cycles": orch_end,
                                  "run_epoch": epoch})
        node_times.append({"task_id": node, "ready_cycles": ready,
                           "first_publish_cycles": first, "last_publish_cycles": last,
                           "first_finish_cycles": first_fin, "all_finish_cycles": all_fin})
    if version == 2:
        for index in range(phase_count):
            start, finish, run, kind, iteration, processed, task, *_ = _PHASE.unpack_from(
                raw, base_bytes + index * _PHASE.size)
            if not (run == epoch and begin <= start <= finish <= end and
                    kind < len(_PHASE_KINDS) and processed and (task == 0xFFFFFFFF or task < nodes)):
                raise ValueError(f"Invalid scheduler phase record {index}")
            phases.append({"start_cycles": start, "end_cycles": finish, "run_epoch": epoch,
                           "loop_iter": iteration, "kind": _PHASE_KINDS[kind],
                           "tasks_processed": processed, "task_id": None if task == 0xFFFFFFFF else task})
    phases.sort(key=lambda record: (record["start_cycles"], record["task_id"] or 0))
    records = {
        "chip_swimlane_level": 4,
        "metadata": {
            "runtime": "host_build_graph", "platform": "a1", "clock_freq_hz": frequency,
            "num_cores": cores, "core_types": ["aic"] * cores, "core_to_thread": [0] * cores,
            "clock_source": "aicpu_published_counter", "timestamp_kind": "sampled_core_boundaries",
            "physical_core_kind": "fused_cube_vector", "run_epoch": epoch,
            "max_clock_refresh_gap_cycles": gap,
            "max_clock_refresh_gap_us": gap * 1e6 / frequency,
            "observed_dispatch_to_sample_skew_cycles": max_start_lag,
            "zero_duration_samples": zero_duration,
            "scheduler_phase_kind": "measured_work_bearing_intervals" if version == 2 else "boundary_instants_not_busy_intervals",
            "scheduler_empty_poll_iterations": "not_recorded",
            "orchestrator_phase_kind": "measured_submit_intervals" if orchestration else "unavailable",
            "wire_version": version,
            "capture": {"committed": parts, "dropped": 0, "truncated": False},
        },
        "aicore_tasks": core_rows,
        "scheduler_tasks": {"producer": "aicpu", "records": scheduler_rows},
        "scheduler_records": {"streams": [{
            "platform": "a1", "producer": "aicpu", "scheduler_id": 0, "worker_id": 0,
            "core_type": "aicpu", "physical_core_id": None,
            "capture": {"committed": len(phases), "dropped": 0, "truncated": False},
            "records": phases,
        }]},
        "a1_node_observations": node_times,
    }
    if orchestration:
        records["aicpu_orchestrator_phases"] = [orchestration]
    return records



def export_chip_swimlane(raw: bytes, deps: dict, names: dict, directory: Path) -> dict:
    """Write validated native companion files into an existing/new directory."""
    records = decode_chip_swimlane(raw, deps, names)
    directory.mkdir(parents=True, exist_ok=True)
    for filename, data in (("chip_swimlane_records.json", records),
                           ("deps.json", deps), ("name_map.json", names)):
        (directory / filename).write_text(json.dumps(data, indent=2) + "\n")
    return records
