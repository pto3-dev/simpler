# Copyright (c) PyPTO Contributors.
# SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
"""Native A1 export coverage, timing limits, identity and converter compatibility."""
import copy
import struct

import pytest

from simpler_setup.tools.a1_native_chip_swimlane import decode_chip_swimlane, export_chip_swimlane


def native_capture():
    raw = bytearray(128 + 2 * 128 + 64)
    struct.pack_into("<QQIIII4Q8Q", raw, 0, 0x41315357494D3031, len(raw),
                     1, 2, 8, 1, *([0] * 4), 180, 1000000, 3, 10, 100, 200, 0, 0)
    for i, core in enumerate((5, 2)):
        struct.pack_into("<4Q8I8Q", raw, 128 + i * 128, 110, 120, 170, 3,
                         core, 0, i, 9, 1, 0, 0, 0, 115, 180, 3, *([0] * 5))
    struct.pack_into("<8Q", raw, 384, 105, 115, 116, 175, 180, 3, 0, 0)
    deps = {"runtime": "host_build_graph", "tasks": [
        {"task_id": "0", "scope": "auto", "early_dispatch": True,
         "kernel_ids": [9, -1, -1], "block_num": 2, "args": []}],
        "edges": [], "tensors": []}
    return raw, deps, {"callable_id_to_name": {"9": "add"}}


def test_native_export_keeps_actual_physical_lanes_and_clock_qualification(tmp_path):
    raw, deps, names = native_capture()
    records = export_chip_swimlane(bytes(raw), deps, names, tmp_path)
    assert {row[0] for row in records["aicore_tasks"]} == {2, 5}
    assert records["metadata"]["max_clock_refresh_gap_us"] == 10
    assert records["metadata"]["timestamp_kind"] == "sampled_core_boundaries"
    assert all(row[-1] == 3 for row in records["aicore_tasks"])
    assert all(row[5] == 10 for row in records["aicore_tasks"])
    assert {p.name for p in tmp_path.iterdir()} == {
        "chip_swimlane_records.json", "deps.json", "name_map.json"}


def test_zero_duration_sample_is_preserved():
    raw, deps, names = native_capture()
    struct.pack_into("<Q", raw, 128 + 16, 120)
    records = decode_chip_swimlane(bytes(raw), deps, names)
    assert records["metadata"]["zero_duration_samples"] == 1
    assert records["aicore_tasks"][-1][3:5] == [120, 120]


@pytest.mark.parametrize("offset,value,fmt", [
    (0, 0, "<Q"), (8, 129, "<Q"), (24, 0, "<I"), (72, 0, "<Q"),
    (104, 0, "<Q"), (128 + 24, 2, "<Q"), (128 + 32, 8, "<I"),
    (128 + 40, 1, "<I"), (128 + 44, 8, "<I"),
    (128 + 64 + 16, 2, "<Q"), (384 + 40, 2, "<Q"),
])
def test_rejects_invalid_incomplete_stale_or_inconsistent_data(offset, value, fmt):
    raw, deps, names = native_capture()
    struct.pack_into(fmt, raw, offset, value)
    with pytest.raises(ValueError):
        decode_chip_swimlane(bytes(raw), deps, names)


def test_rejects_missing_names_and_duplicate_logical_blocks():
    raw, deps, names = native_capture()
    missing = copy.deepcopy(names)
    missing["callable_id_to_name"].clear()
    with pytest.raises(ValueError, match="linked function"):
        decode_chip_swimlane(bytes(raw), deps, missing)
    struct.pack_into("<I", raw, 256 + 40, 0)
    with pytest.raises(ValueError, match="dependency"):
        decode_chip_swimlane(bytes(raw), deps, names)

def test_native_converter_accepts_exact_schema_and_dependency_identity(tmp_path):
    from simpler_setup.tools.swimlane_converter import (
        generate_chrome_trace_json, load_deps_block_map, load_deps_kernel_map,
        load_deps_json, read_perf_data,
    )

    raw, deps, names = native_capture()
    export_chip_swimlane(bytes(raw), deps, names, tmp_path)
    data = read_perf_data(tmp_path / "chip_swimlane_records.json")
    assert len(data["tasks"]) == 2
    assert {task["core_id"] for task in data["tasks"]} == {2, 5}
    assert {task["task_id"] for task in data["tasks"]} == {0}
    generate_chrome_trace_json(
        data["tasks"], tmp_path / "merged_swimlane.json",
        func_id_to_name=names["callable_id_to_name"],
        scheduler_phases=data.get("scheduler_records"),
        scheduler_streams=data.get("scheduler_streams"),
        core_to_thread=data["core_to_thread"], runtime_name=data["runtime"],
        deps_edges=load_deps_json(tmp_path / "deps.json"),
        deps_kernel_map=load_deps_kernel_map(tmp_path / "deps.json"),
        deps_block_map=load_deps_block_map(tmp_path / "deps.json"),
    )
    import json
    trace = json.loads((tmp_path / "merged_swimlane.json").read_bytes())
    assert any("add" in row.get("name", "") for row in trace["traceEvents"])


def version2_capture():
    raw, deps, names = native_capture()
    raw.extend(bytes(64 * 2))
    struct.pack_into("<Q", raw, 8, len(raw))
    struct.pack_into("<I", raw, 28, 2)
    struct.pack_into("<Q", raw, 112, 2 | (2 << 32))
    struct.pack_into("<QQ", raw, 384 + 48, 106, 150)
    struct.pack_into("<3Q4I3Q", raw, 448, 110, 115, 3, 1, 0, 2, 0xFFFFFFFF, 0, 0, 0)
    struct.pack_into("<3Q4I3Q", raw, 512, 107, 109, 3, 5, 0, 1, 0, 0, 0, 0)
    return raw, deps, names


def test_v2_exports_measured_scheduler_and_orchestration_intervals():
    raw, deps, names = version2_capture()
    records = decode_chip_swimlane(bytes(raw), deps, names)
    assert records["metadata"]["wire_version"] == 2
    assert records["metadata"]["scheduler_phase_kind"] == "measured_work_bearing_intervals"
    phases = records["scheduler_records"]["streams"][0]["records"]
    assert [(p["kind"], p["start_cycles"], p["end_cycles"]) for p in phases] == [
        ("fanin", 107, 109), ("dispatch", 110, 115)]
    assert phases[0]["task_id"] == 0 and phases[1]["task_id"] is None
    assert records["aicpu_orchestrator_phases"] == [[{
        "submit_idx": 0, "task_id": 0, "start_cycles": 106, "end_cycles": 150, "run_epoch": 3}]]
    assert records["aicore_tasks"] == decode_chip_swimlane(bytes(native_capture()[0]), deps, names)["aicore_tasks"]


@pytest.mark.parametrize("offset,value,fmt", [
    (112, 1 | (2 << 32), "<Q"), (120, 1, "<Q"),
    (448 + 16, 2, "<Q"), (448 + 24, 9, "<I"),
    (448 + 32, 0, "<I"), (384 + 56, 201, "<Q"),
])
def test_v2_rejects_dropped_stale_invalid_or_out_of_bounds_phases(offset, value, fmt):
    raw, deps, names = version2_capture()
    struct.pack_into(fmt, raw, offset, value)
    with pytest.raises(ValueError):
        decode_chip_swimlane(bytes(raw), deps, names)



@pytest.mark.parametrize("origin", [(1 << 32) - 128, (1 << 53) - 128, 1 << 63, (1 << 64) - 256])
def test_full_width_clock_boundaries_preserve_every_record(tmp_path, origin):
    raw, deps, names = version2_capture()
    # Header clock, run boundaries, worker/scheduler boundaries and node phases.
    offsets = [64, 96, 104]
    offsets += [128 + part * 128 + field for part in range(2) for field in (0, 8, 16, 64, 72)]
    offsets += [384 + field for field in (0, 8, 16, 24, 32, 48, 56)]
    offsets += [448 + phase * 64 + field for phase in range(2) for field in (0, 8)]
    for offset in offsets:
        value, = struct.unpack_from("<Q", raw, offset)
        struct.pack_into("<Q", raw, offset, origin + value)
    records = export_chip_swimlane(bytes(raw), deps, names, tmp_path)
    assert len(records["aicore_tasks"]) == 2
    assert {row[0] for row in records["aicore_tasks"]} == {2, 5}
    assert all(row[3:5] == [origin + 120, origin + 170] for row in records["aicore_tasks"])
    phases = records["scheduler_records"]["streams"][0]["records"]
    assert len(phases) == 2
    assert [(phase["start_cycles"], phase["end_cycles"]) for phase in phases] == [
        (origin + 107, origin + 109), (origin + 110, origin + 115)]
    assert records["metadata"]["capture"] == {"committed": 2, "dropped": 0, "truncated": False}


def test_zero_duration_and_large_timestamp_remain_in_native_json(tmp_path):
    import json

    raw, deps, names = native_capture()
    origin = 1 << 63
    for offset in [64, 96, 104, 128, 136, 144, 192, 200, 256, 264, 272, 320, 328,
                   384, 392, 400, 408, 416]:
        value, = struct.unpack_from("<Q", raw, offset)
        struct.pack_into("<Q", raw, offset, origin + value)
    struct.pack_into("<Q", raw, 144, origin + 120)
    export_chip_swimlane(bytes(raw), deps, names, tmp_path)
    saved = json.loads((tmp_path / "chip_swimlane_records.json").read_text())
    assert len(saved["aicore_tasks"]) == 2
    assert saved["metadata"]["zero_duration_samples"] == 1
    assert saved["aicore_tasks"][-1][3:5] == [origin + 120, origin + 120]

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
