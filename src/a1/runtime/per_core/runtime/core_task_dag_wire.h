/* Copyright (c) PyPTO Contributors.
 * SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
 */
#pragma once

#include <type_traits>

#include "core_task_wire.h"
#include "dependency_scheduler.h"

#if defined(__CCE_AICORE__)
#define A1_DAG_DEVICE __aicore__
#else
#define A1_DAG_DEVICE
#include <cstring>
#include <new>
#endif

namespace simpler::a1::per_core {

inline constexpr uint64_t kGmDagMagic = 0x41314441474D504DULL;
inline constexpr uint32_t kGmDagVersion = 1;
inline constexpr uint32_t kGmDagMaxNodes = 65536;
enum class GmDagStatus : uint32_t { Idle, Running, Complete, InvalidPlan, Timeout, WorkerError };

struct alignas(128) GmDagHeader {
    uint64_t magic = kGmDagMagic;
    uint64_t capacity_bytes = 0;
    uint64_t timeout_us = 0;
    uint32_t version = kGmDagVersion;
    uint32_t node_count = 0;
    uint32_t edge_count = 0;
    uint32_t part_count = 0;
    uint32_t core_count = 0;
    uint32_t function_count = 0;
    uint32_t poll_limit = 0;
    uint32_t reserved = 0;
    volatile uint64_t done_epoch = 0;
    volatile uint32_t status = 0;
    volatile uint32_t completed_nodes = 0;
    volatile uint32_t completed_parts = 0;
    volatile uint32_t early_parts = 0;
    uint64_t padding[5]{};
    uint64_t chip_swimlane = 0;
};

struct alignas(128) GmDagGate {
    volatile uint64_t epoch = 0;
    uint64_t padding[15]{};
};

// The AICPU owner constructs this object at epoch0 and retains it in GM across
// serialized root invocations. No worker reads it; no host repatches it.
template <typename Slots>
struct alignas(128) GmDagPersistentStorage {
    Slots slots{};
    uint8_t padding[128 - sizeof(Slots) % 128]{};
};
using GmDagPersistent = GmDagPersistentStorage<CoreTaskSlots>;
using GmDagLeasedPersistent = GmDagPersistentStorage<CoreTaskLeases>;
static_assert(sizeof(GmDagPersistent) == sizeof(GmDagLeasedPersistent));
static_assert(std::is_trivially_copyable_v<GmDagPersistent>);
static_assert(std::is_trivially_copyable_v<GmDagLeasedPersistent>);
static_assert(std::is_standard_layout_v<GmDagPersistent>);

struct GmDagProgress {
    uint32_t first_part = 0;
    uint32_t issued = 0;
    uint32_t completed_mask = 0;
    uint32_t reserved = 0;
};

static_assert(sizeof(GmDagHeader) == 128 && sizeof(GmDagGate) == 128);
static_assert(sizeof(GmDagPersistent) % 128 == 0);

A1_DAG_DEVICE inline constexpr uint64_t GmDagAlign(uint64_t bytes) {
    return (bytes + 127) & ~uint64_t{127};
}

// All factors originate in uint32_t; even invalid counts cannot overflow these
// uint64_t products/sums. Validate counts and capacity before accessing a region.
struct GmDagLayout {
    uint64_t control, persistent, commands, replies, dependencies, edges, nodes;
    uint64_t parts, states, progress, ready, early, work_ready, gates, bytes;
    A1_DAG_DEVICE constexpr GmDagLayout(uint32_t n, uint32_t e, uint32_t p, uint32_t c)
        : control(sizeof(GmDagHeader)), persistent(control + sizeof(GmControl)),
          commands(GmDagAlign(persistent + sizeof(GmDagPersistent))),
          replies(commands + uint64_t{c} * sizeof(GmCommand)),
          dependencies(GmDagAlign(replies + uint64_t{c} * sizeof(GmReply))),
          edges(GmDagAlign(dependencies + uint64_t{n} * sizeof(DependencyTask))),
          nodes(GmDagAlign(edges + uint64_t{e} * sizeof(uint32_t))),
          parts(GmDagAlign(nodes + uint64_t{n} * sizeof(NodeDescriptor))),
          states(GmDagAlign(parts + uint64_t{p} * sizeof(LogicalTaskDescriptor))),
          progress(GmDagAlign(states + uint64_t{n} * sizeof(DependencyState))),
          ready(GmDagAlign(progress + uint64_t{n} * sizeof(GmDagProgress))),
          early(GmDagAlign(ready + uint64_t{n} * sizeof(uint32_t))),
          work_ready(GmDagAlign(early + uint64_t{n} * sizeof(uint32_t))),
          gates(GmDagAlign(work_ready + uint64_t{n} * sizeof(uint32_t))),
          bytes(gates + uint64_t{n} * sizeof(GmDagGate)) {}
};

template <typename Pointer>
A1_DAG_DEVICE inline bool ValidGmDagHeader(Pointer header) {
    return header->magic == kGmDagMagic && (header->version == kGmDagVersion || header->version == kGmLeasedVersion) &&
        header->reserved == 0 && header->node_count > 0 && header->node_count <= kGmDagMaxNodes &&
        header->core_count > 0 && header->core_count <= kCoreTaskSlotCount &&
        header->part_count >= header->node_count &&
        uint64_t{header->part_count} <= uint64_t{header->node_count} * kCoreTaskSlotCount &&
        header->function_count > 0 && header->poll_limit > 0 &&
        header->timeout_us > 0 && header->timeout_us <= 1000000;
}

#if !defined(__CCE_AICORE__)
template <typename Slots>
struct GmDagTypedView {
    GmDagHeader *header;
    GmControl *control;
    GmDagPersistentStorage<Slots> *persistent;
    GmCommand *commands;
    GmReply *replies;
    DependencyTask *dependencies;
    uint32_t *edges;
    NodeDescriptor *nodes;
    LogicalTaskDescriptor *parts;
    DependencyState *states;
    GmDagProgress *progress;
    uint32_t *ready;
    uint32_t *early;
    uint32_t *work_ready;
    GmDagGate *gates;
};

using GmDagView = GmDagTypedView<CoreTaskSlots>;

template <typename Slots = CoreTaskSlots>
inline GmDagTypedView<Slots> BindGmDag(GmDagHeader *header, const GmDagLayout &layout) {
    auto *base = reinterpret_cast<uint8_t *>(header);
    return {header, reinterpret_cast<GmControl *>(base + layout.control),
        reinterpret_cast<GmDagPersistentStorage<Slots> *>(base + layout.persistent),
        reinterpret_cast<GmCommand *>(base + layout.commands),
        reinterpret_cast<GmReply *>(base + layout.replies),
        reinterpret_cast<DependencyTask *>(base + layout.dependencies),
        reinterpret_cast<uint32_t *>(base + layout.edges),
        reinterpret_cast<NodeDescriptor *>(base + layout.nodes),
        reinterpret_cast<LogicalTaskDescriptor *>(base + layout.parts),
        reinterpret_cast<DependencyState *>(base + layout.states),
        reinterpret_cast<GmDagProgress *>(base + layout.progress),
        reinterpret_cast<uint32_t *>(base + layout.ready),
        reinterpret_cast<uint32_t *>(base + layout.early),
        reinterpret_cast<uint32_t *>(base + layout.work_ready),
        reinterpret_cast<GmDagGate *>(base + layout.gates)};
}

// Preparation only: CPU input spans must not alias buffer. All arguments point
// to existing typed device frames owned until AICPU + whole root completion.
inline bool PrepareGmDag(void *buffer, uint64_t capacity, uint64_t device_base,
    const DependencyTask *dependencies, const NodeDescriptor *nodes, uint32_t count,
    const uint32_t *edges, uint32_t edge_count, uint32_t parts, uint32_t cores,
    uint32_t functions, uint32_t poll_limit, uint64_t timeout_us,
    uint32_t version = kGmDagVersion) {
    if (!buffer || reinterpret_cast<uint64_t>(buffer) % 128 || !device_base || device_base % 128 ||
        !dependencies || !nodes || (edge_count && !edges)) return false;
    GmDagHeader config;
    config.version = version;
    config.node_count = count; config.edge_count = edge_count; config.part_count = parts;
    config.core_count = cores; config.function_count = functions;
    config.poll_limit = poll_limit; config.timeout_us = timeout_us;
    if (!ValidGmDagHeader(&config)) return false;
    const GmDagLayout layout(count, edge_count, parts, cores);
    if (capacity < layout.bytes || device_base > UINT64_MAX - layout.bytes) return false;
    std::memset(buffer, 0, layout.bytes);
    auto *header = new (buffer) GmDagHeader{};
    header->version = version;
    header->capacity_bytes = capacity;
    header->node_count = count; header->edge_count = edge_count; header->part_count = parts;
    header->core_count = cores; header->function_count = functions;
    header->poll_limit = poll_limit; header->timeout_us = timeout_us;
    auto view = BindGmDag(header, layout);
    new (view.control) GmControl{};
    view.control->version = version;
    view.control->nodes_address = device_base + layout.nodes;
    view.control->tasks_address = device_base + layout.parts;
    view.control->node_count = count; view.control->task_count = parts;
    view.control->core_count = cores; view.control->function_count = functions;
    view.control->poll_limit = poll_limit;
    std::memcpy(view.dependencies, dependencies, uint64_t{count} * sizeof(DependencyTask));
    std::memcpy(view.nodes, nodes, uint64_t{count} * sizeof(NodeDescriptor));
    if (edge_count) std::memcpy(view.edges, edges, uint64_t{edge_count} * sizeof(uint32_t));
    uint32_t part = 0;
    for (uint32_t node = 0; node < count; ++node) {
        if (!ValidNode(nodes[node], functions) || dependencies[node].block_count != nodes[node].logical_count ||
            dependencies[node].predicated || nodes[node].logical_count > parts - part)
            return false;
        for (uint32_t index = 0; index < nodes[node].logical_count; ++index)
            view.parts[part++] = {node, index};
    }
    if (part != parts) return false;
    DependencyScheduler scheduler(view.dependencies, count, view.edges, edge_count,
        view.states, view.ready, view.early);
    return scheduler.Reset();
}
#endif
}  // namespace simpler::a1::per_core
#undef A1_DAG_DEVICE
