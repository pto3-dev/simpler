/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * Copyright (c) PyPTO Contributors.
 * SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
 * This program is licensed under CANN Open Software License Agreement Version 2.0.
 * See LICENSE in the source repository for full terms.
 * Provided on an "AS IS" basis, without warranties of any kind.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>

#include "core_task_slots.h"

#if defined(__CCE_AICORE__)
#define A1_PER_CORE_DEVICE __aicore__
#else
#define A1_PER_CORE_DEVICE
#endif

namespace simpler::a1::per_core {

inline constexpr uint64_t kGmTaskMagic = 0x4131504552434F52ULL;
inline constexpr uint32_t kGmTaskVersion = 1;
inline constexpr uint32_t kGmLeasedVersion = 2;
inline constexpr uint64_t kGmFinBit = uint64_t{1} << 31;
inline constexpr uint64_t kGmLogicalTaskLimit = uint64_t{1} << 31;

enum class GmError : uint32_t { None = 0, Aborted = 2, Timeout = 3, Invalid = 4 };

// Host initializes configuration; AICPU alone writes epoch/abort/stop in flight.
struct alignas(128) GmControl {
    uint64_t magic = kGmTaskMagic;
    volatile uint64_t epoch = 0;
    volatile uint64_t abort_epoch = 0;
    volatile uint64_t stop_epoch = 0;
    uint64_t nodes_address = 0;
    uint64_t tasks_address = 0;
    uint32_t version = kGmTaskVersion;
    uint32_t core_count = 0;
    uint32_t node_count = 0;
    uint32_t task_count = 0;
    uint32_t function_count = 0;
    uint32_t poll_limit = 0;
    uint64_t padding[7]{};
};

// Only AICPU writes this line. Seeds are immutable for the entire invocation.
struct alignas(128) GmCommand {
    volatile uint64_t word = 0;
    uint64_t seed_epoch = 0;
    uint32_t seed_sequence = 0;
    uint32_t reserved = 0;
    // Version 2: distinct, sequence-indexed leases. The producer cannot reuse
    // either word until its FIN (or a later sequential FIN) is observed.
    volatile uint64_t leased_words[2]{};
    uint64_t padding[11]{};
};

// Only the corresponding physical worker writes this line after initialization.
struct alignas(128) GmReply {
    volatile uint64_t word = 0;
    volatile uint64_t epoch = 0;
    volatile uint64_t done_epoch = 0;
    volatile uint32_t error = 0;
    uint32_t reserved = 0;
    uint64_t padding[12]{};
};

struct alignas(32) NodeDescriptor {
    uint64_t arguments = 0;
    uint32_t function = 0;
    uint32_t logical_count = 0;
    TaskKind kind = TaskKind::Aic;
    uint8_t padding[15]{};
};

struct alignas(8) LogicalTaskDescriptor {
    uint32_t node_id = 0;
    uint32_t logical_index = 0;
};

struct GmConfiguration {
    uint64_t magic;
    uint64_t nodes_address;
    uint64_t tasks_address;
    uint32_t version;
    uint32_t core_count;
    uint32_t node_count;
    uint32_t task_count;
    uint32_t function_count;
    uint32_t poll_limit;
};

struct TaskWord {
    uint32_t sequence;
    uint32_t logical_task_id;
    bool fin;
};

// Local scalar values only; no pointer into a mutable command survives ACK.
struct GmInvocation {
    uint64_t arguments = 0;
    uint32_t function = 0;
    uint32_t node_id = 0;
    uint32_t logical_index = 0;
    uint32_t logical_count = 0;
    TaskKind kind = TaskKind::Aic;
    uint32_t logical_task_id = 0;
    uint32_t sequence = 0;
};

static_assert(sizeof(GmControl) == 128 && alignof(GmControl) == 128);
static_assert(sizeof(GmCommand) == 128 && alignof(GmCommand) == 128);
static_assert(sizeof(GmReply) == 128 && alignof(GmReply) == 128);
static_assert(offsetof(GmCommand, word) == 0 && offsetof(GmReply, word) == 0);
static_assert(offsetof(GmCommand, leased_words) == 24 && offsetof(GmCommand, seed_epoch) == 8);
static_assert(sizeof(NodeDescriptor) == 32 && sizeof(LogicalTaskDescriptor) == 8);

A1_PER_CORE_DEVICE inline constexpr uint64_t EncodeTaskWord(
    uint32_t sequence, uint32_t task_id, bool fin = false) {
    return sequence == 0 || uint64_t{task_id} >= kGmLogicalTaskLimit ? 0 :
        (uint64_t{sequence} << 32) | (fin ? kGmFinBit : 0) | task_id;
}

A1_PER_CORE_DEVICE inline constexpr TaskWord DecodeTaskWord(uint64_t word) {
    return {static_cast<uint32_t>(word >> 32),
            static_cast<uint32_t>(word & (kGmLogicalTaskLimit - 1)),
            (word & kGmFinBit) != 0};
}

// Pointer template also accepts a CANN __gm__ pointer without dropping its space.
template <typename Pointer>
A1_PER_CORE_DEVICE inline GmConfiguration ReadGmConfiguration(Pointer control) {
    return {control->magic, control->nodes_address, control->tasks_address,
            control->version, control->core_count, control->node_count,
            control->task_count, control->function_count, control->poll_limit};
}

A1_PER_CORE_DEVICE inline bool ValidGmConfiguration(const GmConfiguration &config) {
    const uint64_t max = std::numeric_limits<uint64_t>::max();
    return config.magic == kGmTaskMagic && (config.version == kGmTaskVersion || config.version == kGmLeasedVersion) &&
        config.core_count > 0 && config.core_count <= kCoreTaskSlotCount &&
        config.node_count > 0 && config.task_count > 0 &&
        uint64_t{config.task_count} <= kGmLogicalTaskLimit &&
        config.function_count > 0 && config.poll_limit > 0 &&
        config.nodes_address != 0 && config.nodes_address % alignof(NodeDescriptor) == 0 &&
        config.tasks_address != 0 && config.tasks_address % alignof(LogicalTaskDescriptor) == 0 &&
        config.nodes_address <= max - uint64_t{config.node_count} * sizeof(NodeDescriptor) &&
        config.tasks_address <= max - uint64_t{config.task_count} * sizeof(LogicalTaskDescriptor);
}

A1_PER_CORE_DEVICE inline bool ValidNode(const NodeDescriptor &node, uint32_t functions) {
    return node.arguments != 0 && node.arguments % alignof(uint64_t) == 0 &&
        node.function < functions && node.logical_count > 0 &&
        node.logical_count <= kCoreTaskSlotCount &&
        (node.kind == TaskKind::Aic || node.kind == TaskKind::Aiv);
}

}  // namespace simpler::a1::per_core

#undef A1_PER_CORE_DEVICE
