/* Copyright (c) PyPTO Contributors.
 * SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
 */
#pragma once

#include <type_traits>

#include "core_task_wire.h"

namespace gm_probe {
namespace pc = simpler::a1::per_core;
inline constexpr uint32_t kElements = 512;
inline constexpr uint32_t kTasks = 20;

struct alignas(64) Params {
    uint64_t input = 0;
    uint64_t a = 0;
    uint64_t b = 0;
    uint64_t output = 0;
    uint32_t elements = kElements;
    uint32_t padding[7]{};
};

struct alignas(128) Release {
    volatile uint64_t epoch = 0;
    uint64_t padding[15]{};
};

struct alignas(128) Trace {
    volatile uint64_t epoch = 0;
    uint32_t physical = 0;
    uint32_t logical = 0;
    uint32_t count = 0;
    uint32_t function = 0;
    uint32_t kind = 0;
    uint32_t sequence = 0;
    volatile uint32_t phase = 0;
    uint32_t reserved = 0;
    uint64_t padding[11]{};
};

// AICPU exclusively owns this persistent object, including initialization.
// Host reserves storage; it does not serialize a live C++ scheduler object.
struct alignas(128) MasterState {
    pc::CoreTaskSlots slots{};
    uint8_t padding[128 - sizeof(pc::CoreTaskSlots) % 128]{};
};
static_assert(std::is_trivially_copyable_v<MasterState>);
static_assert(std::is_standard_layout_v<MasterState> && sizeof(MasterState) % 128 == 0);

struct alignas(128) Report {
    volatile uint64_t epoch = 0;
    volatile uint32_t status = 0;
    uint32_t failure_line = 0;
    uint32_t hello_mask = 0;
    uint32_t pending_mask = 0;
    uint32_t coalesced_ack_mask = 0;
    uint32_t coalesced_fin_mask = 0;
    uint32_t issued_mask = 0;
    uint32_t completed_mask = 0;
    uint32_t node_completed[3]{};
    uint32_t reserved = 0;
    uint64_t padding[9]{};
};

struct alignas(128) Configuration {
    uint32_t abort_after_hello = 0;
    uint32_t padding[31]{};
};

struct alignas(128) Wire {
    pc::GmControl control{};
    pc::GmCommand commands[8]{};
    pc::GmReply replies[8]{};
    pc::NodeDescriptor nodes[3]{};
    pc::LogicalTaskDescriptor tasks[kTasks]{};
    Params params[3]{};
    Release after_pending[8]{};
    Release after_ack[8]{};
    Trace trace[kTasks]{};
    MasterState master{};
    Report report{};
    Configuration configuration{};
};

static_assert(sizeof(Params) == 64 && sizeof(Release) == 128);
static_assert(sizeof(Trace) == 128 && sizeof(Report) == 128);
static_assert(sizeof(Configuration) == 128 && sizeof(Wire) % 128 == 0);
}  // namespace gm_probe
