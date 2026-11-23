// Copyright (c) PyPTO Contributors.
// SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
#pragma once
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace simpler::a1::per_core {
inline constexpr uint64_t kSwimlaneMagic = 0x41315357494D3031ULL;
struct alignas(128) SwimlaneHeader {
    uint64_t magic = kSwimlaneMagic;
    uint64_t capacity = 0;
    uint32_t nodes = 0;
    uint32_t parts = 0;
    uint32_t cores = 0;
    uint32_t version = 2;
    uint64_t reserved[4]{};
    volatile uint64_t ticks = 0;
    uint64_t frequency = 0;
    uint64_t epoch = 0;
    uint64_t max_clock_gap = 0;
    uint64_t start = 0;
    uint64_t end = 0;
    uint32_t phase_capacity = 0;
    uint32_t phase_count = 0;
    uint64_t phase_dropped = 0;
};
struct alignas(128) SwimlanePart {
    uint64_t receive = 0;
    uint64_t start = 0;
    uint64_t end = 0;
    uint64_t epoch = 0;
    uint32_t core = 0;
    uint32_t node = 0;
    uint32_t logical = 0;
    uint32_t function = 0;
    uint32_t sequence = 0;
    uint32_t reserved[3]{};
    uint64_t dispatch = 0;
    uint64_t finish = 0;
    uint64_t scheduler_epoch = 0;
    uint64_t padding[5]{};
};
struct alignas(64) SwimlaneNode {
    uint64_t ready = 0;
    uint64_t first_publish = 0;
    uint64_t last_publish = 0;
    uint64_t first_finish = 0;
    uint64_t all_finish = 0;
    uint64_t epoch = 0;
    uint64_t orch_start = 0;
    uint64_t orch_end = 0;
};
enum class SwimlanePhaseKind : uint32_t { Complete, Dispatch, Resolve, Bootstrap, GraphPrepare, Fanin };
struct alignas(64) SwimlanePhase {
    uint64_t start = 0, end = 0, epoch = 0;
    uint32_t kind = 0, iteration = 0, processed = 0, task = UINT32_MAX;
    uint64_t reserved[3]{};
};
#if defined(__CCE_AICORE__)
__aicore__
#endif
constexpr uint32_t SwimlanePhaseCapacity(uint32_t nodes, uint32_t parts) {
    return parts * 2 + nodes * 2 + 8;
}
#if defined(__CCE_AICORE__)
__aicore__
#endif
constexpr uint64_t SwimlaneBytes(uint32_t nodes, uint32_t parts) {
    return sizeof(SwimlaneHeader) + uint64_t{parts} * sizeof(SwimlanePart) +
        uint64_t{nodes} * sizeof(SwimlaneNode) +
        uint64_t{SwimlanePhaseCapacity(nodes, parts)} * sizeof(SwimlanePhase);
}
static_assert(sizeof(SwimlaneHeader) == 128 && offsetof(SwimlaneHeader, ticks) == 64);
static_assert(sizeof(SwimlanePart) == 128 && offsetof(SwimlanePart, dispatch) == 64);
static_assert(sizeof(SwimlaneNode) == 64);
static_assert(std::is_trivially_copyable_v<SwimlaneHeader> && std::is_standard_layout_v<SwimlaneHeader>);
static_assert(std::is_trivially_copyable_v<SwimlanePart> && std::is_standard_layout_v<SwimlanePart>);
static_assert(std::is_trivially_copyable_v<SwimlaneNode> && std::is_standard_layout_v<SwimlaneNode>);
}  // namespace simpler::a1::per_core

static_assert(sizeof(simpler::a1::per_core::SwimlanePhase) == 64);
