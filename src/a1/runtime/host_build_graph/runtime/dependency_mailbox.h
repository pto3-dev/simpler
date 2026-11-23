/* Copyright (c) PyPTO Contributors.
 * SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "dependency_scheduler.h"

namespace simpler::a1 {

constexpr uint32_t kDependencyMailboxVersion = 1;
constexpr uint32_t kDependencyMailboxSlots = 2;
constexpr uint32_t kDependencyMailboxMaxTasks = 65536;

enum class DependencyMailboxStatus : uint32_t {
    Idle = 0, Running = 1, Complete = 2, InvalidPlan = 3, Timeout = 4, WorkerError = 5,
};

// Only AICPU writes this line during execution. Host initializes configuration.
struct alignas(128) DependencyMailboxHeader {
    uint32_t version;
    uint32_t task_count;
    uint32_t edge_count;
    uint32_t core_count;
    uint32_t function_count;
    uint32_t poll_limit;
    uint64_t capacity_bytes;
    uint64_t timeout_us;
    volatile uint64_t epoch;
    volatile uint64_t done_epoch;
    volatile uint64_t abort_epoch;
    volatile uint32_t status;
    volatile uint32_t completed_tasks;
    volatile uint32_t early_staged_tasks;
    uint32_t reserved;
    uint64_t padding[5];
};

struct DependencyInvocation {
    uint64_t arguments;
    uint32_t function;
    uint32_t reserved;
};

// Each command and each gate has a single AICPU writer and AICore readers.
struct alignas(128) DependencyMailboxCommand {
    volatile uint64_t epoch;
    volatile uint64_t sequence;
    uint64_t arguments;
    uint32_t function;
    uint32_t task;
    uint64_t padding[12];
};

struct alignas(128) DependencyMailboxGate {
    volatile uint64_t epoch;
    uint64_t padding[15];
};

// A physical core exclusively writes its own cache line.
struct alignas(128) DependencyMailboxCore {
    volatile uint64_t epoch;
    volatile uint64_t received_sequence;
    volatile uint64_t completed_sequence;
    volatile uint32_t error;
    uint32_t reserved;
    uint64_t padding[12];
};

#if defined(__CCE_AICORE__)
#define A1_MAILBOX_DEVICE __aicore__
#else
#define A1_MAILBOX_DEVICE
#endif

// Padding isolates writers, but carries no protocol data. Cover every field
// before it, including header progress counters on the second cache line.
template <typename T>
A1_MAILBOX_DEVICE constexpr uint64_t DependencyPayloadBytes() {
    static_assert(std::is_standard_layout_v<T>);
    return offsetof(T, padding);
}

A1_MAILBOX_DEVICE constexpr uint64_t DependencyAlign(uint64_t n) { return (n + 127) & ~uint64_t(127); }

struct DependencyMailboxLayout {
    uint64_t tasks, edges, invocations, states, ready, early, pending, published;
    uint64_t commands, cores, gates, bytes;

    A1_MAILBOX_DEVICE constexpr DependencyMailboxLayout(uint32_t count, uint32_t edges_count, uint32_t cores_count)
        : tasks(sizeof(DependencyMailboxHeader)),
          edges(DependencyAlign(tasks + uint64_t(count) * sizeof(DependencyTask))),
          invocations(DependencyAlign(edges + uint64_t(edges_count) * sizeof(uint32_t))),
          states(DependencyAlign(invocations + uint64_t(count) * sizeof(DependencyInvocation))),
          ready(DependencyAlign(states + uint64_t(count) * sizeof(DependencyState))),
          early(DependencyAlign(ready + uint64_t(count) * sizeof(uint32_t))),
          pending(DependencyAlign(early + uint64_t(count) * sizeof(uint32_t))),
          published(DependencyAlign(pending + uint64_t(count) * sizeof(uint32_t))),
          commands(DependencyAlign(published + uint64_t(count) * sizeof(uint64_t))),
          cores(commands + kDependencyMailboxSlots * sizeof(DependencyMailboxCommand)),
          gates(cores + uint64_t(cores_count) * sizeof(DependencyMailboxCore)),
          bytes(gates + uint64_t(count) * sizeof(DependencyMailboxGate)) {}
};

#undef A1_MAILBOX_DEVICE

static_assert(sizeof(DependencyMailboxHeader) == 128);
static_assert(sizeof(DependencyMailboxCommand) == 128);
static_assert(sizeof(DependencyMailboxCore) == 128);
static_assert(sizeof(DependencyMailboxGate) == 128);
static_assert(sizeof(DependencyInvocation) == 16);
static_assert(std::is_trivially_copyable_v<DependencyMailboxHeader> &&
              std::is_standard_layout_v<DependencyMailboxHeader>);
static_assert(std::is_trivially_copyable_v<DependencyMailboxCommand> &&
              std::is_standard_layout_v<DependencyMailboxCommand>);
static_assert(std::is_trivially_copyable_v<DependencyMailboxCore> &&
              std::is_standard_layout_v<DependencyMailboxCore>);
static_assert(std::is_trivially_copyable_v<DependencyMailboxGate> &&
              std::is_standard_layout_v<DependencyMailboxGate>);
static_assert(std::is_trivially_copyable_v<DependencyInvocation> &&
              std::is_standard_layout_v<DependencyInvocation>);

}  // namespace simpler::a1
