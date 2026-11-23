/*
 * Copyright (c) PyPTO Contributors.
 * SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
 */
#pragma once

#include <cstdint>
#include <type_traits>

namespace simpler::a1 {

struct alignas(128) ProgramCoreState {
    volatile uint32_t arrived;
    volatile uint32_t error;
    volatile uint32_t released;
    volatile uint32_t completed;
    uint32_t padding[28];
};
static_assert(sizeof(ProgramCoreState) == 128);
static_assert(std::is_standard_layout_v<ProgramCoreState> && std::is_trivially_copyable_v<ProgramCoreState>);

struct alignas(64) ProgramCommand {
    uint64_t arguments;
    uint32_t function;
    uint32_t cores;
    uint32_t reserved[12];
};
static_assert(sizeof(ProgramCommand) == 64);
static_assert(std::is_standard_layout_v<ProgramCommand> && std::is_trivially_copyable_v<ProgramCommand>);

__aicore__ inline void ProgramRefresh(__gm__ ProgramCoreState *state) {
    dcci(state, 0);
    asm volatile("" ::: "memory");
}

__aicore__ inline void ProgramPublish(__gm__ ProgramCoreState *state) {
    asm volatile("" ::: "memory");
    dcci(state, 0);
    asm volatile("" ::: "memory");
}

__aicore__ inline bool ProgramBarrier(
    __gm__ ProgramCoreState *states, uint32_t core, uint32_t cores,
    uint32_t sense, uint32_t completed, uint32_t poll_limit
) {
    pipe_barrier(PIPE_ALL);
    auto *local = states + core;
    local->completed = completed;
    local->arrived = sense;
    ProgramPublish(local);
    if (core == 0) {
        for (uint32_t poll = 0; poll < poll_limit; ++poll) {
            bool all_ready = true;
            for (uint32_t peer = 1; peer < cores; ++peer) {
                auto *remote = states + peer;
                ProgramRefresh(remote);
                if (remote->error) {
                    local->error = remote->error;
                    ProgramPublish(local);
                    return false;
                }
                all_ready = all_ready && remote->arrived == sense;
            }
            if (all_ready) {
                local->released = sense;
                ProgramPublish(local);
                return true;
            }
        }
    } else {
        for (uint32_t poll = 0; poll < poll_limit; ++poll) {
            ProgramRefresh(states);
            if (states->error) {
                local->error = states->error;
                ProgramPublish(local);
                return false;
            }
            if (states->released == sense) return true;
        }
    }
    local->error = completed ? completed : 1;
    ProgramPublish(local);
    return false;
}

}  // namespace simpler::a1
