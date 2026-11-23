/* Copyright (c) PyPTO Contributors.
 * SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
 */
#pragma once

#include "dependency_mailbox.h"

namespace simpler::a1 {

template <typename T>
__aicore__ inline void MailboxCoreAcquire(__gm__ T *line) {
    for (uint64_t offset = 0; offset < DependencyPayloadBytes<T>(); offset += 64)
        dcci(reinterpret_cast<__gm__ uint8_t *>(line) + offset, 0);
    asm volatile("" ::: "memory");
}

__aicore__ inline void MailboxCoreAcquireControl(__gm__ DependencyMailboxHeader *header) {
    // Worker polling consumes configuration, epoch and abort only. Progress
    // counters belong to the AICPU/host and remain on the second cache line.
    static_assert(offsetof(DependencyMailboxHeader, abort_epoch) + sizeof(uint64_t) <= 64);
    dcci(header, 0);
    asm volatile("" ::: "memory");
}

__aicore__ inline void MailboxCorePublish(__gm__ DependencyMailboxCore *state) {
    asm volatile("" ::: "memory");
    dcci(state, 0);
    asm volatile("" ::: "memory");
}

__aicore__ inline bool MailboxCoreFail(__gm__ DependencyMailboxCore *state, uint32_t error) {
    state->error = error;
    MailboxCorePublish(state);
    return false;
}

__aicore__ inline bool MailboxCoreBegin(__gm__ DependencyMailboxHeader *header,
                                      __gm__ DependencyMailboxCore *state, uint64_t epoch) {
    state->received_sequence = 0;
    state->completed_sequence = 0;
    state->error = 0;
    state->epoch = epoch;
    MailboxCorePublish(state);
    for (uint32_t poll = 0; poll < header->poll_limit; ++poll) {
        MailboxCoreAcquireControl(header);
        if (header->abort_epoch == epoch) return MailboxCoreFail(state, 1);
        if (header->epoch == epoch) return true;
    }
    return MailboxCoreFail(state, 2);
}

__aicore__ inline bool MailboxCoreReceive(__gm__ DependencyMailboxHeader *header,
                                        __gm__ DependencyMailboxCore *state,
                                        __gm__ DependencyMailboxCommand *command,
                                        uint64_t epoch, uint64_t sequence) {
    for (uint32_t poll = 0; poll < header->poll_limit; ++poll) {
        MailboxCoreAcquireControl(header);
        if (header->abort_epoch == epoch) return MailboxCoreFail(state, 1);
        MailboxCoreAcquire(command);
        if (command->epoch == epoch && command->sequence == sequence) {
            state->received_sequence = sequence;
            MailboxCorePublish(state);
            return true;
        }
    }
    return MailboxCoreFail(state, 3);
}

__aicore__ inline bool MailboxCoreGate(__gm__ DependencyMailboxHeader *header,
                                     __gm__ DependencyMailboxCore *state,
                                     __gm__ DependencyMailboxGate *gate, uint64_t epoch) {
    for (uint32_t poll = 0; poll < header->poll_limit; ++poll) {
        MailboxCoreAcquireControl(header);
        if (header->abort_epoch == epoch) return MailboxCoreFail(state, 1);
        MailboxCoreAcquire(gate);
        if (gate->epoch == epoch) return true;
    }
    return MailboxCoreFail(state, 4);
}

template <bool VerifiedLeafFullCacheReturn = false>
__aicore__ inline void MailboxCoreComplete(__gm__ DependencyMailboxCore *state, uint64_t sequence) {
    pipe_barrier(PIPE_ALL);
    if constexpr (!VerifiedLeafFullCacheReturn)
        dcci(static_cast<__gm__ uint64_t *>(nullptr), cache_line_t::ENTIRE_DATA_CACHE);
    state->completed_sequence = sequence;
    MailboxCorePublish(state);
}

}  // namespace simpler::a1
