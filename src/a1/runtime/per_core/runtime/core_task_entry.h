/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * Copyright (c) PyPTO Contributors.
 * SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
 * This program is licensed under CANN Open Software License Agreement Version 2.0.
 * See LICENSE in the source repository for full terms.
 * Provided on an "AS IS" basis, without warranties of any kind.
 */
#pragma once

#include <pto/pto-inst.hpp>

#include "core_task_wire.h"

namespace simpler::a1::per_core {

enum class GmCoreStatus : uint32_t { Ready = 0, Stopped = 1, Aborted = 2, Timeout = 3, Invalid = 4 };

struct GmWorkerSession {
    GmConfiguration config{};
    uint64_t epoch = 0;
    uint64_t captured_word = 0;
    uint32_t core = 0;
    uint32_t last_sequence = 0;
    bool active = false;
    bool busy = false;
};

template <typename T>
__aicore__ inline void GmCoreAcquire(__gm__ T *line) {
    static_assert(offsetof(T, padding) <= 128);
    for (uint64_t offset = 0; offset < offsetof(T, padding); offset += 64)
        dcci(reinterpret_cast<__gm__ uint8_t *>(line) + offset, 0);
    asm volatile("" ::: "memory");
}

__aicore__ inline void GmCorePublish(__gm__ GmReply *reply) {
    asm volatile("" ::: "memory");
    dcci(reply, 0);
    asm volatile("" ::: "memory");
}

__aicore__ inline void GmCoreDrain() {
    pipe_barrier(PIPE_ALL);
    dcci(static_cast<__gm__ uint64_t *>(nullptr), cache_line_t::ENTIRE_DATA_CACHE);
    asm volatile("" ::: "memory");
}

__aicore__ inline uint64_t CaptureRaw64(__gm__ GmCommand *command, const GmWorkerSession &session) {
    GmCoreAcquire(command);
    const uint64_t raw = session.config.version == kGmLeasedVersion ?
        command->leased_words[(uint64_t{session.last_sequence} + 1) % 2] : command->word;  // The only command-word load in this capture.
    asm volatile("" ::: "memory");
    return raw;
}

__aicore__ inline GmCoreStatus GmCoreExit(__gm__ GmReply *reply,
                                         GmWorkerSession &session, GmCoreStatus status) {
    GmCoreDrain();
    reply->error = status == GmCoreStatus::Stopped ? 0 : static_cast<uint32_t>(status);
    reply->done_epoch = session.epoch;
    reply->epoch = session.epoch;
    GmCorePublish(reply);
    session.active = false;
    session.busy = false;
    return status;
}

// Runtime-owned entry, called before any descriptor/argument loads. The prior
// worker's published epoch supplies replay freshness; no hidden argument names.
__aicore__ inline GmCoreStatus GmCoreBegin(
    __gm__ GmControl *control, __gm__ GmCommand *commands, __gm__ GmReply *replies,
    uint32_t physical_core, GmWorkerSession &session) {
    GmCoreDrain();
    session = {};
    if (!control || !commands || !replies ||
        reinterpret_cast<uint64_t>(control) % 128 != 0 ||
        reinterpret_cast<uint64_t>(commands) % 128 != 0 ||
        reinterpret_cast<uint64_t>(replies) % 128 != 0)
        return GmCoreStatus::Invalid;
    GmCoreAcquire(control);
    session.config = ReadGmConfiguration(control);
    if (!ValidGmConfiguration(session.config) || physical_core >= session.config.core_count)
        return GmCoreStatus::Invalid;
    session.core = physical_core;
    auto *reply = replies + physical_core;
    auto *command = commands + physical_core;
    GmCoreAcquire(reply);
    const uint64_t previous_epoch = reply->epoch;
    session.epoch = previous_epoch;
    if (reply->done_epoch != previous_epoch || reply->error != 0)
        return GmCoreStatus::Invalid;
    for (uint32_t poll = 0; poll < session.config.poll_limit; ++poll) {
        GmCoreAcquire(control);
        const uint64_t epoch = control->epoch;
        if (epoch <= previous_epoch) continue;
        session.epoch = epoch;
        if (control->abort_epoch == epoch)
            return GmCoreExit(reply, session, GmCoreStatus::Aborted);
        if (control->stop_epoch == epoch)
            return GmCoreExit(reply, session, GmCoreStatus::Stopped);
        GmCoreAcquire(command);
        if (command->seed_epoch != epoch)
            return GmCoreExit(reply, session, GmCoreStatus::Invalid);
        session.last_sequence = command->seed_sequence;
        session.active = true;
        reply->done_epoch = 0;
        reply->error = 0;
        reply->word = 0;  // HELLO: seed acquired before the master may dispatch.
        reply->epoch = epoch;
        GmCorePublish(reply);
        return GmCoreStatus::Ready;
    }
    return GmCoreExit(reply, session, GmCoreStatus::Timeout);
}

__aicore__ inline bool GmCoreInvocation(const GmConfiguration &config, uint32_t task_id,
                                       GmInvocation &invocation) {
    if (task_id >= config.task_count) return false;
    auto *tasks = reinterpret_cast<__gm__ LogicalTaskDescriptor *>(config.tasks_address);
    const uint32_t node_id = tasks[task_id].node_id;
    const uint32_t index = tasks[task_id].logical_index;
    if (node_id >= config.node_count) return false;
    auto *nodes = reinterpret_cast<__gm__ NodeDescriptor *>(config.nodes_address);
    NodeDescriptor node;
    node.arguments = nodes[node_id].arguments;
    node.function = nodes[node_id].function;
    node.logical_count = nodes[node_id].logical_count;
    node.kind = nodes[node_id].kind;
    if (!ValidNode(node, config.function_count) || index >= node.logical_count) return false;
    invocation = {node.arguments, node.function, node_id, index, node.logical_count,
                  node.kind, task_id, 0};
    return true;
}

// Receive validates into local scalars before ACK. The master may overwrite the
// command immediately after ACK; neither metadata nor FIN rereads that word.
namespace detail {

template <bool DeferControlToGate>
__aicore__ inline GmCoreStatus ReceiveCoreCommand(
    __gm__ GmControl *control, __gm__ GmCommand *commands, __gm__ GmReply *replies,
    GmWorkerSession &session, GmInvocation &invocation) {
    if (!session.active) return GmCoreStatus::Invalid;
    auto *reply = replies + session.core;
    if (session.busy) return GmCoreExit(reply, session, GmCoreStatus::Invalid);
    if constexpr (DeferControlToGate) {
        if (session.config.version != kGmLeasedVersion)
            return GmCoreExit(reply, session, GmCoreStatus::Invalid);
    }
    for (uint32_t poll = 0; poll < session.config.poll_limit; ++poll) {
        GmCoreAcquire(control);
        if (control->epoch != session.epoch)
            return GmCoreExit(reply, session, GmCoreStatus::Invalid);
        if (control->abort_epoch == session.epoch)
            return GmCoreExit(reply, session, GmCoreStatus::Aborted);
        if (control->stop_epoch == session.epoch)
            return GmCoreExit(reply, session, GmCoreStatus::Stopped);
        const uint64_t raw = CaptureRaw64(commands + session.core, session);
        if (raw == 0) continue;
        const auto decoded = DecodeTaskWord(raw);
        if (decoded.fin || decoded.sequence == 0)
            return GmCoreExit(reply, session, GmCoreStatus::Invalid);
        if (decoded.sequence <= session.last_sequence) continue;
        if (session.last_sequence == std::numeric_limits<uint32_t>::max() ||
            decoded.sequence != session.last_sequence + 1 ||
            !GmCoreInvocation(session.config, decoded.logical_task_id, invocation))
            return GmCoreExit(reply, session, GmCoreStatus::Invalid);
        if constexpr (!DeferControlToGate) {
            GmCoreAcquire(control);
            if (control->epoch != session.epoch || control->stop_epoch == session.epoch)
                return GmCoreExit(reply, session, GmCoreStatus::Invalid);
            if (control->abort_epoch == session.epoch)
                return GmCoreExit(reply, session, GmCoreStatus::Aborted);
        }
        session.captured_word = raw;
        session.last_sequence = decoded.sequence;
        session.busy = true;
        invocation.sequence = decoded.sequence;
        // V2 has a distinct immutable lease for pending work. FIN, never ACK,
        // releases that lease; execution still waits on the unchanged DAG gate.
        if (session.config.version == kGmTaskVersion) {
            reply->word = raw;
            GmCorePublish(reply);
        }
        return GmCoreStatus::Ready;
    }
    return GmCoreExit(reply, session, GmCoreStatus::Timeout);
}

}  // namespace detail

// Direct receive preserves immediate validation, including the V1 ACK boundary.
__aicore__ inline GmCoreStatus GmCoreReceive(
    __gm__ GmControl *control, __gm__ GmCommand *commands, __gm__ GmReply *replies,
    GmWorkerSession &session, GmInvocation &invocation) {
    return detail::ReceiveCoreCommand<false>(control, commands, replies, session, invocation);
}

// V2-only private entry: its caller must validate control at the dependency gate
// before exposing or executing this invocation. No ACK is published in between.
__aicore__ inline GmCoreStatus GmCoreReceiveForGate(
    __gm__ GmControl *control, __gm__ GmCommand *commands, __gm__ GmReply *replies,
    GmWorkerSession &session, GmInvocation &invocation) {
    return detail::ReceiveCoreCommand<true>(control, commands, replies, session, invocation);
}

// Caller has returned from the typed private task entry. This is unconditional
// full completion: no certificate, role allowlist or model-authored elision flag.
__aicore__ inline GmCoreStatus GmCoreComplete(__gm__ GmReply *replies,
                                            GmWorkerSession &session) {
    if (!session.active) return GmCoreStatus::Invalid;
    auto *reply = replies + session.core;
    const auto decoded = DecodeTaskWord(session.captured_word);
    if (!session.busy || decoded.fin || decoded.sequence == 0 ||
        decoded.sequence != session.last_sequence)
        return GmCoreExit(reply, session, GmCoreStatus::Invalid);
    GmCoreDrain();
    reply->word = session.captured_word | kGmFinBit;
    GmCorePublish(reply);
    session.busy = false;
    return GmCoreStatus::Ready;
}

}  // namespace simpler::a1::per_core
