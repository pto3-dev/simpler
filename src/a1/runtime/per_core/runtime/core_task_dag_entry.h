/* Copyright (c) PyPTO Contributors.
 * SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
 */
#pragma once

#include "core_task_entry.h"
#include "core_task_dag_wire.h"
#include "chip_swimlane_aicore.h"

namespace simpler::a1::per_core {

struct GmDagWorkerSession {
    GmWorkerSession worker{};
    GmDagLayout layout{0, 0, 0, 0};
    uint32_t node_count = 0;
    uint32_t current_node = kNoReadyTask;
    __gm__ SwimlaneHeader *swimlane = nullptr;
    __gm__ SwimlanePart *record = nullptr;
};

// Same hardware reset sequence as the compiler-owned logical entry. This is
// runtime invocation hygiene, never a leaf completion/certificate permission.
__aicore__ inline void GmDagCoreResetTask() {
#if !defined(__CPU_SIM) && !defined(__COSTMODEL)
    set_atomic_none();
#endif
#if defined(__DAV_CUBE__) && !defined(__CPU_SIM) && !defined(__COSTMODEL)
    set_ctrl(sbitset0(get_ctrl(), pto::MAD_MODE_BIT));
#endif
}

__aicore__ inline GmCoreStatus GmDagCoreBegin(__gm__ GmDagHeader *header,
    uint32_t physical_core, uint32_t physical_count, GmDagWorkerSession &session,
    uint32_t expected_version = kGmDagVersion) {
    GmCoreDrain();  // Root must also flush before unpacking its Tensor ABI frame.
    session = {};
    if (!header || reinterpret_cast<uint64_t>(header) % 128 != 0) return GmCoreStatus::Invalid;
    GmCoreAcquire(header);
    if (!ValidGmDagHeader(header) || header->version != expected_version || physical_count != header->core_count ||
        physical_core >= physical_count) return GmCoreStatus::Invalid;
    session.layout = GmDagLayout(header->node_count, header->edge_count,
        header->part_count, header->core_count);
    if (header->capacity_bytes < session.layout.bytes ||
        reinterpret_cast<uint64_t>(header) > UINT64_MAX - session.layout.bytes)
        return GmCoreStatus::Invalid;
    auto *base = reinterpret_cast<__gm__ uint8_t *>(header);
    auto *control = reinterpret_cast<__gm__ GmControl *>(base + session.layout.control);
    auto *commands = reinterpret_cast<__gm__ GmCommand *>(base + session.layout.commands);
    auto *replies = reinterpret_cast<__gm__ GmReply *>(base + session.layout.replies);
    GmCoreAcquire(control);
    const auto config = ReadGmConfiguration(control);
    if (config.version != expected_version || config.nodes_address != reinterpret_cast<uint64_t>(base + session.layout.nodes) ||
        config.tasks_address != reinterpret_cast<uint64_t>(base + session.layout.parts) ||
        config.node_count != header->node_count || config.task_count != header->part_count ||
        config.core_count != physical_count || config.function_count != header->function_count ||
        config.poll_limit != header->poll_limit) return GmCoreStatus::Invalid;
    session.node_count = header->node_count;
    if (header->chip_swimlane) {
        session.swimlane = reinterpret_cast<__gm__ SwimlaneHeader *>(header->chip_swimlane);
        dcci(session.swimlane, 0);
        if (session.swimlane->magic != kSwimlaneMagic ||
            session.swimlane->nodes != header->node_count ||
            session.swimlane->parts != header->part_count ||
            session.swimlane->cores != physical_count ||
            session.swimlane->capacity != SwimlaneBytes(header->node_count, header->part_count))
            return GmCoreStatus::Invalid;
    }
    return GmCoreBegin(control, commands, replies, physical_core, session.worker);
}

template <bool DeferControlToGate = false>
__aicore__ inline GmCoreStatus GmDagCoreReceive(__gm__ GmDagHeader *header,
    GmDagWorkerSession &session, GmInvocation &invocation) {
    invocation = {};
    session.current_node = kNoReadyTask;
    if (!session.worker.active) return GmCoreStatus::Invalid;
    auto *base = reinterpret_cast<__gm__ uint8_t *>(header);
    auto *control = reinterpret_cast<__gm__ GmControl *>(base + session.layout.control);
    auto *commands = reinterpret_cast<__gm__ GmCommand *>(base + session.layout.commands);
    auto *replies = reinterpret_cast<__gm__ GmReply *>(base + session.layout.replies);
    auto *reply = replies + session.worker.core;
    if (session.worker.busy) return GmCoreExit(reply, session.worker, GmCoreStatus::Invalid);
    session.worker.captured_word = 0;
    GmInvocation next;
    GmCoreStatus status;
    if constexpr (DeferControlToGate)
        status = GmCoreReceiveForGate(control, commands, replies, session.worker, next);
    else
        status = GmCoreReceive(control, commands, replies, session.worker, next);
    if (status != GmCoreStatus::Ready) return status;
    const uint64_t received = session.swimlane ? SwimlaneCoreClock(session.swimlane) : 0;
    if (next.node_id >= session.node_count)
        return GmCoreExit(reply, session.worker, GmCoreStatus::Invalid);
    auto *gate = reinterpret_cast<__gm__ GmDagGate *>(base + session.layout.gates) + next.node_id;
    for (uint32_t poll = 0; poll < session.worker.config.poll_limit; ++poll) {
        GmCoreAcquire(control);
        // The deferred path replaces the post-descriptor epoch/stop/abort check.
        // Stop retains precedence over abort at that boundary, without V2 ACK.
        if (control->epoch != session.worker.epoch ||
            (DeferControlToGate && control->stop_epoch == session.worker.epoch))
            return GmCoreExit(reply, session.worker, GmCoreStatus::Invalid);
        if (control->abort_epoch == session.worker.epoch)
            return GmCoreExit(reply, session.worker, GmCoreStatus::Aborted);
        GmCoreAcquire(gate);
        const uint64_t observed = gate->epoch;
        if (observed > session.worker.epoch)
            return GmCoreExit(reply, session.worker, GmCoreStatus::Invalid);
        if (observed != session.worker.epoch) continue;
        GmDagCoreResetTask();
        invocation = next;
        session.current_node = next.node_id;
        if (session.swimlane) {
            session.record = SwimlaneCorePart(session.swimlane, next.logical_task_id);
            SwimlaneCoreBegin(session.swimlane, session.record, received, session.worker.epoch,
                session.worker.core, next.node_id, next.logical_index, next.function, next.sequence);
        }
        return GmCoreStatus::Ready;
    }
    return GmCoreExit(reply, session.worker, GmCoreStatus::Timeout);
}

__aicore__ inline GmCoreStatus GmDagCoreComplete(__gm__ GmDagHeader *header,
    GmDagWorkerSession &session) {
    if (!session.worker.active) return GmCoreStatus::Invalid;
    auto *base = reinterpret_cast<__gm__ uint8_t *>(header);
    auto *replies = reinterpret_cast<__gm__ GmReply *>(base + session.layout.replies);
    if (session.current_node >= session.node_count)
        return GmCoreExit(replies + session.worker.core, session.worker, GmCoreStatus::Invalid);
    if (session.swimlane) {
        GmCoreDrain();
        SwimlaneCoreEnd(session.swimlane, session.record);
    }
    const auto status = GmCoreComplete(replies, session.worker);
    session.current_node = kNoReadyTask;
    return status;
}

}  // namespace simpler::a1::per_core
