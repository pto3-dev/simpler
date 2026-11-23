/* Copyright (c) PyPTO Contributors.
 * SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
 */
#pragma once

#include <array>

#include "dependency_mailbox.h"

namespace simpler::a1 {

// IO supplies cache-line acquire/release operations and a bounded polling clock.
// One owner schedules a coupled-core gang; every function uses the same grid.
template <typename IO>
DependencyMailboxStatus DispatchDependencyMailbox(DependencyMailboxHeader *header, IO &io) {
    const auto finish = [&](DependencyMailboxStatus result) {
        header->status = static_cast<uint32_t>(result);
        if (result == DependencyMailboxStatus::Complete) header->done_epoch = header->epoch;
        else header->abort_epoch = header->epoch;
        io.Publish(header);
        return result;
    };
    if (header->epoch == UINT64_MAX) return finish(DependencyMailboxStatus::InvalidPlan);
    const uint64_t epoch = header->epoch + 1;
    header->epoch = epoch;
    header->status = static_cast<uint32_t>(DependencyMailboxStatus::Running);
    header->completed_tasks = header->early_staged_tasks = 0;
    header->abort_epoch = 0;
    io.Publish(header);
    const uint32_t count = header->task_count;
    const uint32_t cores = header->core_count;
    const DependencyMailboxLayout layout(count, header->edge_count, cores);
    if (header->version != kDependencyMailboxVersion || !count || count > kDependencyMailboxMaxTasks ||
        !cores || cores > 8 || !header->function_count || !header->poll_limit ||
        !header->timeout_us || header->timeout_us > 1000000 || header->capacity_bytes < layout.bytes)
        return finish(DependencyMailboxStatus::InvalidPlan);
    auto *base = reinterpret_cast<uint8_t *>(header);
    auto *tasks = reinterpret_cast<DependencyTask *>(base + layout.tasks);
    auto *edges = reinterpret_cast<uint32_t *>(base + layout.edges);
    auto *invocations = reinterpret_cast<DependencyInvocation *>(base + layout.invocations);
    auto *states = reinterpret_cast<DependencyState *>(base + layout.states);
    auto *ready = reinterpret_cast<uint32_t *>(base + layout.ready);
    auto *early = reinterpret_cast<uint32_t *>(base + layout.early);
    auto *pending = reinterpret_cast<uint32_t *>(base + layout.pending);
    auto *published = reinterpret_cast<uint64_t *>(base + layout.published);
    auto *commands = reinterpret_cast<DependencyMailboxCommand *>(base + layout.commands);
    auto *workers = reinterpret_cast<DependencyMailboxCore *>(base + layout.cores);
    auto *gates = reinterpret_cast<DependencyMailboxGate *>(base + layout.gates);
    for (uint32_t id = 0; id < count; ++id) {
        if (tasks[id].block_count != cores || tasks[id].predicated || invocations[id].reserved ||
            invocations[id].function >= header->function_count || !invocations[id].arguments ||
            invocations[id].arguments % alignof(uint64_t))
            return finish(DependencyMailboxStatus::InvalidPlan);
        published[id] = 0;
    }
    DependencyScheduler scheduler(tasks, count, edges, header->edge_count, states, ready, early);
    if (!scheduler.Reset()) return finish(DependencyMailboxStatus::InvalidPlan);
    for (;;) {
        bool all_started = true;
        io.Refresh(workers, cores);
        for (uint32_t core = 0; core < cores; ++core) {
            if (workers[core].epoch != epoch) { all_started = false; continue; }
            if (workers[core].error) return finish(DependencyMailboxStatus::WorkerError);
        }
        if (all_started) break;
        if (!io.Poll()) return finish(DependencyMailboxStatus::Timeout);
    }
    uint64_t submitted = 0, retired = 0;
    uint32_t pending_read = 0, pending_write = 0;
    while (retired < count) {
        uint64_t completed = submitted;
        io.Refresh(workers, cores);
        for (uint32_t core = 0; core < cores; ++core) {
            if (workers[core].epoch != epoch || workers[core].error)
                return finish(DependencyMailboxStatus::WorkerError);
            const uint64_t observed = workers[core].completed_sequence;
            if (observed > submitted) return finish(DependencyMailboxStatus::WorkerError);
            if (observed < completed) completed = observed;
        }
        while (retired < completed) {
            const uint32_t id = commands[retired % kDependencyMailboxSlots].task;
            if (id >= count || !scheduler.ObserveCompleted(id))
                return finish(DependencyMailboxStatus::WorkerError);
            ++retired;
            header->completed_tasks = static_cast<uint32_t>(retired);
        }
        // Opening existing gates cannot wait for a free ring slot. A full ring
        // can contain the newly ready consumer whose gate must be released.
        for (uint32_t id = scheduler.PopReady(); id != kNoReadyTask; id = scheduler.PopReady()) {
            if (published[id]) {
                gates[id].epoch = epoch;
                io.PublishDeferred(gates + id);
            } else pending[pending_write++] = id;
        }
        while (submitted - retired < kDependencyMailboxSlots && submitted < count) {
            std::array<uint32_t, kDependencyMailboxSlots> prepared{};
            uint32_t prepared_count = 0;
            while (submitted - retired < kDependencyMailboxSlots && submitted < count) {
                const uint32_t id = pending_read < pending_write ? pending[pending_read++] : scheduler.PopEarly();
                if (id == kNoReadyTask) break;
                if (published[id]) continue;
                auto &command = commands[submitted % kDependencyMailboxSlots];
                command.arguments = invocations[id].arguments;
                command.function = invocations[id].function;
                command.task = id;
                command.sequence = ++submitted;
                command.epoch = epoch;
                io.PublishDeferred(&command);
                published[id] = submitted;
                prepared[prepared_count++] = id;
            }
            if (!prepared_count) break;
            // Payloads must be physically published before early resolution can
            // propagate their block visibility. This fence also releases any
            // already-ready gate prepared above, amortizing both publications.
            io.FlushPublications();
            for (uint32_t index = 0; index < prepared_count; ++index) {
                const uint32_t id = prepared[index];
                if (!scheduler.ObservePublished(id, cores))
                    return finish(DependencyMailboxStatus::InvalidPlan);
                if (scheduler.CanExecute(id)) {
                    gates[id].epoch = epoch;
                    io.PublishDeferred(gates + id);
                } else ++header->early_staged_tasks;
            }
        }
        // No staged gate may cross a worker observation, timeout check or
        // completion return. Error returns use finish()'s immediate publish.
        io.FlushPublications();
        if (retired < count && !io.Poll()) return finish(DependencyMailboxStatus::Timeout);
    }
    return finish(DependencyMailboxStatus::Complete);
}

}  // namespace simpler::a1
