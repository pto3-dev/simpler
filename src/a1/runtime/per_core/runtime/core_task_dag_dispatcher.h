/* Copyright (c) PyPTO Contributors.
 * SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
 */
#pragma once

#include "core_task_dag_wire.h"
#include "core_task_master.h"
#include "chip_swimlane_aicpu.h"

namespace simpler::a1::per_core {

// One acquisition/deadline snapshot for at most eight replies. The scope ends
// before dependency publication or issue, including every early return.
template <typename IO>
class GmDagPollBatch {
public:
    GmDagPollBatch(IO &io, GmReply *replies, uint32_t cores) : io_(io) {
        io_.BeginPollBatch(replies, cores);
    }
    ~GmDagPollBatch() { io_.EndPollBatch(); }
    GmDagPollBatch(const GmDagPollBatch &) = delete;
    GmDagPollBatch &operator=(const GmDagPollBatch &) = delete;
private:
    IO &io_;
};

// Existing callers admit the complete, validated graph at initialization.
struct CompleteGmDagSubmission {
    static constexpr bool kIncremental = false;
    template <typename Admit>
    bool Submit(GmDagHeader *, Admit &&) { return true; }
};

// IO extends the existing GM master surface with RefreshRange/PublishRange for
// owned contiguous allocations, plus bounded reply/issue batching. Poll is bounded. The caller owns the wire,
// immutable descriptors and all typed frames until BOTH whole kernels exit.
// Device use additionally REQUIRES a receive wrapper that waits on node gates
// after ACK and before entering a typed logical task. The old receive alone is
// insufficient for early work. This header does not select or change any path.
template <typename Slots, typename IO, typename Submission>
GmDagStatus DispatchGmDagOwned(GmDagHeader *header, IO &io, Submission &submission) {
    if (!header || reinterpret_cast<uint64_t>(header) % 128 != 0)
        return GmDagStatus::InvalidPlan;
    io.Refresh(header);
    const auto reject_header = [&]() {
        header->status = static_cast<uint32_t>(GmDagStatus::InvalidPlan);
        io.Publish(header);
        return GmDagStatus::InvalidPlan;
    };
    if (!ValidGmDagHeader(header)) return reject_header();
    const uint32_t count = header->node_count, cores = header->core_count;
    const GmDagLayout layout(count, header->edge_count, header->part_count, cores);
    if (header->capacity_bytes < layout.bytes ||
        reinterpret_cast<uint64_t>(header) > UINT64_MAX - layout.bytes)
        return reject_header();
    io.RefreshRange(header, layout.bytes);
    auto view = BindGmDag<Slots>(header, layout);
    if (view.control->version != header->version || header->version != Slots::kWireVersion ||
        view.control->nodes_address != reinterpret_cast<uint64_t>(view.nodes) ||
        view.control->tasks_address != reinterpret_cast<uint64_t>(view.parts) ||
        view.control->node_count != count || view.control->core_count != cores ||
        view.control->task_count != header->part_count ||
        view.control->function_count != header->function_count ||
        view.control->poll_limit != header->poll_limit)
        return reject_header();
    // Native AICPU initializes the persistent C++ object, not a host serializer.
    if (view.control->epoch == 0) new (view.persistent) GmDagPersistentStorage<Slots>{};
    auto &slots = view.persistent->slots;
    const GmMasterView master{view.control, view.commands, view.replies};
    const GmMasterPlan owned_plan(master);
    if (!owned_plan.Valid()) return reject_header();
    bool quiescent = view.control->epoch == slots.Epoch();
    for (uint32_t core = 0; core < kCoreTaskSlotCount; ++core)
        quiescent = quiescent && slots.State(core)->running.sequence == 0 &&
            slots.State(core)->pending.sequence == 0;
    for (uint32_t core = 0; core < cores; ++core)
        quiescent = quiescent && view.replies[core].epoch == slots.Epoch() &&
            view.replies[core].done_epoch == slots.Epoch() && view.replies[core].error == 0;
    if (!quiescent) {
        // Do not reset DAG arrays, advance epoch, or abort a prior invocation.
        header->status = static_cast<uint32_t>(GmDagStatus::WorkerError);
        io.Publish(header);
        return GmDagStatus::WorkerError;
    }
    SwimlaneScheduler<IO> swimlane(header->chip_swimlane, io);
    bool launched = false;
    const auto finish = [&](GmDagStatus status) {
        if (launched && status != GmDagStatus::Complete) {
            GmMasterAbort(master, slots, io);
            // Commit the cold failure latch even if owner-epoch validation failed.
            // Flush only the control tail; do not republish mutable epoch fields.
            io.PublishRange(reinterpret_cast<uint8_t *>(view.control) + 64, 64);
        }
        // CPU-owned mutable arrays may be acquired by another AICPU on replay.
        io.PublishRange(view.states, layout.bytes - layout.states);
        io.Publish(view.persistent);
        swimlane.End();
        header->status = static_cast<uint32_t>(status);
        if (status == GmDagStatus::Complete) header->done_epoch = slots.Epoch();
        io.Publish(header);
        return status;
    };
    if (slots.Epoch() == UINT64_MAX) return finish(GmDagStatus::InvalidPlan);
    if (!swimlane.Begin(count, header->part_count, cores, slots.Epoch() + 1))
        return finish(GmDagStatus::InvalidPlan);
    const uint64_t graph_prepare_start = swimlane.Stamp();
    uint32_t first = 0;
    for (uint32_t node = 0; node < count; ++node) {
        const auto &descriptor = view.nodes[node];
        const auto &dependency = view.dependencies[node];
        if (!ValidNode(descriptor, header->function_count) || dependency.predicated ||
            dependency.block_count != descriptor.logical_count ||
            descriptor.logical_count > header->part_count - first)
            return finish(GmDagStatus::InvalidPlan);
        view.progress[node] = {first, 0, 0, 0};
        for (uint32_t logical = 0; logical < descriptor.logical_count; ++logical) {
            const auto &part = view.parts[first + logical];
            if (part.node_id != node || part.logical_index != logical)
                return finish(GmDagStatus::InvalidPlan);
        }
        first += descriptor.logical_count;
    }
    if (first != header->part_count) return finish(GmDagStatus::InvalidPlan);
    DependencyScheduler scheduler(view.dependencies, count, view.edges, header->edge_count,
        view.states, view.ready, view.early);
    if (!scheduler.Reset(Submission::kIncremental ? 0 : count))
        return finish(GmDagStatus::InvalidPlan);
    swimlane.Phase(SwimlanePhaseKind::GraphPrepare, graph_prepare_start, count);
    // Begin refuses non-exited workers/outstanding tickets and preserves seeds.
    if (GmMasterBegin(master, slots, slots.Epoch() + 1, io) != SlotStatus::Applied)
        return finish(GmDagStatus::WorkerError);
    launched = true;
    header->status = static_cast<uint32_t>(GmDagStatus::Running);
    header->completed_nodes = header->completed_parts = header->early_parts = 0;
    io.Publish(header);
    const uint64_t bootstrap_start = swimlane.Stamp();
    for (;;) {
        bool ready = true;
        {
            const GmDagPollBatch<IO> batch(io, view.replies, cores);
            for (uint32_t core = 0; core < cores; ++core) {
                const auto response = owned_plan.PollHello(slots, core, io);
                if (response.error != 0 || response.transition.status == SlotStatus::Invalid ||
                    response.transition.completed_count != 0)
                    return finish(response.error == static_cast<uint32_t>(GmError::Timeout) ?
                        GmDagStatus::Timeout : GmDagStatus::WorkerError);
                ready = ready && slots.State(core)->ready;
            }
        }
        swimlane.Clock();
        if (ready) break;
        if (!io.Poll()) return finish(GmDagStatus::Timeout);
    }

    swimlane.Phase(SwimlanePhaseKind::Bootstrap, bootstrap_start, cores);
    uint32_t phase_iteration = 0;
    uint32_t poll_cursor = 0;
    uint32_t work_read = 0, work_write = 0, early_node = kNoReadyTask, core_cursor = 0;
    const auto observe = [&](const GmMasterReply &response) {
        if (response.error != 0 || response.transition.status == SlotStatus::Invalid) return false;
        for (uint32_t i = 0; i < response.transition.completed_count; ++i) {
            const auto &ticket = response.transition.completed[i];
            if (ticket.node_id >= count) return false;
            const auto &node = view.nodes[ticket.node_id];
            auto &progress = view.progress[ticket.node_id];
            if (ticket.kind != node.kind || ticket.logical_count != node.logical_count ||
                ticket.logical_index >= node.logical_count || ticket.logical_index >= progress.issued)
                return false;
            const uint32_t bit = uint32_t{1} << ticket.logical_index;
            if (progress.completed_mask & bit) return false;
            const bool first = progress.completed_mask == 0;
            progress.completed_mask |= bit;
            swimlane.Complete(progress.first_part + ticket.logical_index, ticket.node_id,
                first, progress.completed_mask == (uint32_t{1} << node.logical_count) - 1);
            ++header->completed_parts;
            if (progress.completed_mask == (uint32_t{1} << node.logical_count) - 1) {
                if (!scheduler.ObserveCompleted(ticket.node_id)) return false;
                ++header->completed_nodes;
            }
        }
        return true;
    };
    const auto advance = [&]() {
        const uint32_t iteration = phase_iteration++;
        const uint32_t poll_begin = poll_cursor;
        const uint64_t complete_start = swimlane.Stamp();
        const uint32_t completed_before = header->completed_parts;
        swimlane.Clock();
        {
            const GmDagPollBatch<IO> batch(io, view.replies, cores);
            for (uint32_t offset = 0; offset < cores; ++offset) {
                const uint32_t core = (poll_begin + offset) % cores;
                const uint32_t completed_nodes = header->completed_nodes;
                const auto response = owned_plan.Poll(slots, core, io);
                if (!observe(response)) return finish(response.error == static_cast<uint32_t>(GmError::Timeout) ?
                    GmDagStatus::Timeout : GmDagStatus::WorkerError);
                // Useful progress: close this reply batch before publishing
                // ready gates. Resume at the first unread core next time;
                // every core remains covered by the cyclic bounded scan.
                poll_cursor = (core + 1) % cores;
                if (header->completed_nodes != completed_nodes && header->completed_nodes < count) break;
            }
        }
        swimlane.Phase(SwimlanePhaseKind::Complete, complete_start,
            header->completed_parts - completed_before, iteration);
        const uint64_t resolve_start = swimlane.Stamp();
        uint32_t resolved = 0;
        // Always open ready gates, even when all physical slots are occupied.
        // Ready events occur once per node; no full-function/per-node rescans.
        for (uint32_t node = scheduler.PopReady(); node != kNoReadyTask; node = scheduler.PopReady()) {
            ++resolved;
            swimlane.Ready(node);
            view.gates[node].epoch = slots.Epoch();
            io.Publish(view.gates + node);
            if (view.progress[node].issued < view.nodes[node].logical_count) {
                if (work_write >= count) return finish(GmDagStatus::InvalidPlan);
                view.work_ready[work_write++] = node;
            }
        }
        swimlane.Phase(SwimlanePhaseKind::Resolve, resolve_start, resolved, iteration);
        // A published parent can expose early work on spare core credits.
        // The second bounded wave precedes the next feedback acquisition.
        for (uint32_t wave = 0; wave < 2; ++wave) {
            const uint64_t dispatch_start = swimlane.Stamp();
            // Publish at most two credits per physical core, with one release
            // barrier. Do not expose any new dependency publication until it ends.
            struct Publication { uint32_t node; uint32_t issued; };
            Publication publications[2 * kCoreTaskSlotCount];
            uint32_t publication_count = 0;
            bool issue_failed = false;
            io.BeginIssueBatch(view.commands, cores);
            for (uint32_t budget = 0; budget < 2 * cores; ++budget) {
                uint32_t core = kNoReadyTask;
                for (uint32_t phase = 0; phase < 2 && core == kNoReadyTask; ++phase) {
                    for (uint32_t offset = 0; offset < cores; ++offset) {
                        const uint32_t candidate = (core_cursor + offset) % cores;
                        const auto *state = slots.State(candidate);
                        if (state->ready && state->pending.sequence == 0 &&
                            (phase == 0 ? state->running.sequence == 0 :
                             state->running.sequence != 0 && (!Slots::kPendingNeedsAck || state->running_consumed))) {
                            core = candidate;
                            break;
                        }
                    }
                }
                if (core == kNoReadyTask) break;
                while (work_read < work_write && view.progress[view.work_ready[work_read]].issued ==
                        view.nodes[view.work_ready[work_read]].logical_count) ++work_read;
                uint32_t node = work_read < work_write ? view.work_ready[work_read] : kNoReadyTask;
                if (node == kNoReadyTask) {
                    while (early_node == kNoReadyTask ||
                        view.progress[early_node].issued == view.nodes[early_node].logical_count ||
                        view.states[early_node].remaining_wait == 0) {
                        early_node = scheduler.PopEarly();
                        if (early_node == kNoReadyTask) break;
                    }
                    node = early_node;
                }
                if (node == kNoReadyTask) break;
                auto &progress = view.progress[node];
                const bool early = view.states[node].remaining_wait != 0;
                swimlane.Dispatch(progress.first_part + progress.issued, node);
                const auto issue = owned_plan.Issue(slots, core, progress.first_part + progress.issued, io);
                if (issue.status != SlotStatus::Applied) { issue_failed = true; break; }
                ++progress.issued;
                publications[publication_count++] = {node, progress.issued};
                if (early) ++header->early_parts;
                core_cursor = (core + 1) % cores;
            }
            io.EndIssueBatch();
            swimlane.Clock();
            if (issue_failed) return finish(GmDagStatus::WorkerError);
            for (uint32_t publication = 0; publication < publication_count; ++publication) {
                const auto &item = publications[publication];
                if (!scheduler.ObservePublished(item.node, item.issued))
                    return finish(GmDagStatus::InvalidPlan);
            }
            swimlane.Phase(SwimlanePhaseKind::Dispatch, dispatch_start, publication_count, iteration);
            // A leased pending word can be filled before any ACK/FIN arrives.
            // Keep the legacy overwrite guard and the two-wave upper bound.
            if (publication_count == 0 ||
                (Slots::kPendingNeedsAck && publication_count == cores)) break;
        }
        if (scheduler.CompletedCount() < count && !io.Poll()) return finish(GmDagStatus::Timeout);
        return GmDagStatus::Running;
    };
    GmDagStatus advance_status = GmDagStatus::Running;
    const auto admit = [&](uint32_t node) {
        if (!scheduler.Admit(node)) {
            advance_status = finish(GmDagStatus::InvalidPlan);
            return false;
        }
        // This is the cooperative yield point: observe prior completions and
        // publish ready work before orchestration infers the next task.
        advance_status = advance();
        return advance_status == GmDagStatus::Running;
    };
    if (!submission.Submit(header, admit)) {
        if (advance_status != GmDagStatus::Running) return advance_status;
        return finish(GmDagStatus::InvalidPlan);
    }
    if (scheduler.AdmittedCount() != count) return finish(GmDagStatus::InvalidPlan);
    while (scheduler.CompletedCount() < count) {
        advance_status = advance();
        if (advance_status != GmDagStatus::Running) return advance_status;
    }
    if (header->completed_parts != header->part_count ||
        GmMasterStop(master, slots, io) != SlotStatus::Applied)
        return finish(GmDagStatus::WorkerError);
    while (!GmMasterWorkersExited(master, slots, io)) {
        if (!io.Poll()) return finish(GmDagStatus::Timeout);
    }
    return finish(GmDagStatus::Complete);
}

template <typename Slots, typename IO>
GmDagStatus DispatchGmDagOwned(GmDagHeader *header, IO &io) {
    CompleteGmDagSubmission submission;
    return DispatchGmDagOwned<Slots>(header, io, submission);
}

template <typename IO, typename Submission>
GmDagStatus DispatchGmDag(GmDagHeader *header, IO &io, Submission &submission) {
    if (!header || reinterpret_cast<uint64_t>(header) % 128 != 0)
        return GmDagStatus::InvalidPlan;
    io.Refresh(header);
    if (header->version == kGmLeasedVersion)
        return DispatchGmDagOwned<CoreTaskLeases>(header, io, submission);
    return DispatchGmDagOwned<CoreTaskSlots>(header, io, submission);
}

template <typename IO>
GmDagStatus DispatchGmDag(GmDagHeader *header, IO &io) {
    if (!header || reinterpret_cast<uint64_t>(header) % 128 != 0)
        return GmDagStatus::InvalidPlan;
    io.Refresh(header);
    if (header->version == kGmLeasedVersion)
        return DispatchGmDagOwned<CoreTaskLeases>(header, io);
    return DispatchGmDagOwned<CoreTaskSlots>(header, io);
}

// CANN success requires a complete DAG. Failed dispatches retain their wire
// diagnostics and notify the caller before a nonzero kernel result is returned.
template <typename IO, typename OnFailure>
uint32_t RunGmDagKernel(GmDagHeader *header, IO &io, OnFailure on_failure) {
    const auto status = DispatchGmDag(header, io);
    if (status == GmDagStatus::Complete) return 0;
    on_failure(status, header);
    return 1;
}

}  // namespace simpler::a1::per_core
