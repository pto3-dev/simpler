/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * Copyright (c) PyPTO Contributors.
 * SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
 * This program is licensed under CANN Open Software License Agreement Version 2.0.
 * See LICENSE in the source repository for full terms.
 * Provided on an "AS IS" basis, without warranties of any kind.
 */
#pragma once

#include "core_task_wire.h"

namespace simpler::a1::per_core {

struct GmMasterView {
    GmControl *control;
    GmCommand *commands;
    GmReply *replies;
};

struct GmMasterReply {
    SlotTransition transition{};
    uint32_t error = 0;
};

inline bool GmMasterControlAligned(const GmMasterView &view) {
    return view.control && reinterpret_cast<uint64_t>(view.control) % 128 == 0;
}

// IO provides Refresh<T>(ptr,count), Publish<T>(ptr), Poll(), matching the
// existing AICPU MailboxIO surface. It must maintain every field before padding.
// No transport operation may invoke a scheduler callback or reenter this owner.
inline bool ValidGmMasterView(const GmMasterView &view, const GmConfiguration &config) {
    if (!view.control || !view.commands || !view.replies || !ValidGmConfiguration(config))
        return false;
    struct Range { uint64_t address; uint64_t bytes; };
    const std::array<Range, 5> regions{{
        {reinterpret_cast<uint64_t>(view.control), sizeof(GmControl)},
        {reinterpret_cast<uint64_t>(view.commands), uint64_t{config.core_count} * sizeof(GmCommand)},
        {reinterpret_cast<uint64_t>(view.replies), uint64_t{config.core_count} * sizeof(GmReply)},
        {config.nodes_address, uint64_t{config.node_count} * sizeof(NodeDescriptor)},
        {config.tasks_address, uint64_t{config.task_count} * sizeof(LogicalTaskDescriptor)}
    }};
    for (uint32_t i = 0; i < regions.size(); ++i) {
        if (regions[i].address > std::numeric_limits<uint64_t>::max() - regions[i].bytes)
            return false;
        if (i < 3 && regions[i].address % 128 != 0) return false;
        for (uint32_t j = 0; j < i; ++j) {
            if (regions[i].address < regions[j].address + regions[j].bytes &&
                regions[j].address < regions[i].address + regions[i].bytes)
                return false;
        }
    }
    return true;
}

inline bool GmMasterInvocation(const GmConfiguration &config, uint32_t task_id,
                               GmInvocation &invocation) {
    if (task_id >= config.task_count) return false;
    const auto *tasks = reinterpret_cast<const LogicalTaskDescriptor *>(config.tasks_address);
    const auto task = tasks[task_id];
    if (task.node_id >= config.node_count) return false;
    const auto *nodes = reinterpret_cast<const NodeDescriptor *>(config.nodes_address);
    const auto node = nodes[task.node_id];
    if (!ValidNode(node, config.function_count) || task.logical_index >= node.logical_count)
        return false;
    invocation = {node.arguments, node.function, task.node_id, task.logical_index,
                  node.logical_count, node.kind, task_id, 0};
    return true;
}

template <typename Slots, typename IO>
inline SlotStatus GmMasterBegin(const GmMasterView &view, Slots &slots,
                                uint64_t epoch, IO &io) {
    if (!GmMasterControlAligned(view)) return SlotStatus::Invalid;
    const auto config = ReadGmConfiguration(view.control);
    if (!ValidGmMasterView(view, config) || config.version != Slots::kWireVersion || epoch == 0 || epoch <= slots.Epoch() ||
        view.control->epoch != slots.Epoch() || !io.Poll())
        return SlotStatus::Invalid;
    io.Refresh(view.replies, config.core_count);
    // Replay never resets a live worker's line or silently discards old tickets.
    for (uint32_t core = 0; core < config.core_count; ++core) {
        const auto &reply = view.replies[core];
        if (reply.epoch != slots.Epoch() || reply.done_epoch != slots.Epoch() || reply.error != 0)
            return SlotStatus::Busy;
    }
    const auto status = slots.Begin(epoch);
    if (status != SlotStatus::Applied) return status;
    for (uint32_t core = 0; core < config.core_count; ++core) {
        auto &command = view.commands[core];
        command.word = 0;
        command.leased_words[0] = command.leased_words[1] = 0;
        command.seed_sequence = slots.State(core)->last_issued;
        command.seed_epoch = epoch;
        io.Publish(&command);
    }
    view.control->abort_epoch = 0;
    view.control->stop_epoch = 0;
    view.control->epoch = epoch;
    io.Publish(view.control);
    return SlotStatus::Applied;
}

template <typename Slots, typename IO>
inline void GmMasterAbort(const GmMasterView &view, const Slots &slots, IO &io) {
    if (GmMasterControlAligned(view) && slots.Epoch() != 0 &&
        view.control->epoch == slots.Epoch()) {
        view.control->abort_epoch = slots.Epoch();
        io.Publish(view.control);
    }
}

// Identity captured only after an accepted issue. Two credits per core,
// indexed by non-wrapping sequence; each new epoch still checks live state.
struct GmIssuedRecord {
    uint64_t epoch = 0;
    uint32_t logical_task_id = 0;
    TaskTicket ticket{};

    bool Matches(uint64_t current_epoch, uint32_t task, const TaskTicket &live) const {
        return epoch == current_epoch && logical_task_id == task &&
            ticket.sequence == live.sequence && ticket.node_id == live.node_id &&
            ticket.logical_index == live.logical_index && ticket.logical_count == live.logical_count &&
            ticket.kind == live.kind;
    }
};

namespace detail {

template <typename Slots, typename IO>
inline IssueResult GmMasterIssueOwned(
    const GmMasterView &view, const GmConfiguration &config, Slots &slots,
    uint32_t core, uint32_t task_id, IO &io) {
    if (config.version != Slots::kWireVersion || core >= config.core_count ||
        view.control->epoch != slots.Epoch() || slots.Epoch() == 0 ||
        view.control->abort_epoch == slots.Epoch() || view.control->stop_epoch == slots.Epoch() ||
        view.commands[core].seed_epoch != slots.Epoch())
        return {SlotStatus::Invalid, {}};
    if (!io.Poll()) {
        GmMasterAbort(view, slots, io);
        return {SlotStatus::Invalid, {}};
    }
    GmInvocation invocation;
    if (!GmMasterInvocation(config, task_id, invocation)) return {SlotStatus::Invalid, {}};
    const auto result = slots.Issue(core, {invocation.node_id, invocation.logical_index,
        invocation.logical_count, invocation.kind, 0});
    if (result.status != SlotStatus::Applied) return result;
    const uint64_t word = EncodeTaskWord(result.ticket.sequence, task_id);
    if constexpr (Slots::kPendingNeedsAck) view.commands[core].word = word;
    else view.commands[core].leased_words[result.ticket.sequence % 2] = word;
    io.Publish(view.commands + core);
    return result;
}

enum class GmPollFailure : uint32_t {
    Deadline = 1, Aborted, FutureEpoch, WorkerError, ZeroSequence,
    MissingTicket, OwnedIdentity, InvalidInvocation, InvalidTransition, OwnerEpoch
};

// Private failure-only use of the existing control padding; wire size/version
// and all acceptance checks are unchanged. Preserve the first rejection in an
// epoch before abort makes the original worker observation unavailable.
template <typename Slots>
inline void LatchGmPollFailure(const GmMasterView &view, const Slots &slots,
    uint32_t core, uint32_t error, GmPollFailure reason, uint64_t control_epoch,
    uint64_t word = 0, uint64_t reply_epoch = 0, uint32_t peer_error = 0) {
    if (core >= kCoreTaskSlotCount || !slots.Epoch() ||
        view.control->padding[0] == slots.Epoch()) return;
    const auto *state = slots.State(core);
    view.control->padding[1] = uint64_t{core} | (uint64_t{static_cast<uint32_t>(reason)} << 8) |
        (uint64_t{error} << 32);
    view.control->padding[2] = word;
    view.control->padding[3] = reply_epoch;
    view.control->padding[4] = control_epoch;
    view.control->padding[5] = uint64_t{peer_error} | (uint64_t{state->ready} << 32) |
        (uint64_t{state->running_consumed} << 33);
    view.control->padding[6] = uint64_t{state->last_issued} | (uint64_t{state->last_completed} << 32);
    view.control->padding[0] = slots.Epoch();
}

template <bool HelloOnly = false, typename Slots, typename IO>
inline GmMasterReply GmMasterPollOwned(
    const GmMasterView &view, const GmConfiguration &config, Slots &slots,
    uint32_t core, IO &io,
    const std::array<GmIssuedRecord, 2> *issued = nullptr) {
    GmMasterReply result;
    if (config.version != Slots::kWireVersion || core >= config.core_count || slots.Epoch() == 0) return result;
    const uint64_t observed_control_epoch = view.control->epoch;
    if (observed_control_epoch != slots.Epoch()) {
        LatchGmPollFailure(view, slots, core, static_cast<uint32_t>(GmError::Invalid),
            GmPollFailure::OwnerEpoch, observed_control_epoch);
        return result;
    }
    const auto fail = [&](uint32_t error, GmPollFailure reason, uint64_t raw = 0,
                          uint64_t epoch = 0, uint32_t peer_error = 0) {
        LatchGmPollFailure(view, slots, core, error, reason, observed_control_epoch,
            raw, epoch, peer_error);
        GmMasterAbort(view, slots, io);
        result.error = error;
        return result;
    };
    if (!io.Poll()) return fail(static_cast<uint32_t>(GmError::Timeout), GmPollFailure::Deadline);
    if (view.control->abort_epoch == slots.Epoch())
        return fail(static_cast<uint32_t>(GmError::Aborted), GmPollFailure::Aborted);
    io.Refresh(view.replies + core);
    const auto &reply = view.replies[core];
    const uint64_t raw = reply.word;  // One captured aligned 64-bit observation.
    const uint64_t epoch = reply.epoch;
    const uint32_t error = reply.error;
    if (epoch < slots.Epoch()) {
        result.transition.status = SlotStatus::Ignored;
        return result;
    }
    if (epoch != slots.Epoch()) return fail(static_cast<uint32_t>(GmError::Invalid), GmPollFailure::FutureEpoch, raw, epoch, error);
    if (error != 0) return fail(error, GmPollFailure::WorkerError, raw, epoch, error);
    if constexpr (HelloOnly) {
        // Startup has issued no tickets. Only HELLO can admit a worker; old or
        // partially published non-HELLO feedback cannot complete or stage work.
        // Keep explicit peer errors, future epochs and bounded deadlines above.
        const auto *state = slots.State(core);
        if (state->running.sequence != 0 || state->pending.sequence != 0)
            return fail(static_cast<uint32_t>(GmError::Invalid),
                GmPollFailure::InvalidTransition, raw, epoch, error);
        if (raw != 0) {
            result.transition.status = SlotStatus::Ignored;
            return result;
        }
    }
    if (raw == 0) {
        result.transition = slots.Observe(core, {epoch, 0, ResponseKind::Hello});
        return result;
    }
    const auto decoded = DecodeTaskWord(raw);
    if (decoded.sequence == 0) return fail(static_cast<uint32_t>(GmError::Invalid), GmPollFailure::ZeroSequence, raw, epoch, error);
    const auto *state = slots.State(core);
    if (decoded.sequence > state->last_completed) {
        const TaskTicket *ticket = decoded.sequence == state->running.sequence ? &state->running :
            decoded.sequence == state->pending.sequence ? &state->pending : nullptr;
        if (!ticket) return fail(static_cast<uint32_t>(GmError::Invalid), GmPollFailure::MissingTicket, raw, epoch, error);
        if (issued) {
            const auto &record = (*issued)[decoded.sequence % 2];
            if (!record.Matches(slots.Epoch(), decoded.logical_task_id, *ticket))
                return fail(static_cast<uint32_t>(GmError::Invalid), GmPollFailure::OwnedIdentity, raw, epoch, error);
        } else {
            GmInvocation invocation;
            if (!GmMasterInvocation(config, decoded.logical_task_id, invocation) ||
                ticket->node_id != invocation.node_id || ticket->logical_index != invocation.logical_index ||
                ticket->logical_count != invocation.logical_count || ticket->kind != invocation.kind)
                return fail(static_cast<uint32_t>(GmError::Invalid), GmPollFailure::InvalidInvocation, raw, epoch, error);
        }
    }
    result.transition = slots.Observe(core, {epoch, decoded.sequence,
        decoded.fin ? ResponseKind::Fin : ResponseKind::Ack});
    if (result.transition.status == SlotStatus::Invalid)
        return fail(static_cast<uint32_t>(GmError::Invalid), GmPollFailure::InvalidTransition, raw, epoch, error);
    return result;
}

}  // namespace detail

// Direct callers retain complete geometry validation on every operation.
template <typename Slots, typename IO>
inline IssueResult GmMasterIssue(const GmMasterView &view, Slots &slots,
                                 uint32_t core, uint32_t task_id, IO &io) {
    if (!GmMasterControlAligned(view)) return {SlotStatus::Invalid, {}};
    const auto config = ReadGmConfiguration(view.control);
    if (!ValidGmMasterView(view, config)) return {SlotStatus::Invalid, {}};
    return detail::GmMasterIssueOwned(view, config, slots, core, task_id, io);
}

template <typename Slots, typename IO>
inline GmMasterReply GmMasterPoll(const GmMasterView &view, Slots &slots,
                                  uint32_t core, IO &io) {
    if (!GmMasterControlAligned(view)) return {};
    const auto config = ReadGmConfiguration(view.control);
    if (!ValidGmMasterView(view, config)) return {};
    return detail::GmMasterPollOwned(view, config, slots, core, io);
}

// Only an owner of immutable control geometry and descriptor tables may retain
// this binding. Discard it before changing those allocations/configuration.
// Epoch, abort, stop, seed, task bounds, kinds and ACK/FIN remain live checks.
class GmMasterPlan {
public:
    explicit GmMasterPlan(const GmMasterView &view)
        : view_(view),
          config_(GmMasterControlAligned(view) ? ReadGmConfiguration(view.control) : GmConfiguration{}),
          valid_(GmMasterControlAligned(view) && ValidGmMasterView(view, config_)) {}

    bool Valid() const { return valid_; }

    template <typename Slots, typename IO>
    IssueResult Issue(Slots &slots, uint32_t core, uint32_t task, IO &io) const {
        if (!valid_) return {SlotStatus::Invalid, {}};
        const auto result = detail::GmMasterIssueOwned(view_, config_, slots, core, task, io);
        if (result.status == SlotStatus::Applied)
            issued_[core][result.ticket.sequence % 2] = {slots.Epoch(), task, result.ticket};
        return result;
    }

    // This phase is valid only before issuing any ticket for the new epoch.
    template <typename Slots, typename IO>
    GmMasterReply PollHello(Slots &slots, uint32_t core, IO &io) const {
        if (!valid_ || core >= config_.core_count) return {};
        return detail::GmMasterPollOwned<true>(view_, config_, slots, core, io, &issued_[core]);
    }

    template <typename Slots, typename IO>
    GmMasterReply Poll(Slots &slots, uint32_t core, IO &io) const {
        if (!valid_ || core >= config_.core_count) return {};
        return detail::GmMasterPollOwned(view_, config_, slots, core, io, &issued_[core]);
    }

private:
    const GmMasterView view_;
    const GmConfiguration config_;
    const bool valid_;
    // A single non-reentrant owner uses this plan for both Issue and Poll.
    mutable std::array<std::array<GmIssuedRecord, 2>, kCoreTaskSlotCount> issued_{};
};

template <typename Slots, typename IO>
inline SlotStatus GmMasterStop(const GmMasterView &view, const Slots &slots, IO &io) {
    if (!GmMasterControlAligned(view)) return SlotStatus::Invalid;
    const auto config = ReadGmConfiguration(view.control);
    if (!ValidGmMasterView(view, config) || slots.Epoch() == 0 ||
        config.version != Slots::kWireVersion ||
        view.control->epoch != slots.Epoch() || view.control->abort_epoch == slots.Epoch())
        return SlotStatus::Invalid;
    for (uint32_t core = 0; core < config.core_count; ++core) {
        const auto *state = slots.State(core);
        if (!state->ready || state->running.sequence != 0 || state->pending.sequence != 0)
            return SlotStatus::Busy;
    }
    view.control->stop_epoch = slots.Epoch();
    io.Publish(view.control);
    return SlotStatus::Applied;
}

template <typename Slots, typename IO>
inline bool GmMasterWorkersExited(const GmMasterView &view, const Slots &slots, IO &io) {
    if (!GmMasterControlAligned(view)) return false;
    const auto config = ReadGmConfiguration(view.control);
    if (!ValidGmMasterView(view, config) || slots.Epoch() == 0 || !io.Poll()) return false;
    io.Refresh(view.replies, config.core_count);
    for (uint32_t core = 0; core < config.core_count; ++core) {
        if (view.replies[core].epoch != slots.Epoch() ||
            view.replies[core].done_epoch != slots.Epoch())
            return false;
    }
    return true;  // Root kernel completion must still precede allocation reuse.
}

}  // namespace simpler::a1::per_core
