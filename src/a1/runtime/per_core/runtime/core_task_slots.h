/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * Copyright (c) PyPTO Contributors.
 * SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
 * This program is licensed under CANN Open Software License Agreement Version 2.0.
 * See LICENSE in the source repository for full terms.
 * Provided on an "AS IS" basis, without warranties of any kind.
 */
#pragma once

#include <array>
#include <cstdint>
#include <limits>

namespace simpler::a1::per_core {

// Bounded state-only adaptation of GDD_ESCC/pypto aicore_manager.h,
// ReleaseCoreByRegValForA1, commit 50bdc1982a47c1446183bd922d3e4f92526e881e.
// A single dispatcher owns this object. Transport and DAG callbacks live elsewhere.
inline constexpr uint32_t kCoreTaskSlotCount = 8;

enum class TaskKind : uint8_t { Aic, Aiv };
enum class ResponseKind : uint8_t { Hello, Ack, Fin };
enum class SlotStatus : uint8_t {
    Applied, Ignored, Invalid, NotReady, NotConsumed, Full, Busy, Exhausted
};

struct TaskTicket {
    uint32_t node_id = 0;
    uint32_t logical_index = 0;
    uint32_t logical_count = 0;
    TaskKind kind = TaskKind::Aic;
    uint32_t sequence = 0;
};

struct TaskResponse {
    uint64_t epoch = 0;
    uint32_t sequence = 0;
    ResponseKind kind = ResponseKind::Hello;
};

struct IssueResult {
    SlotStatus status = SlotStatus::Invalid;
    TaskTicket ticket{};
};

struct SlotTransition {
    SlotStatus status = SlotStatus::Invalid;
    std::array<TaskTicket, 2> completed{};
    uint32_t completed_count = 0;
};

struct CoreTaskState {
    bool ready = false;
    bool running_consumed = false;
    TaskTicket running{};
    TaskTicket pending{};
    uint32_t last_issued = 0;
    uint32_t last_completed = 0;
};

// Zero is reserved for empty slots/HELLO, never an issued ticket.
inline constexpr uint32_t NextTaskSequence(uint32_t previous) {
    return previous == std::numeric_limits<uint32_t>::max() ? 0 : previous + 1;
}

// The physical transport, not an ACK shortcut, determines pending credit.
enum class CommandStorage : uint32_t { SingleWord = 1, LeasedPair = 2 };

template <CommandStorage Storage>
class CoreTaskSlotTable {
public:
    static_assert(Storage == CommandStorage::SingleWord || Storage == CommandStorage::LeasedPair);
    static constexpr uint32_t kWireVersion = static_cast<uint32_t>(Storage);
    static constexpr bool kPendingNeedsAck = Storage == CommandStorage::SingleWord;
    uint64_t Epoch() const { return epoch_; }

    const CoreTaskState *State(uint32_t core) const {
        return core < kCoreTaskSlotCount ? &cores_[core] : nullptr;
    }

    // Caller must quiesce the old transport before a new invocation. Outstanding
    // tickets are never silently abandoned. Sequence identity survives replay.
    SlotStatus Begin(uint64_t epoch) {
        if (epoch == 0 || epoch <= epoch_) return SlotStatus::Invalid;
        for (const auto &core : cores_) {
            if (core.running.sequence != 0 || core.pending.sequence != 0)
                return SlotStatus::Busy;
        }
        for (auto &core : cores_) {
            core.ready = false;
            core.running_consumed = false;
        }
        epoch_ = epoch;
        return SlotStatus::Applied;
    }

    // request.sequence must be zero: the dispatcher assigns identity only after
    // all admission checks. A rejected issue consumes no sequence and no slot.
    IssueResult Issue(uint32_t core_index, TaskTicket request) {
        if (core_index >= kCoreTaskSlotCount || epoch_ == 0 ||
            request.sequence != 0 || request.logical_count == 0 ||
            request.logical_count > kCoreTaskSlotCount ||
            request.logical_index >= request.logical_count ||
            (request.kind != TaskKind::Aic && request.kind != TaskKind::Aiv))
            return {SlotStatus::Invalid, {}};
        auto &core = cores_[core_index];
        if (!core.ready) return {SlotStatus::NotReady, {}};
        if (core.pending.sequence != 0) return {SlotStatus::Full, {}};
        if constexpr (kPendingNeedsAck) {
            if (core.running.sequence != 0 && !core.running_consumed)
                return {SlotStatus::NotConsumed, {}};
        }
        const uint32_t next = NextTaskSequence(core.last_issued);
        if (next == 0) return {SlotStatus::Exhausted, {}};
        request.sequence = next;
        core.last_issued = next;
        if (core.running.sequence == 0) {
            core.running = request;
            core.running_consumed = false;
        } else {
            core.pending = request;
        }
        return {SlotStatus::Applied, request};
    }

    // Exactly one captured response per call; never reread a transport register
    // while resolving it. All validation precedes mutation.
    SlotTransition Observe(uint32_t core_index, TaskResponse response) {
        SlotTransition result;
        if (core_index >= kCoreTaskSlotCount || epoch_ == 0) return result;
        if (response.epoch < epoch_) {
            result.status = SlotStatus::Ignored;
            return result;
        }
        if (response.epoch != epoch_) return result;
        // Leased commands are retired only by FIN. A current-epoch ACK is an
        // incompatible peer, even if it names an already completed sequence.
        if constexpr (!kPendingNeedsAck) {
            if (response.kind == ResponseKind::Ack) return result;
        }
        auto &core = cores_[core_index];
        if (response.kind == ResponseKind::Hello) {
            if (response.sequence != 0) return result;
            result.status = core.ready ? SlotStatus::Ignored : SlotStatus::Applied;
            core.ready = true;
            return result;
        }
        if ((response.kind != ResponseKind::Ack && response.kind != ResponseKind::Fin) ||
            response.sequence == 0 || !core.ready || response.sequence > core.last_issued)
            return result;
        if (response.sequence <= core.last_completed) {
            result.status = SlotStatus::Ignored;
            return result;
        }
        if (response.sequence == core.running.sequence) {
            if (response.kind == ResponseKind::Ack) {
                result.status = core.running_consumed ? SlotStatus::Ignored : SlotStatus::Applied;
                core.running_consumed = true;
                return result;
            }
            Complete(core, core.running, result);
            Promote(core, false);
        } else if (response.sequence == core.pending.sequence) {
            // Sequential execution proves old running finished before pending ACK
            // or FIN. Capture its full ticket/kind before clearing either slot.
            Complete(core, core.running, result);
            if (response.kind == ResponseKind::Fin) {
                Complete(core, core.pending, result);
                core.running_consumed = false;
            } else {
                Promote(core, true);
            }
        } else {
            return result;
        }
        result.status = SlotStatus::Applied;
        return result;
    }

private:
    static void Complete(CoreTaskState &core, TaskTicket &slot, SlotTransition &result) {
        result.completed[result.completed_count++] = slot;
        core.last_completed = slot.sequence;
        slot = {};
    }

    static void Promote(CoreTaskState &core, bool consumed) {
        core.running = core.pending;
        core.pending = {};
        core.running_consumed = consumed && core.running.sequence != 0;
    }

    uint64_t epoch_ = 0;
    std::array<CoreTaskState, kCoreTaskSlotCount> cores_{};
};

using CoreTaskSlots = CoreTaskSlotTable<CommandStorage::SingleWord>;
using CoreTaskLeases = CoreTaskSlotTable<CommandStorage::LeasedPair>;
static_assert(sizeof(CoreTaskSlots) == sizeof(CoreTaskLeases));
static_assert(alignof(CoreTaskSlots) == alignof(CoreTaskLeases));

}  // namespace simpler::a1::per_core
