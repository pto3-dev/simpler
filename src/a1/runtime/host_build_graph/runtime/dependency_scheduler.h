/* Copyright (c) PyPTO Contributors.
 * SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
 */
#pragma once

#include <cstdint>
#include <type_traits>

namespace simpler::a1 {

constexpr uint32_t kNoReadyTask = UINT32_MAX;

// References within a copied plan are indices, never host pointers.
struct DependencyTask {
    uint32_t fanout_begin;
    uint32_t fanout_count;
    uint32_t wait_count;
    uint32_t block_count;
    uint32_t allow_early_resolve;
    uint32_t predicated;
};
static_assert(std::is_standard_layout_v<DependencyTask> &&
              std::is_trivially_copyable_v<DependencyTask>);

struct DependencyState {
    uint32_t remaining_wait;
    uint32_t remaining_dispatch;
    uint32_t published_blocks;
    uint32_t completed;
    uint32_t dispatch_propagated;
};

// A single scheduler owner mutates the state. Mailbox observations must be
// acquired before invoking these methods; publication alone never permits execution.
class DependencyScheduler {
public:
    DependencyScheduler(const DependencyTask *tasks, uint32_t count, const uint32_t *edges,
                        uint32_t edge_count,
                        DependencyState *states, uint32_t *ready, uint32_t *early)
        : tasks_(tasks), count_(count), edges_(edges), edge_count_(edge_count), states_(states),
          ready_(ready), early_(early) {}

    bool Reset(uint32_t initially_admitted = UINT32_MAX) {
        valid_ = false;
        admitted_ = initially_admitted == UINT32_MAX ? count_ : initially_admitted;
        if (admitted_ > count_) return false;
        ready_read_ = ready_write_ = early_read_ = early_write_ = completed_ = 0;
        if (count_ && (!tasks_ || !states_ || !ready_ || !early_)) return false;
        if (edge_count_ && !edges_) return false;
        for (uint32_t id = 0; id < count_; ++id) states_[id] = {};
        for (uint32_t id = 0; id < count_; ++id) {
            const auto &task = tasks_[id];
            if (!task.block_count || task.allow_early_resolve > 1 || task.predicated > 1 ||
                task.fanout_begin > edge_count_ ||
                task.fanout_count > edge_count_ - task.fanout_begin) return false;
            for (uint32_t i = 0; i < task.fanout_count; ++i) {
                const uint32_t child = edges_[task.fanout_begin + i];
                if (child >= count_ || child == id ||
                    states_[child].remaining_wait == UINT32_MAX) return false;
                ++states_[child].remaining_wait;
            }
        }
        for (uint32_t id = 0; id < count_; ++id) {
            if (states_[id].remaining_wait != tasks_[id].wait_count) return false;
            states_[id].remaining_dispatch = tasks_[id].wait_count;
            if (!tasks_[id].wait_count) ready_[ready_write_++] = id;
        }
        // Validate acyclicity using the caller's queue, before any mailbox publish.
        while (ready_read_ < ready_write_) {
            const auto &task = tasks_[ready_[ready_read_++]];
            for (uint32_t i = 0; i < task.fanout_count; ++i) {
                const uint32_t child = edges_[task.fanout_begin + i];
                if (--states_[child].remaining_dispatch == 0) ready_[ready_write_++] = child;
            }
        }
        if (ready_write_ != count_) return false;
        ready_read_ = ready_write_ = 0;
        for (uint32_t id = 0; id < count_; ++id) {
            states_[id] = {tasks_[id].wait_count, tasks_[id].wait_count, 0, 0, 0};
            if (id < admitted_ && !tasks_[id].wait_count) ready_[ready_write_++] = id;
        }
        valid_ = true;
        return true;
    }

    // Admission is a monotonic submission frontier. Completion may resolve a
    // future task's dependencies, but cannot publish it before its submit.
    bool Admit(uint32_t id) {
        if (!valid_ || id != admitted_ || id >= count_) return false;
        ++admitted_;
        const auto &state = states_[id];
        if (!state.remaining_wait) ready_[ready_write_++] = id;
        else if (!state.remaining_dispatch && !tasks_[id].predicated)
            early_[early_write_++] = id;
        return true;
    }

    uint32_t AdmittedCount() const { return admitted_; }

    // published_blocks is a cumulative, monotonic observation. A producer may
    // propagate only after every logical block is visible to the worker pool.
    bool ObservePublished(uint32_t id, uint32_t published_blocks) {
        if (!valid_ || id >= admitted_) return false;
        auto &state = states_[id];
        const auto &task = tasks_[id];
        if (state.completed || published_blocks < state.published_blocks ||
            published_blocks > task.block_count || task.block_count == 0) return false;
        if (state.remaining_wait && (state.remaining_dispatch || task.predicated)) return false;
        state.published_blocks = published_blocks;
        PropagatePublished(id);
        return true;
    }

    bool CanExecute(uint32_t id) const {
        return valid_ && id < admitted_ && states_[id].remaining_wait == 0 &&
               states_[id].published_blocks == tasks_[id].block_count &&
               !states_[id].completed;
    }

    // Completion is observed only after the worker has drained and published
    // writes. An early queue entry is not a completion or a data-ready signal.
    bool ObserveCompleted(uint32_t id) {
        if (!CanExecute(id)) return false;
        states_[id].completed = 1;
        ++completed_;
        const auto &task = tasks_[id];
        for (uint32_t i = 0; i < task.fanout_count; ++i) {
            const uint32_t child = edges_[task.fanout_begin + i];
            if (--states_[child].remaining_wait == 0) {
                if (child < admitted_) ready_[ready_write_++] = child;
                PropagatePublished(child);
            }
        }
        return true;
    }

    uint32_t PopReady() {
        if (!valid_) return kNoReadyTask;
        while (ready_read_ < ready_write_) {
            const uint32_t id = ready_[ready_read_++];
            if (!states_[id].completed) return id;
        }
        return kNoReadyTask;
    }

    uint32_t PopEarly() {
        if (!valid_) return kNoReadyTask;
        while (early_read_ < early_write_) {
            const uint32_t id = early_[early_read_++];
            if (!states_[id].completed && states_[id].remaining_wait != 0) return id;
        }
        return kNoReadyTask;
    }

    uint32_t CompletedCount() const { return completed_; }

private:
    void PropagatePublished(uint32_t id) {
        auto &state = states_[id];
        const auto &task = tasks_[id];
        if (!task.allow_early_resolve || state.dispatch_propagated || state.remaining_wait ||
            state.published_blocks != task.block_count) return;
        state.dispatch_propagated = 1;
        for (uint32_t i = 0; i < task.fanout_count; ++i) {
            const uint32_t child = edges_[task.fanout_begin + i];
            auto &consumer = states_[child];
            if (--consumer.remaining_dispatch == 0 && child < admitted_ && consumer.remaining_wait != 0 &&
                !tasks_[child].predicated) early_[early_write_++] = child;
        }
    }

    const DependencyTask *tasks_;
    uint32_t count_;
    const uint32_t *edges_;
    uint32_t edge_count_;
    DependencyState *states_;
    uint32_t *ready_;
    uint32_t *early_;
    uint32_t ready_read_ = 0;
    uint32_t ready_write_ = 0;
    uint32_t early_read_ = 0;
    uint32_t early_write_ = 0;
    uint32_t completed_ = 0;
    uint32_t admitted_ = 0;
    bool valid_ = false;
};

}  // namespace simpler::a1
