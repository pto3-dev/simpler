/* Copyright (c) PyPTO Contributors.
 * SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "core_task_wire.h"

namespace simpler::a1::per_core {
class GmAicpuIO {
public:
    explicit GmAicpuIO(uint64_t timeout_us) : start_(Tick()) {
        uint64_t frequency;
        asm volatile("mrs %0, cntfrq_el0" : "=r"(frequency));
        if (timeout_us > 0 && timeout_us <= 1000000)
            budget_ = frequency / 1000000 * timeout_us + frequency % 1000000 * timeout_us / 1000000;
    }
    // A poll batch spans only the bounded per-core reply scan. Commands,
    // gates, ownership checks and publication retain their existing barriers.
    void BeginPollBatch(GmReply *replies, uint32_t count) {
        batch_result_ = Poll();
        for (uint32_t core = 0; core < count; ++core)
            RefreshLines(replies + core, offsetof(GmReply, padding));
        AcquireBarrier();
        batch_replies_ = replies;
        batch_count_ = count;
    }
    void EndPollBatch() { batch_replies_ = nullptr; batch_count_ = 0; }
    template <typename T> void Refresh(T *lines, uint32_t count = 1) {
        if constexpr (std::is_same_v<T, GmReply>) {
            const auto address = reinterpret_cast<uint64_t>(lines);
            const auto begin = reinterpret_cast<uint64_t>(batch_replies_);
            if (batch_replies_ && count <= batch_count_ && address >= begin &&
                address - begin <= uint64_t{batch_count_ - count} * sizeof(GmReply)) {
                asm volatile("" ::: "memory");
                return;
            }
        }
        for (uint32_t i = 0; i < count; ++i)
            RefreshRange(lines + i, offsetof(T, padding));
    }
    void BeginIssueBatch(GmCommand *commands, uint32_t count) {
        issue_result_ = Poll();
        issue_commands_ = commands;
        issue_count_ = count;
        issue_mask_ = 0;
    }
    void EndIssueBatch() {
        for (uint32_t core = 0; core < issue_count_; ++core)
            if (issue_mask_ & (uint32_t{1} << core))
                PublishLines(issue_commands_ + core, offsetof(GmCommand, padding));
        if (issue_mask_) PublishBarrier();
        issue_commands_ = nullptr;
        issue_count_ = issue_mask_ = 0;
    }
    template <typename T> void Publish(T *line) {
        if constexpr (std::is_same_v<T, GmCommand>) {
            const auto address = reinterpret_cast<uint64_t>(line);
            const auto begin = reinterpret_cast<uint64_t>(issue_commands_);
            if (issue_commands_ && address >= begin &&
                address - begin < uint64_t{issue_count_} * sizeof(GmCommand) &&
                (address - begin) % sizeof(GmCommand) == 0) {
                issue_mask_ |= uint32_t{1} << ((address - begin) / sizeof(GmCommand));
                return;
            }
        }
        PublishRange(line, offsetof(T, padding));
    }
    void RefreshRange(void *line, uint64_t bytes) {
        RefreshLines(line, bytes);
        AcquireBarrier();
    }
    void PublishRange(void *line, uint64_t bytes) {
        PublishLines(line, bytes);
        PublishBarrier();
    }
    bool Poll() const {
        if (batch_replies_) return batch_result_;
        if (issue_commands_) return issue_result_;
        return budget_ != 0 && Tick() - start_ < budget_;
    }
private:
    static void PublishLines(void *line, uint64_t bytes) {
        const auto begin = reinterpret_cast<uint64_t>(line);
        for (uint64_t offset = 0; offset < bytes; offset += 64) {
            const auto address = begin + offset;
            asm volatile("dc cvac, %0" :: "r"(address) : "memory");
        }
    }
    static void PublishBarrier() { asm volatile("dsb sy\n\tisb" ::: "memory"); }
    GmCommand *issue_commands_ = nullptr;
    uint32_t issue_count_ = 0, issue_mask_ = 0;
    bool issue_result_ = false;
    static void RefreshLines(void *line, uint64_t bytes) {
        const auto begin = reinterpret_cast<uint64_t>(line);
        for (uint64_t offset = 0; offset < bytes; offset += 64) {
            const auto address = begin + offset;
            asm volatile("dc civac, %0" :: "r"(address) : "memory");
        }
    }
    static void AcquireBarrier() { asm volatile("dsb sy\n\tisb" ::: "memory"); }
    GmReply *batch_replies_ = nullptr;
    uint32_t batch_count_ = 0;
    bool batch_result_ = false;
    static uint64_t Tick() {
        uint64_t value;
        asm volatile("isb\n\tmrs %0, cntvct_el0\n\tisb" : "=r"(value) :: "memory");
        return value;
    }
    uint64_t start_;
    uint64_t budget_ = 0;
};
}  // namespace simpler::a1::per_core
