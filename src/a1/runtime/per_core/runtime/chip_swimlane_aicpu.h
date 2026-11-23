// Copyright (c) PyPTO Contributors.
// SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
#pragma once
#include <algorithm>
#include "chip_swimlane_wire.h"
namespace simpler::a1::per_core {
inline uint64_t SwimlaneTick() {
#if defined(__aarch64__)
    uint64_t value;
    asm volatile("isb\n\tmrs %0, cntvct_el0\n\tisb" : "=r"(value) :: "memory");
    return value;
#else
    return 0;
#endif
}
inline uint64_t SwimlaneFrequency() {
#if defined(__aarch64__)
    uint64_t value;
    asm volatile("mrs %0, cntfrq_el0" : "=r"(value));
    return value;
#else
    return 1;
#endif
}
inline SwimlaneNode *SwimlaneNodes(SwimlaneHeader *header) {
    auto *parts = reinterpret_cast<SwimlanePart *>(header + 1);
    return reinterpret_cast<SwimlaneNode *>(parts + header->parts);
}
inline void RecordSwimlanePhase(SwimlaneHeader *header, SwimlanePhaseKind kind,
    uint64_t start, uint32_t processed, uint32_t iteration = 0, uint32_t task = UINT32_MAX) {
    if (!header || !processed) return;
    const uint64_t end = SwimlaneTick();
    if (header->phase_count >= header->phase_capacity) {
        ++header->phase_dropped;
        return;
    }
    auto *phases = reinterpret_cast<SwimlanePhase *>(SwimlaneNodes(header) + header->nodes);
    phases[header->phase_count++] = {start, end, header->epoch,
        static_cast<uint32_t>(kind), iteration, processed, task, {}};
}
template <typename IO>
class SwimlaneScheduler {
public:
    explicit SwimlaneScheduler(uint64_t address, IO &io)
        : header_(reinterpret_cast<SwimlaneHeader *>(address)), io_(io) {}
    bool Begin(uint32_t nodes, uint32_t parts, uint32_t cores, uint64_t epoch) {
        if (!header_) return true;
        io_.RefreshRange(header_, sizeof(*header_));
        if (header_->magic != kSwimlaneMagic || header_->nodes != nodes ||
            header_->parts != parts || header_->cores != cores ||
            header_->capacity != SwimlaneBytes(nodes, parts)) return false;
        if (header_->version != 2) return false;
        active_ = true;
        header_->phase_capacity = SwimlanePhaseCapacity(nodes, parts);
        header_->phase_count = 0;
        header_->phase_dropped = 0;
        std::fill_n(Nodes(), nodes, SwimlaneNode{});
        header_->frequency = SwimlaneFrequency();
        header_->epoch = epoch;
        header_->start = SwimlaneTick();
        header_->end = 0;
        header_->ticks = header_->start;
        header_->max_clock_gap = 0;
        io_.PublishRange(reinterpret_cast<uint8_t *>(header_) + 64, 64);
        return true;
    }
    uint64_t Stamp() const { return active_ ? SwimlaneTick() : 0; }
    void Phase(SwimlanePhaseKind kind, uint64_t start, uint32_t processed,
               uint32_t iteration = 0, uint32_t task = UINT32_MAX) {
        if (!active_ || !processed) return;
        RecordSwimlanePhase(header_, kind, start, processed, iteration, task);
    }
    void Clock() {
        if (!active_) return;
        const auto now = SwimlaneTick();
        header_->max_clock_gap = std::max(header_->max_clock_gap, now - header_->ticks);
        header_->ticks = now;
        io_.PublishRange(reinterpret_cast<uint8_t *>(header_) + 64, 64);
    }
    void Ready(uint32_t node) {
        if (!active_) return;
        auto &record = Nodes()[node];
        record.ready = SwimlaneTick();
        record.epoch = header_->epoch;
    }
    void Dispatch(uint32_t part, uint32_t node) {
        if (!active_) return;
        auto &record = Parts()[part];
        record.dispatch = SwimlaneTick();
        record.finish = 0;
        record.scheduler_epoch = header_->epoch;
        io_.PublishRange(reinterpret_cast<uint8_t *>(&record) + 64, 64);
        auto &task = Nodes()[node];
        if (task.epoch != header_->epoch) {
            task = {};
            task.epoch = header_->epoch;
        }
        if (!task.first_publish) task.first_publish = record.dispatch;
        task.last_publish = record.dispatch;
    }
    void Complete(uint32_t part, uint32_t node, bool first, bool all) {
        if (!active_) return;
        auto &record = Parts()[part];
        record.finish = SwimlaneTick();
        io_.PublishRange(reinterpret_cast<uint8_t *>(&record) + 64, 64);
        auto &task = Nodes()[node];
        if (first) task.first_finish = record.finish;
        if (all) task.all_finish = record.finish;
    }
    void End() {
        if (!active_) return;
        Clock();
        header_->end = SwimlaneTick();
        io_.PublishRange(Nodes(), uint64_t{header_->nodes} * sizeof(SwimlaneNode) +
            uint64_t{header_->phase_count} * sizeof(SwimlanePhase));
        io_.PublishRange(reinterpret_cast<uint8_t *>(header_) + 64, 64);
    }
private:
    SwimlanePart *Parts() { return reinterpret_cast<SwimlanePart *>(header_ + 1); }
    SwimlaneNode *Nodes() { return SwimlaneNodes(header_); }
    SwimlaneHeader *header_;
    IO &io_;
    bool active_ = false;
};
class SwimlaneOrchestrationScope {
public:
    SwimlaneOrchestrationScope(uint64_t address, uint32_t task)
        : header_(reinterpret_cast<SwimlaneHeader *>(address)) {
        if (!header_ || task >= header_->nodes) return;
        record_ = SwimlaneNodes(header_) + task;
        record_->epoch = header_->epoch;
        record_->orch_start = SwimlaneTick();
    }
    ~SwimlaneOrchestrationScope() { if (record_) record_->orch_end = SwimlaneTick(); }
private:
    SwimlaneHeader *header_;
    SwimlaneNode *record_ = nullptr;
};
class SwimlaneFaninScope {
public:
    SwimlaneFaninScope(uint64_t address, uint32_t task)
        : header_(reinterpret_cast<SwimlaneHeader *>(address)), task_(task),
          start_(header_ ? SwimlaneTick() : 0) {}
    ~SwimlaneFaninScope() {
        RecordSwimlanePhase(header_, SwimlanePhaseKind::Fanin, start_, 1, task_, task_);
    }
private:
    SwimlaneHeader *header_;
    uint32_t task_;
    uint64_t start_;
};
}  // namespace simpler::a1::per_core
