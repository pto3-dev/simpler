/* Copyright (c) PyPTO Contributors.
 * SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
 */
#include <new>

#include "a1_per_core_gm_probe.h"
#include "core_task_master.h"
#include "dependency_scheduler.h"

namespace {
namespace pc = simpler::a1::per_core;
namespace probe = gm_probe;
using simpler::a1::DependencyScheduler;

uint64_t Tick() {
    uint64_t value;
    asm volatile("isb\n\tmrs %0, cntvct_el0\n\tisb" : "=r"(value)::"memory");
    return value;
}

// Actual AICPU cache operations, following the existing mailbox dispatcher IO.
class ProbeIO {
public:
    ProbeIO() : start_(Tick()) {
        uint64_t frequency;
        asm volatile("mrs %0, cntfrq_el0" : "=r"(frequency));
        limit_ = frequency <= UINT64_MAX / 5 ? frequency * 5 : 0;
    }
    template <typename T> void Refresh(T *line, uint32_t count = 1) {
        for (uint32_t item = 0; item < count; ++item)
            for (uint64_t offset = 0; offset < offsetof(T, padding); offset += 64) {
                const uint64_t address = reinterpret_cast<uint64_t>(line + item) + offset;
                asm volatile("dc civac, %0" ::"r"(address):"memory");
            }
        asm volatile("dsb sy\n\tisb" :::"memory");
    }
    template <typename T> void Publish(T *line) {
        for (uint64_t offset = 0; offset < offsetof(T, padding); offset += 64) {
            const uint64_t address = reinterpret_cast<uint64_t>(line) + offset;
            asm volatile("dc cvac, %0" ::"r"(address):"memory");
        }
        asm volatile("dsb sy\n\tisb" :::"memory");
    }
    bool Poll() const { return limit_ != 0 && Tick() - start_ < limit_; }
private:
    uint64_t start_, limit_ = 0;
};

int Run(probe::Wire *wire) {
    ProbeIO io;
    io.Refresh(&wire->control);
    io.Refresh(&wire->configuration);
    io.Refresh(&wire->master);
    // This object is initialized on AICPU, exactly once for this owned wire.
    // Subsequent captured invocations acquire its published state, not Epoch0.
    if (wire->control.epoch == 0) new (&wire->master) probe::MasterState{};
    auto &slots = wire->master.slots;
    const pc::GmMasterView view{&wire->control, wire->commands, wire->replies};
    new (&wire->report) probe::Report{};
    auto &report = wire->report;
    const auto fail = [&](uint32_t line) {
        pc::GmMasterAbort(view, slots, io);
        report.failure_line = line;
        report.status = 4;
        io.Publish(&wire->master);
        io.Publish(&report);
        return 1;
    };
#define REQUIRE(condition) do { if (!(condition)) return fail(__LINE__); } while (false)
    REQUIRE(slots.Epoch() != UINT64_MAX);
    REQUIRE(pc::GmMasterBegin(view, slots, slots.Epoch() + 1, io) == pc::SlotStatus::Applied);
    report.epoch = slots.Epoch();
    report.status = 1;
    while (report.hello_mask != 0xff) {
        REQUIRE(io.Poll());
        for (uint32_t core = 0; core < 8; ++core) {
            const auto response = pc::GmMasterPoll(view, slots, core, io);
            REQUIRE(response.error == 0 && response.transition.completed_count == 0);
            REQUIRE(response.transition.status != pc::SlotStatus::Invalid);
            if (slots.State(core)->ready) report.hello_mask |= uint32_t{1} << core;
        }
    }
    if (wire->configuration.abort_after_hello) {
        pc::GmMasterAbort(view, slots, io);
        while (!pc::GmMasterWorkersExited(view, slots, io)) REQUIRE(io.Poll());
        report.status = 3;
        io.Publish(&wire->master);
        io.Publish(&report);
        return 0;
    }

    const simpler::a1::DependencyTask nodes[] = {
        {0, 1, 0, 4, 0, 0}, {1, 1, 0, 8, 0, 0}, {2, 0, 2, 8, 0, 0}
    };
    const uint32_t edges[] = {2, 2};
    simpler::a1::DependencyState states[3]{};
    uint32_t ready[3]{}, early[3]{}, published[3]{};
    DependencyScheduler scheduler(nodes, 3, edges, 2, states, ready, early);
    REQUIRE(scheduler.Reset());
    REQUIRE(scheduler.PopReady() == 0 && scheduler.PopReady() == 1);
    REQUIRE(scheduler.PopReady() == simpler::a1::kNoReadyTask);
    const auto issue = [&](uint32_t core, uint32_t task) {
        const auto result = pc::GmMasterIssue(view, slots, core, task, io);
        if (result.status != pc::SlotStatus::Applied || report.issued_mask & (uint32_t{1} << task))
            return false;
        report.issued_mask |= uint32_t{1} << task;
        const uint32_t node = result.ticket.node_id;
        return scheduler.ObservePublished(node, ++published[node]);
    };
    const auto consume = [&](const pc::GmMasterReply &response) {
        if (response.error != 0 || response.transition.status == pc::SlotStatus::Invalid) return false;
        for (uint32_t i = 0; i < response.transition.completed_count; ++i) {
            const auto &ticket = response.transition.completed[i];
            if (ticket.node_id >= 3) return false;
            const auto &node = wire->nodes[ticket.node_id];
            if (ticket.logical_count != node.logical_count || ticket.kind != node.kind ||
                ticket.logical_index >= node.logical_count) return false;
            const uint32_t task = (ticket.node_id == 0 ? 0 : ticket.node_id == 1 ? 4 : 12) +
                                  ticket.logical_index;
            const uint32_t bit = uint32_t{1} << task;
            if (!(report.issued_mask & bit) || report.completed_mask & bit) return false;
            report.completed_mask |= bit;
            if (++report.node_completed[ticket.node_id] == node.logical_count &&
                !scheduler.ObserveCompleted(ticket.node_id)) return false;
        }
        return true;
    };
    for (uint32_t core = 0; core < 8; ++core)
        REQUIRE(issue(core, core < 4 ? (core + 1) % 4 : 4 + (core + 3) % 8));

    // The first producer waits on a test-owned release, so its ACK cannot be
    // lost before pending is published. AIC/AIV share the same physical pool.
    for (uint32_t core = 0; core < 4; ++core) {
        while (!slots.State(core)->running_consumed) {
            REQUIRE(io.Poll());
            const auto response = pc::GmMasterPoll(view, slots, core, io);
            REQUIRE(consume(response) && response.transition.completed_count == 0);
        }
        REQUIRE(issue(core, 4 + (core + 3) % 8));
        REQUIRE(slots.State(core)->pending.sequence != 0);
        report.pending_mask |= uint32_t{1} << core;
        wire->after_pending[core].epoch = slots.Epoch();
        io.Publish(wire->after_pending + core);
    }
    for (uint32_t core = 0; core < 4; ++core) {
        const uint32_t task = 4 + (core + 3) % 8;
        const uint32_t phase = core < 2 ? 1 : 2;
        // Trace is test-owned metadata after actual ACK/FIN publication. Held
        // workers make the corresponding reply stable; no reply peek/re-read.
        do {
            REQUIRE(io.Poll());
            io.Refresh(wire->trace + task);
        } while (wire->trace[task].epoch != slots.Epoch() || wire->trace[task].phase != phase);
        const auto response = pc::GmMasterPoll(view, slots, core, io);
        REQUIRE(response.transition.completed_count == (core < 2 ? 1U : 2U));
        REQUIRE(consume(response));
        if (core < 2) {
            REQUIRE(slots.State(core)->running_consumed);
            report.coalesced_ack_mask |= uint32_t{1} << core;
            wire->after_ack[core].epoch = slots.Epoch();
            io.Publish(wire->after_ack + core);
        } else report.coalesced_fin_mask |= uint32_t{1} << core;
    }
    while (scheduler.CompletedCount() != 2) {
        REQUIRE(io.Poll());
        for (uint32_t core = 0; core < 8; ++core)
            REQUIRE(consume(pc::GmMasterPoll(view, slots, core, io)));
    }
    REQUIRE(report.completed_mask == 0xfff && scheduler.PopReady() == 2);
    for (uint32_t core = 0; core < 8; ++core) REQUIRE(issue(core, 12 + (core + 5) % 8));
    while (scheduler.CompletedCount() != 3) {
        REQUIRE(io.Poll());
        for (uint32_t core = 0; core < 8; ++core)
            REQUIRE(consume(pc::GmMasterPoll(view, slots, core, io)));
    }
    REQUIRE(report.completed_mask == (uint32_t{1} << probe::kTasks) - 1);
    REQUIRE(pc::GmMasterStop(view, slots, io) == pc::SlotStatus::Applied);
    while (!pc::GmMasterWorkersExited(view, slots, io)) REQUIRE(io.Poll());
    report.status = 2;
    io.Publish(&wire->master);
    io.Publish(&report);
    return 0;
#undef REQUIRE
}
}  // namespace

extern "C" uint32_t simpler_aicpu_init(void *) { return 0; }
extern "C" uint32_t simpler_aicpu_exec(void *payload) {
    if (!payload) return 1;
    const uint64_t address = *static_cast<const uint64_t *>(payload);
    if (address == 0 || address % alignof(gm_probe::Wire) != 0) return 1;
    return Run(reinterpret_cast<gm_probe::Wire *>(address));
}
