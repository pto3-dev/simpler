/* Copyright (c) PyPTO Contributors.
 * SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
 */
#include <algorithm>
#include <cstring>
#include <vector>

#include "mailbox_dispatcher.h"
#include "core_task_slots.h"
#include "core_task_master.h"
#include "core_task_dag_dispatcher.h"

using namespace simpler::a1;

namespace {
#define CHECK(condition) do { if (!(condition)) return __LINE__; } while (false)

struct alignas(128) Block { uint8_t bytes[128]; };

struct Fixture {
    DependencyMailboxLayout layout;
    std::vector<Block> memory;
    DependencyMailboxHeader *header;
    DependencyTask *tasks;
    uint32_t *edges;
    DependencyMailboxCore *cores;
    DependencyMailboxCommand *commands;
    DependencyMailboxGate *gates;
    DependencyInvocation *invocations;

    Fixture(std::vector<DependencyTask> plan, std::vector<uint32_t> fanout)
        : layout(plan.size(), fanout.size(), 8), memory(layout.bytes / 128),
          header(reinterpret_cast<DependencyMailboxHeader *>(memory.data())) {
        std::memset(memory.data(), 0, layout.bytes);
        auto *base = reinterpret_cast<uint8_t *>(memory.data());
        tasks = reinterpret_cast<DependencyTask *>(base + layout.tasks);
        edges = reinterpret_cast<uint32_t *>(base + layout.edges);
        cores = reinterpret_cast<DependencyMailboxCore *>(base + layout.cores);
        commands = reinterpret_cast<DependencyMailboxCommand *>(base + layout.commands);
        gates = reinterpret_cast<DependencyMailboxGate *>(base + layout.gates);
        invocations = reinterpret_cast<DependencyInvocation *>(base + layout.invocations);
        std::copy(plan.begin(), plan.end(), tasks);
        std::copy(fanout.begin(), fanout.end(), edges);
        header->version = kDependencyMailboxVersion;
        header->task_count = plan.size();
        header->edge_count = fanout.size();
        header->core_count = 8;
        header->function_count = 1;
        header->poll_limit = 100000;
        header->timeout_us = 1000000;
        header->capacity_bytes = layout.bytes;
        for (uint32_t id = 0; id < plan.size(); ++id)
            invocations[id] = {8 * uint64_t(id + 1), 0, 0};
    }
};

// Simulates independent workers with skew, stale replay state and hostile
// completion timing. It asserts all producer cores finish before any consumer.
struct WorkerIO {
    Fixture &fixture;
    std::vector<uint64_t> executed;
    std::vector<uint32_t> order;
    uint32_t polls = 0, publishes = 0, command_publishes = 0;
    uint32_t early_receipts = 0, fault = 0;
    bool stalled = false, fail_worker = false;
    bool dirty_publications = false, immediate_publications = false;
    uint32_t publication_fences = 0;
    std::vector<DependencyMailboxCommand> visible_commands;
    std::vector<DependencyMailboxGate> visible_gates;
    std::vector<uint32_t> pending_commands, pending_gates;

    explicit WorkerIO(Fixture &f)
        : fixture(f), executed(uint64_t(f.header->task_count) * 8),
          visible_commands(kDependencyMailboxSlots), visible_gates(f.header->task_count) {
        std::memcpy(visible_commands.data(), f.commands, kDependencyMailboxSlots * sizeof(DependencyMailboxCommand));
        std::memcpy(visible_gates.data(), f.gates, f.header->task_count * sizeof(DependencyMailboxGate));
    }

    template <typename T> void Refresh(T *, uint32_t = 1) {
        if (dirty_publications) fault = __LINE__;
    }

    template <typename T> void PublishDeferred(T *) {
        ++publishes;
        dirty_publications = true;
        if (immediate_publications) FlushPublications();
    }

    void PublishDeferred(DependencyMailboxCommand *command) {
        ++publishes;
        ++command_publishes;
        const auto id = static_cast<uint32_t>(command - fixture.commands);
        if (std::find(pending_commands.begin(), pending_commands.end(), id) != pending_commands.end())
            fault = __LINE__;
        pending_commands.push_back(id);
        dirty_publications = true;
        if (immediate_publications) FlushPublications();
    }

    void PublishDeferred(DependencyMailboxGate *gate) {
        ++publishes;
        pending_gates.push_back(static_cast<uint32_t>(gate - fixture.gates));
        dirty_publications = true;
        if (immediate_publications) FlushPublications();
    }

    void FlushPublications() {
        if (!dirty_publications) return;
        ++publication_fences;
        for (uint32_t id : pending_commands)
            std::memcpy(&visible_commands[id], &fixture.commands[id], sizeof(DependencyMailboxCommand));
        for (uint32_t id : pending_gates)
            std::memcpy(&visible_gates[id], &fixture.gates[id], sizeof(DependencyMailboxGate));
        pending_commands.clear();
        pending_gates.clear();
        dirty_publications = false;
    }

    template <typename T> void Publish(T *line) {
        PublishDeferred(line);
        FlushPublications();
    }

    bool Poll() {
        if (dirty_publications) fault = __LINE__;
        if (++polls > 10000) return false;
        if (stalled) return false;
        auto &f = fixture;
        const uint64_t epoch = f.header->epoch;
        for (uint32_t core = 0; core < 8; ++core) {
            auto &state = f.cores[core];
            if (state.epoch != epoch) {
                state.epoch = epoch;
                state.received_sequence = state.completed_sequence = 0;
                state.error = 0;
            }
            if (fail_worker && core == 7) { state.error = 1; continue; }
            const uint64_t sequence = state.completed_sequence + 1;
            if (sequence > f.header->task_count) continue;
            auto &command = visible_commands[(sequence - 1) % kDependencyMailboxSlots];
            if (command.epoch != epoch || command.sequence != sequence) continue;
            if (state.received_sequence != sequence) {
                state.received_sequence = sequence;
                if (visible_gates[command.task].epoch != epoch) ++early_receipts;
            }
            if (visible_gates[command.task].epoch != epoch || (polls + core) % (core + 1) != 0) continue;
            for (uint32_t parent = 0; parent < f.header->task_count; ++parent) {
                for (uint32_t e = 0; e < f.tasks[parent].fanout_count; ++e) {
                    if (f.edges[f.tasks[parent].fanout_begin + e] != command.task) continue;
                    for (uint32_t other = 0; other < 8; ++other)
                        if (executed[uint64_t(parent) * 8 + other] != epoch) fault = __LINE__;
                }
            }
            executed[uint64_t(command.task) * 8 + core] = epoch;
            state.completed_sequence = sequence;
            if (core == 0) order.push_back(command.task);
        }
        return true;
    }
};

Fixture Chain(uint32_t n, bool early) {
    std::vector<DependencyTask> tasks(n);
    std::vector<uint32_t> edges;
    for (uint32_t id = 0; id < n; ++id) {
        tasks[id] = {uint32_t(edges.size()), uint32_t(id + 1 < n), uint32_t(id > 0), 8,
                     uint32_t(early), 0};
        if (id + 1 < n) edges.push_back(id + 1);
    }
    return Fixture(tasks, edges);
}

int CheckChain(bool early) {
    auto f = Chain(257, early);
    WorkerIO io(f);
    CHECK(DispatchDependencyMailbox(f.header, io) == DependencyMailboxStatus::Complete);
    CHECK(!io.fault && f.header->completed_tasks == 257 && f.header->done_epoch == 1);
    CHECK(io.command_publishes == 257);
    CHECK((f.header->early_staged_tasks > 0) == early);
    CHECK((io.early_receipts > 0) == early);
    for (uint32_t id = 0; id < 257; ++id) CHECK(io.order[id] == id);
    return 0;
}

int CheckReplay() {
    auto f = Chain(8, true);
    for (uint64_t epoch = 1; epoch <= 7; ++epoch) {
        WorkerIO io(f);
        CHECK(DispatchDependencyMailbox(f.header, io) == DependencyMailboxStatus::Complete);
        CHECK(!io.fault && f.header->done_epoch == epoch && f.header->epoch == epoch);
        CHECK(io.command_publishes == 8);
        CHECK(std::all_of(io.executed.begin(), io.executed.end(),
                          [epoch](uint64_t value) { return value == epoch; }));
    }
    return 0;
}

int CheckNonlinear() {
    Fixture f({{0, 1, 1, 8, 1, 0}, {1, 1, 1, 8, 1, 0},
               {2, 0, 1, 8, 0, 0}, {2, 1, 0, 8, 1, 0}}, {2, 0, 1});
    WorkerIO io(f);
    CHECK(DispatchDependencyMailbox(f.header, io) == DependencyMailboxStatus::Complete);
    CHECK(!io.fault && io.order == std::vector<uint32_t>({3, 1, 0, 2}));
    CHECK(f.header->early_staged_tasks == 3);
    return 0;
}

int CheckInvalid() {
    for (uint32_t kind = 0; kind < 6; ++kind) {
        auto f = Chain(3, true);
        if (kind == 0) f.header->capacity_bytes = f.layout.bytes - 1;
        if (kind == 1) f.tasks[1].block_count = 20;
        if (kind == 2) f.tasks[1].predicated = 1;
        if (kind == 3) f.invocations[1].function = 1;
        if (kind == 4) f.edges[1] = 0;
        if (kind == 5) f.invocations[1].arguments = 3;
        WorkerIO io(f);
        CHECK(DispatchDependencyMailbox(f.header, io) == DependencyMailboxStatus::InvalidPlan);
        CHECK(io.command_publishes == 0 && f.header->abort_epoch == 1 && !f.header->done_epoch);
    }
    return 0;
}

int CheckAbort(bool worker_error) {
    auto f = Chain(3, true);
    WorkerIO io(f);
    io.stalled = !worker_error;
    io.fail_worker = worker_error;
    CHECK(DispatchDependencyMailbox(f.header, io) ==
          (worker_error ? DependencyMailboxStatus::WorkerError : DependencyMailboxStatus::Timeout));
    CHECK(f.header->abort_epoch == 1 && !f.header->done_epoch && io.command_publishes == 0);
    return 0;
}

int CheckDiamond() {
    Fixture f({{0, 2, 0, 8, 1, 0}, {2, 1, 1, 8, 1, 0},
               {3, 1, 1, 8, 0, 0}, {4, 0, 2, 8, 0, 0}}, {1, 2, 3, 3});
    WorkerIO io(f);
    CHECK(DispatchDependencyMailbox(f.header, io) == DependencyMailboxStatus::Complete);
    CHECK(!io.fault && io.command_publishes == 4 && f.header->completed_tasks == 4);
    CHECK(io.order.front() == 0 && io.order.back() == 3);
    return 0;
}
int CheckPublicationBatching() {
    auto control = Chain(257, true);
    auto candidate = Chain(257, true);
    WorkerIO immediate(control), batched(candidate);
    immediate.immediate_publications = true;
    CHECK(DispatchDependencyMailbox(control.header, immediate) == DependencyMailboxStatus::Complete);
    CHECK(DispatchDependencyMailbox(candidate.header, batched) == DependencyMailboxStatus::Complete);
    CHECK(!immediate.fault && !batched.fault);
    CHECK(immediate.order == batched.order && immediate.executed == batched.executed);
    CHECK(immediate.command_publishes == batched.command_publishes);
    CHECK(immediate.publishes == batched.publishes);
    CHECK(batched.publication_fences < immediate.publication_fences);
    CHECK(!batched.dirty_publications && candidate.header->done_epoch == 1);
    return 0;
}
}  // namespace

extern "C" int CheckMailboxDispatcher(unsigned test) {
    switch (test) {
        case 0: return CheckChain(true);
        case 1: return CheckChain(false);
        case 2: return CheckReplay();
        case 3: return CheckNonlinear();
        case 4: return CheckInvalid();
        case 5: return CheckAbort(false);
        case 6: return CheckAbort(true);
        case 7: return CheckDiamond();
        case 8: return CheckPublicationBatching();
        default: return __LINE__;
    }
}

namespace {
namespace pc = simpler::a1::per_core;

pc::TaskTicket Ticket(uint32_t node, pc::TaskKind kind = pc::TaskKind::Aic,
                      uint32_t index = 0, uint32_t count = 8) {
    return {node, index, count, kind, 0};
}

pc::SlotTransition Event(pc::CoreTaskSlots &slots, uint32_t core,
                         pc::ResponseKind kind, uint32_t sequence = 0) {
    return slots.Observe(core, {slots.Epoch(), sequence, kind});
}

bool SameTicket(const pc::TaskTicket &a, const pc::TaskTicket &b) {
    return a.node_id == b.node_id && a.logical_index == b.logical_index &&
           a.logical_count == b.logical_count && a.kind == b.kind && a.sequence == b.sequence;
}

bool SameCore(const pc::CoreTaskState &a, const pc::CoreTaskState &b) {
    return a.ready == b.ready && a.running_consumed == b.running_consumed &&
           SameTicket(a.running, b.running) && SameTicket(a.pending, b.pending) &&
           a.last_issued == b.last_issued && a.last_completed == b.last_completed;
}

int CheckSlotHello() {
    pc::CoreTaskSlots slots;
    CHECK(slots.Issue(0, Ticket(9)).status == pc::SlotStatus::Invalid);
    CHECK(Event(slots, 0, pc::ResponseKind::Hello).status == pc::SlotStatus::Invalid);
    CHECK(slots.Begin(0) == pc::SlotStatus::Invalid);
    CHECK(slots.Begin(1) == pc::SlotStatus::Applied);
    CHECK(slots.Begin(1) == pc::SlotStatus::Invalid);
    CHECK(slots.Issue(0, Ticket(9)).status == pc::SlotStatus::NotReady);
    CHECK(slots.State(0)->last_issued == 0);
    CHECK(Event(slots, 0, pc::ResponseKind::Ack, 1).status == pc::SlotStatus::Invalid);
    CHECK(Event(slots, 0, pc::ResponseKind::Hello).status == pc::SlotStatus::Applied);
    const auto first = slots.Issue(0, Ticket(9));
    CHECK(first.status == pc::SlotStatus::Applied && first.ticket.sequence == 1);
    const auto before = *slots.State(0);
    CHECK(Event(slots, 0, pc::ResponseKind::Hello).status == pc::SlotStatus::Ignored);
    CHECK(SameCore(before, *slots.State(0)));
    CHECK(slots.Begin(2) == pc::SlotStatus::Busy && slots.Epoch() == 1);
    CHECK(SameCore(before, *slots.State(0)));
    return 0;
}

int CheckSlotAckCredit() {
    pc::CoreTaskSlots slots;
    CHECK(slots.Begin(1) == pc::SlotStatus::Applied);
    CHECK(Event(slots, 0, pc::ResponseKind::Hello).status == pc::SlotStatus::Applied);
    const auto first = slots.Issue(0, Ticket(42));
    CHECK(first.status == pc::SlotStatus::Applied);
    const auto before = *slots.State(0);
    CHECK(slots.Issue(0, Ticket(43)).status == pc::SlotStatus::NotConsumed);
    CHECK(SameCore(before, *slots.State(0)));
    auto result = Event(slots, 0, pc::ResponseKind::Ack, first.ticket.sequence);
    CHECK(result.status == pc::SlotStatus::Applied && result.completed_count == 0);
    CHECK(Event(slots, 0, pc::ResponseKind::Ack, first.ticket.sequence).status ==
          pc::SlotStatus::Ignored);
    const auto second = slots.Issue(0, Ticket(43, pc::TaskKind::Aiv, 3, 4));
    CHECK(second.status == pc::SlotStatus::Applied && second.ticket.sequence == 2);
    CHECK(SameTicket(slots.State(0)->running, first.ticket));
    CHECK(SameTicket(slots.State(0)->pending, second.ticket));
    const auto full = *slots.State(0);
    CHECK(slots.Issue(0, Ticket(44)).status == pc::SlotStatus::Full);
    CHECK(SameCore(full, *slots.State(0)));
    return 0;
}

int CheckSlotRunningFin() {
    pc::CoreTaskSlots slots;
    CHECK(slots.Begin(7) == pc::SlotStatus::Applied);
    CHECK(Event(slots, 2, pc::ResponseKind::Hello).status == pc::SlotStatus::Applied);
    const auto first = slots.Issue(2, Ticket(90, pc::TaskKind::Aiv));
    CHECK(Event(slots, 2, pc::ResponseKind::Ack, first.ticket.sequence).status ==
          pc::SlotStatus::Applied);
    const auto second = slots.Issue(2, Ticket(91, pc::TaskKind::Aic));
    auto result = Event(slots, 2, pc::ResponseKind::Fin, first.ticket.sequence);
    CHECK(result.status == pc::SlotStatus::Applied && result.completed_count == 1);
    CHECK(SameTicket(result.completed[0], first.ticket));
    CHECK(SameTicket(slots.State(2)->running, second.ticket));
    CHECK(!slots.State(2)->running_consumed && slots.State(2)->pending.sequence == 0);
    const auto promoted = *slots.State(2);
    CHECK(slots.Issue(2, Ticket(92)).status == pc::SlotStatus::NotConsumed);
    CHECK(SameCore(promoted, *slots.State(2)));
    result = Event(slots, 2, pc::ResponseKind::Fin, first.ticket.sequence);
    CHECK(result.status == pc::SlotStatus::Ignored && result.completed_count == 0);
    CHECK(SameCore(promoted, *slots.State(2)));
    result = Event(slots, 2, pc::ResponseKind::Fin, second.ticket.sequence);
    CHECK(result.completed_count == 1 && SameTicket(result.completed[0], second.ticket));
    CHECK(slots.State(2)->running.sequence == 0 && !slots.State(2)->running_consumed);
    return 0;
}

int CheckSlotPendingAck() {
    for (pc::TaskKind kind : {pc::TaskKind::Aic, pc::TaskKind::Aiv}) {
        pc::CoreTaskSlots slots;
        CHECK(slots.Begin(1) == pc::SlotStatus::Applied);
        CHECK(Event(slots, 0, pc::ResponseKind::Hello).status == pc::SlotStatus::Applied);
        const auto first = slots.Issue(0, Ticket(0, kind));
        CHECK(Event(slots, 0, pc::ResponseKind::Ack, first.ticket.sequence).status ==
              pc::SlotStatus::Applied);
        const auto other = kind == pc::TaskKind::Aic ? pc::TaskKind::Aiv : pc::TaskKind::Aic;
        const auto second = slots.Issue(0, Ticket(1, other));
        auto result = Event(slots, 0, pc::ResponseKind::Ack, second.ticket.sequence);
        CHECK(result.status == pc::SlotStatus::Applied && result.completed_count == 1);
        CHECK(SameTicket(result.completed[0], first.ticket));
        CHECK(SameTicket(slots.State(0)->running, second.ticket));
        CHECK(slots.State(0)->running_consumed && slots.State(0)->pending.sequence == 0);
        CHECK(slots.State(0)->last_completed == first.ticket.sequence);
        result = Event(slots, 0, pc::ResponseKind::Ack, second.ticket.sequence);
        CHECK(result.status == pc::SlotStatus::Ignored && result.completed_count == 0);
        const auto third = slots.Issue(0, Ticket(2, kind));
        CHECK(third.status == pc::SlotStatus::Applied && third.ticket.sequence == 3);
        result = Event(slots, 0, pc::ResponseKind::Fin, third.ticket.sequence);
        CHECK(result.completed_count == 2);
        CHECK(SameTicket(result.completed[0], second.ticket));
        CHECK(SameTicket(result.completed[1], third.ticket));
    }
    return 0;
}

int CheckSlotPendingFin() {
    pc::CoreTaskSlots slots;
    CHECK(slots.Begin(1) == pc::SlotStatus::Applied);
    CHECK(Event(slots, 0, pc::ResponseKind::Hello).status == pc::SlotStatus::Applied);
    const auto first = slots.Issue(0, Ticket(7, pc::TaskKind::Aiv, 3, 4));
    CHECK(Event(slots, 0, pc::ResponseKind::Ack, first.ticket.sequence).status ==
          pc::SlotStatus::Applied);
    const auto second = slots.Issue(0, Ticket(7, pc::TaskKind::Aic, 7, 8));
    auto result = Event(slots, 0, pc::ResponseKind::Fin, second.ticket.sequence);
    CHECK(result.status == pc::SlotStatus::Applied && result.completed_count == 2);
    CHECK(SameTicket(result.completed[0], first.ticket));
    CHECK(SameTicket(result.completed[1], second.ticket));
    CHECK(slots.State(0)->running.sequence == 0 && slots.State(0)->pending.sequence == 0);
    const auto empty = *slots.State(0);
    for (uint32_t sequence : {first.ticket.sequence, second.ticket.sequence}) {
        for (auto kind : {pc::ResponseKind::Ack, pc::ResponseKind::Fin}) {
            result = Event(slots, 0, kind, sequence);
            CHECK(result.status == pc::SlotStatus::Ignored && result.completed_count == 0);
            CHECK(SameCore(empty, *slots.State(0)));
        }
    }
    CHECK(slots.Issue(0, Ticket(88)).ticket.sequence == 3);
    return 0;
}

int CheckSlotReplay() {
    pc::CoreTaskSlots slots;
    uint32_t previous = 0;
    for (uint64_t epoch = 1; epoch <= 7; ++epoch) {
        CHECK(slots.Begin(epoch) == pc::SlotStatus::Applied);
        CHECK(!slots.State(0)->ready);
        const auto before = *slots.State(0);
        auto result = slots.Observe(0, {epoch - 1, previous, pc::ResponseKind::Fin});
        CHECK(result.status == pc::SlotStatus::Ignored && result.completed_count == 0);
        CHECK(slots.Observe(0, {epoch - 1, 0, pc::ResponseKind::Hello}).status ==
              pc::SlotStatus::Ignored);
        CHECK(SameCore(before, *slots.State(0)));
        CHECK(slots.Issue(0, Ticket(0)).status == pc::SlotStatus::NotReady);
        CHECK(Event(slots, 0, pc::ResponseKind::Hello).status == pc::SlotStatus::Applied);
        const auto first = slots.Issue(0, Ticket(0));
        CHECK(first.status == pc::SlotStatus::Applied && first.ticket.sequence == previous + 1);
        const auto active = *slots.State(0);
        result = slots.Observe(0, {epoch - 1, first.ticket.sequence, pc::ResponseKind::Fin});
        CHECK(result.status == pc::SlotStatus::Ignored && result.completed_count == 0);
        CHECK(SameCore(active, *slots.State(0)));
        result = Event(slots, 0, pc::ResponseKind::Fin, first.ticket.sequence);
        CHECK(result.completed_count == 1 && SameTicket(result.completed[0], first.ticket));
        previous = first.ticket.sequence;
    }
    return 0;
}

int CheckSlotInvalidResponses() {
    pc::CoreTaskSlots slots;
    CHECK(slots.Begin(4) == pc::SlotStatus::Applied);
    CHECK(Event(slots, 0, pc::ResponseKind::Hello).status == pc::SlotStatus::Applied);
    const auto first = slots.Issue(0, Ticket(2));
    CHECK(first.status == pc::SlotStatus::Applied);
    const auto before = *slots.State(0);
    const std::array<pc::TaskResponse, 7> invalid{{
        {5, first.ticket.sequence, pc::ResponseKind::Ack},
        {5, first.ticket.sequence, pc::ResponseKind::Fin},
        {5, 0, pc::ResponseKind::Hello},
        {4, 0, pc::ResponseKind::Ack},
        {4, 0, pc::ResponseKind::Fin},
        {4, first.ticket.sequence, pc::ResponseKind::Hello},
        {4, first.ticket.sequence, static_cast<pc::ResponseKind>(99)}
    }};
    for (auto response : invalid) {
        const auto result = slots.Observe(0, response);
        CHECK(result.status == pc::SlotStatus::Invalid && result.completed_count == 0);
        CHECK(SameCore(before, *slots.State(0)));
    }
    for (auto kind : {pc::ResponseKind::Ack, pc::ResponseKind::Fin}) {
        const auto result = Event(slots, 0, kind, first.ticket.sequence + 1);
        CHECK(result.status == pc::SlotStatus::Invalid && result.completed_count == 0);
        CHECK(SameCore(before, *slots.State(0)));
    }
    CHECK(Event(slots, 8, pc::ResponseKind::Hello).status == pc::SlotStatus::Invalid);
    CHECK(Event(slots, 8, pc::ResponseKind::Fin, 1).status == pc::SlotStatus::Invalid);
    CHECK(slots.State(8) == nullptr && SameCore(before, *slots.State(0)));
    return 0;
}

int CheckSlotInvalidTickets() {
    pc::CoreTaskSlots slots;
    CHECK(slots.Begin(1) == pc::SlotStatus::Applied);
    CHECK(Event(slots, 0, pc::ResponseKind::Hello).status == pc::SlotStatus::Applied);
    const auto before = *slots.State(0);
    std::array<pc::TaskTicket, 5> invalid{{
        Ticket(1, pc::TaskKind::Aic, 0, 0),
        Ticket(1, pc::TaskKind::Aic, 0, 9),
        Ticket(1, pc::TaskKind::Aic, 4, 4),
        Ticket(1, static_cast<pc::TaskKind>(99)),
        Ticket(1)
    }};
    invalid[4].sequence = 55;
    for (auto ticket : invalid) {
        const auto result = slots.Issue(0, ticket);
        CHECK(result.status == pc::SlotStatus::Invalid && result.ticket.sequence == 0);
        CHECK(SameCore(before, *slots.State(0)));
    }
    CHECK(slots.Issue(8, Ticket(1)).status == pc::SlotStatus::Invalid);
    CHECK(SameCore(before, *slots.State(0)));
    CHECK(pc::NextTaskSequence(0) == 1);
    CHECK(pc::NextTaskSequence(std::numeric_limits<uint32_t>::max() - 1) ==
          std::numeric_limits<uint32_t>::max());
    CHECK(pc::NextTaskSequence(std::numeric_limits<uint32_t>::max()) == 0);
    CHECK(slots.Issue(0, Ticket(99, pc::TaskKind::Aiv, 0, 1)).ticket.sequence == 1);
    return 0;
}

int CheckSlotIndependentCores() {
    pc::CoreTaskSlots slots;
    CHECK(slots.Begin(1) == pc::SlotStatus::Applied);
    std::array<pc::TaskTicket, 8> tickets{};
    for (uint32_t core = 0; core < 8; ++core) {
        CHECK(Event(slots, core, pc::ResponseKind::Hello).status == pc::SlotStatus::Applied);
        const auto result = slots.Issue(core, Ticket(core < 4 ? 10 : 20,
            core < 4 ? pc::TaskKind::Aiv : pc::TaskKind::Aic, core % 4, 4));
        CHECK(result.status == pc::SlotStatus::Applied && result.ticket.sequence == 1);
        tickets[core] = result.ticket;
    }
    for (uint32_t core : {7U, 0U, 5U, 2U, 6U, 1U, 4U, 3U}) {
        const auto result = Event(slots, core, pc::ResponseKind::Fin, tickets[core].sequence);
        CHECK(result.completed_count == 1 && SameTicket(result.completed[0], tickets[core]));
        CHECK(slots.State(core)->running.sequence == 0);
    }
    CHECK(slots.Begin(2) == pc::SlotStatus::Applied);
    for (uint32_t core = 0; core < 8; ++core) {
        CHECK(!slots.State(core)->ready && slots.State(core)->last_issued == 1);
        CHECK(Event(slots, core, pc::ResponseKind::Hello).status == pc::SlotStatus::Applied);
        CHECK(slots.Issue(core, Ticket(30, pc::TaskKind::Aic, core, 8)).ticket.sequence == 2);
    }
    return 0;
}

int CheckSlotCoalescedChain() {
    pc::CoreTaskSlots slots;
    CHECK(slots.Begin(1) == pc::SlotStatus::Applied);
    CHECK(Event(slots, 0, pc::ResponseKind::Hello).status == pc::SlotStatus::Applied);
    auto current = slots.Issue(0, Ticket(0, pc::TaskKind::Aiv)).ticket;
    CHECK(Event(slots, 0, pc::ResponseKind::Ack, current.sequence).status ==
          pc::SlotStatus::Applied);
    uint32_t completed = 0;
    for (uint32_t node = 1; node < 65; ++node) {
        const auto kind = node % 2 ? pc::TaskKind::Aic : pc::TaskKind::Aiv;
        const auto next = slots.Issue(0, Ticket(node, kind));
        CHECK(next.status == pc::SlotStatus::Applied && next.ticket.sequence == node + 1);
        // Only the later ACK is observed; old FIN has been overwritten.
        const auto result = Event(slots, 0, pc::ResponseKind::Ack, next.ticket.sequence);
        CHECK(result.status == pc::SlotStatus::Applied && result.completed_count == 1);
        CHECK(SameTicket(result.completed[0], current));
        ++completed;
        const auto stable = *slots.State(0);
        const auto duplicate = Event(slots, 0, pc::ResponseKind::Fin, current.sequence);
        CHECK(duplicate.status == pc::SlotStatus::Ignored && duplicate.completed_count == 0);
        CHECK(SameCore(stable, *slots.State(0)));
        current = next.ticket;
    }
    const auto last = Event(slots, 0, pc::ResponseKind::Fin, current.sequence);
    CHECK(last.completed_count == 1 && SameTicket(last.completed[0], current));
    CHECK(completed + last.completed_count == 65);
    CHECK(slots.State(0)->last_completed == 65 && slots.State(0)->running.sequence == 0);
    return 0;
}
}  // namespace

extern "C" int CheckCoreTaskSlots(unsigned test) {
    switch (test) {
        case 0: return CheckSlotHello();
        case 1: return CheckSlotAckCredit();
        case 2: return CheckSlotRunningFin();
        case 3: return CheckSlotPendingAck();
        case 4: return CheckSlotPendingFin();
        case 5: return CheckSlotReplay();
        case 6: return CheckSlotInvalidResponses();
        case 7: return CheckSlotInvalidTickets();
        case 8: return CheckSlotIndependentCores();
        case 9: return CheckSlotCoalescedChain();
        default: return __LINE__;
    }
}

namespace {
struct GmFixture;
struct GmTestIO {
    GmFixture *fixture = nullptr;
    uint32_t refreshes = 0, publications = 0, fault = 0;
    bool within_deadline = true;
    template <typename T> void Refresh(T *, uint32_t = 1) { ++refreshes; }
    template <typename T> void Publish(T *line);
    bool Poll() const { return within_deadline; }
};

struct GmFixture {
    pc::GmControl control{};
    std::array<pc::GmCommand, 8> commands{};
    std::array<pc::GmReply, 8> replies{};
    std::array<pc::NodeDescriptor, 2> nodes{};
    std::array<pc::LogicalTaskDescriptor, 12> tasks{};
    std::array<uint64_t, 8> arguments{};
    pc::CoreTaskSlots slots{};
    GmTestIO io;

    GmFixture() : io{this} {
        control.core_count = 8;
        control.node_count = 2;
        control.task_count = 12;
        control.function_count = 2;
        control.poll_limit = 1000;
        control.nodes_address = reinterpret_cast<uint64_t>(nodes.data());
        control.tasks_address = reinterpret_cast<uint64_t>(tasks.data());
        nodes[0].arguments = reinterpret_cast<uint64_t>(arguments.data());
        nodes[0].function = 0;
        nodes[0].logical_count = 4;
        nodes[0].kind = pc::TaskKind::Aiv;
        nodes[1] = nodes[0];
        nodes[1].function = 1;
        nodes[1].logical_count = 8;
        nodes[1].kind = pc::TaskKind::Aic;
        for (uint32_t i = 0; i < 12; ++i) tasks[i] = {i < 4 ? 0U : 1U, i < 4 ? i : i - 4};
    }

    pc::GmMasterView View() { return {&control, commands.data(), replies.data()}; }
    pc::SlotTransition Hello(uint32_t core) {
        replies[core].epoch = slots.Epoch();
        replies[core].done_epoch = 0;
        replies[core].word = 0;
        return pc::GmMasterPoll(View(), slots, core, io).transition;
    }
    pc::GmMasterReply Response(uint32_t core, uint32_t sequence, uint32_t task, bool fin) {
        replies[core].epoch = slots.Epoch();
        replies[core].word = pc::EncodeTaskWord(sequence, task, fin);
        return pc::GmMasterPoll(View(), slots, core, io);
    }
};

template <typename T> void GmTestIO::Publish(T *line) {
    ++publications;
    const uint64_t address = reinterpret_cast<uint64_t>(line);
    const uint64_t replies = reinterpret_cast<uint64_t>(fixture->replies.data());
    if (address >= replies && address < replies + sizeof(fixture->replies)) fault = __LINE__;
    if (address == reinterpret_cast<uint64_t>(&fixture->control) && fixture->control.epoch != 0) {
        for (const auto &command : fixture->commands) {
            if (command.seed_epoch != fixture->control.epoch) fault = __LINE__;
        }
    }
}

int CheckGmWord() {
    for (uint32_t sequence : {1U, 7U, std::numeric_limits<uint32_t>::max()}) {
        for (uint32_t task : {0U, 123U, uint32_t{0x7fffffff}}) {
            for (bool fin : {false, true}) {
                const auto raw = pc::EncodeTaskWord(sequence, task, fin);
                const auto decoded = pc::DecodeTaskWord(raw);
                CHECK(raw != 0 && decoded.sequence == sequence && decoded.logical_task_id == task);
                CHECK(decoded.fin == fin);
            }
        }
    }
    CHECK(pc::EncodeTaskWord(0, 0) == 0);
    CHECK(pc::EncodeTaskWord(1, 0x80000000U) == 0);
    CHECK(pc::DecodeTaskWord(0).sequence == 0);
    return 0;
}

int CheckGmBegin() {
    GmFixture f;
    CHECK(pc::GmMasterBegin(f.View(), f.slots, 1, f.io) == pc::SlotStatus::Applied);
    CHECK(f.control.epoch == 1 && f.io.publications == 9 && f.io.fault == 0);
    CHECK(pc::GmMasterIssue(f.View(), f.slots, 0, 0, f.io).status == pc::SlotStatus::NotReady);
    CHECK(f.commands[0].word == 0);
    CHECK(f.Hello(0).status == pc::SlotStatus::Applied);
    CHECK(pc::GmMasterIssue(f.View(), f.slots, 0, 0, f.io).status == pc::SlotStatus::Applied);
    const auto publications = f.io.publications;
    CHECK(pc::GmMasterBegin(f.View(), f.slots, 2, f.io) == pc::SlotStatus::Busy);
    CHECK(f.control.epoch == 1 && f.slots.Epoch() == 1 && f.io.publications == publications);
    CHECK(pc::GmMasterStop(f.View(), f.slots, f.io) == pc::SlotStatus::Busy);
    return 0;
}

int CheckGmCoalesced() {
    GmFixture f;
    CHECK(pc::GmMasterBegin(f.View(), f.slots, 1, f.io) == pc::SlotStatus::Applied);
    CHECK(f.Hello(3).status == pc::SlotStatus::Applied);
    const auto first = pc::GmMasterIssue(f.View(), f.slots, 3, 2, f.io);
    CHECK(first.status == pc::SlotStatus::Applied && first.ticket.kind == pc::TaskKind::Aiv);
    auto response = f.Response(3, first.ticket.sequence, 2, false);
    CHECK(response.error == 0 && response.transition.completed_count == 0);
    const auto second = pc::GmMasterIssue(f.View(), f.slots, 3, 11, f.io);
    CHECK(second.status == pc::SlotStatus::Applied && second.ticket.kind == pc::TaskKind::Aic);
    const auto refreshes = f.io.refreshes;
    response = f.Response(3, second.ticket.sequence, 11, false);
    CHECK(f.io.refreshes == refreshes + 1);
    CHECK(response.error == 0 && response.transition.completed_count == 1);
    CHECK(SameTicket(response.transition.completed[0], first.ticket));
    CHECK(f.slots.State(3)->running_consumed);
    const auto third = pc::GmMasterIssue(f.View(), f.slots, 3, 1, f.io);
    response = f.Response(3, third.ticket.sequence, 1, true);
    CHECK(response.error == 0 && response.transition.completed_count == 2);
    CHECK(SameTicket(response.transition.completed[0], second.ticket));
    CHECK(SameTicket(response.transition.completed[1], third.ticket));
    response = f.Response(3, first.ticket.sequence, 2, true);
    CHECK(response.error == 0 && response.transition.status == pc::SlotStatus::Ignored);
    CHECK(response.transition.completed_count == 0 && f.io.fault == 0);
    return 0;
}

int CheckGmReplay() {
    GmFixture f;
    for (uint64_t epoch = 1; epoch <= 3; ++epoch) {
        CHECK(pc::GmMasterBegin(f.View(), f.slots, epoch, f.io) == pc::SlotStatus::Applied);
        for (uint32_t core = 0; core < 8; ++core) {
            CHECK(f.commands[core].seed_sequence == epoch - 1);
            CHECK(f.replies[core].epoch == epoch - 1);  // Master did not reset worker lines.
            const auto stale = pc::GmMasterPoll(f.View(), f.slots, core, f.io);
            CHECK(stale.transition.status == pc::SlotStatus::Ignored && stale.error == 0);
            CHECK(f.Hello(core).status == pc::SlotStatus::Applied);
            const auto task = core < 4 ? core : core + 4;
            const auto issued = pc::GmMasterIssue(f.View(), f.slots, core, task, f.io);
            CHECK(issued.status == pc::SlotStatus::Applied && issued.ticket.sequence == epoch);
            const auto response = f.Response(core, issued.ticket.sequence, task, true);
            CHECK(response.transition.completed_count == 1 && response.error == 0);
        }
        CHECK(pc::GmMasterStop(f.View(), f.slots, f.io) == pc::SlotStatus::Applied);
        CHECK(!pc::GmMasterWorkersExited(f.View(), f.slots, f.io));
        CHECK(pc::GmMasterBegin(f.View(), f.slots, epoch + 1, f.io) == pc::SlotStatus::Busy);
        for (auto &reply : f.replies) reply.done_epoch = epoch;
        CHECK(pc::GmMasterWorkersExited(f.View(), f.slots, f.io));
    }
    CHECK(f.io.fault == 0);
    return 0;
}

int CheckGmBadReplies() {
    for (uint32_t invalid = 0; invalid < 5; ++invalid) {
        GmFixture f;
        CHECK(pc::GmMasterBegin(f.View(), f.slots, 1, f.io) == pc::SlotStatus::Applied);
        CHECK(f.Hello(0).status == pc::SlotStatus::Applied);
        const auto issued = pc::GmMasterIssue(f.View(), f.slots, 0, 0, f.io);
        CHECK(issued.status == pc::SlotStatus::Applied);
        f.replies[0].word = pc::EncodeTaskWord(issued.ticket.sequence, 0);
        if (invalid == 0) f.replies[0].epoch = 2;
        if (invalid == 1) f.replies[0].word = 1;  // Non-HELLO with reserved sequence0.
        if (invalid == 2) f.replies[0].word = pc::EncodeTaskWord(2, 0);
        if (invalid == 3) f.replies[0].word = pc::EncodeTaskWord(1, 4);  // Wrong node/kind.
        if (invalid == 4) f.replies[0].error = 99;
        const auto before = *f.slots.State(0);
        const auto response = pc::GmMasterPoll(f.View(), f.slots, 0, f.io);
        CHECK(response.error != 0 && response.transition.completed_count == 0);
        CHECK(f.control.abort_epoch == 1 && SameCore(before, *f.slots.State(0)));
        CHECK(pc::GmMasterIssue(f.View(), f.slots, 0, 1, f.io).status == pc::SlotStatus::Invalid);
    }
    return 0;
}

int CheckGmBadDescriptors() {
    for (uint32_t invalid = 0; invalid < 6; ++invalid) {
        GmFixture f;
        CHECK(pc::GmMasterBegin(f.View(), f.slots, 1, f.io) == pc::SlotStatus::Applied);
        CHECK(f.Hello(0).status == pc::SlotStatus::Applied);
        if (invalid == 0) f.tasks[0].node_id = 2;
        if (invalid == 1) f.tasks[0].logical_index = 4;
        if (invalid == 2) f.nodes[0].arguments = 3;
        if (invalid == 3) f.nodes[0].function = 2;
        if (invalid == 4) f.nodes[0].logical_count = 9;
        if (invalid == 5) f.nodes[0].kind = static_cast<pc::TaskKind>(99);
        const auto before = *f.slots.State(0);
        const auto publications = f.io.publications;
        CHECK(pc::GmMasterIssue(f.View(), f.slots, 0, 0, f.io).status == pc::SlotStatus::Invalid);
        CHECK(SameCore(before, *f.slots.State(0)) && f.commands[0].word == 0);
        CHECK(f.io.publications == publications);
    }
    return 0;
}

int CheckGmGeometry() {
    for (uint32_t invalid = 0; invalid < 5; ++invalid) {
        GmFixture f;
        auto view = f.View();
        if (invalid == 0) view.replies = reinterpret_cast<pc::GmReply *>(f.commands.data());
        if (invalid == 1) f.control.tasks_address = reinterpret_cast<uint64_t>(f.replies.data());
        if (invalid == 2) f.control.nodes_address = std::numeric_limits<uint64_t>::max() - 31;
        if (invalid == 3) f.control.core_count = 9;
        if (invalid == 4) f.control.poll_limit = 0;
        CHECK(pc::GmMasterBegin(view, f.slots, 1, f.io) == pc::SlotStatus::Invalid);
        CHECK(f.slots.Epoch() == 0 && f.control.epoch == 0 && f.io.publications == 0);
    }
    return 0;
}

int CheckGmTimeoutAndStaleError() {
    GmFixture f;
    CHECK(pc::GmMasterBegin(f.View(), f.slots, 1, f.io) == pc::SlotStatus::Applied);
    f.replies[0].error = 99;  // Stale epoch0 must not abort this invocation.
    auto response = pc::GmMasterPoll(f.View(), f.slots, 0, f.io);
    CHECK(response.error == 0 && response.transition.status == pc::SlotStatus::Ignored);
    f.replies[0].error = 0;
    CHECK(f.Hello(0).status == pc::SlotStatus::Applied);
    const auto before = *f.slots.State(0);
    f.io.within_deadline = false;
    response = pc::GmMasterPoll(f.View(), f.slots, 0, f.io);
    CHECK(response.error == static_cast<uint32_t>(pc::GmError::Timeout));
    CHECK(response.transition.completed_count == 0 && f.control.abort_epoch == 1);
    CHECK(SameCore(before, *f.slots.State(0)) && f.io.fault == 0);
    return 0;
}
}  // namespace

namespace {
int CheckOwnedPlanGeometry() {
    for (uint32_t invalid = 0; invalid < 8; ++invalid) {
        GmFixture f;
        auto view = f.View();
        if (invalid == 0) view.control = nullptr;
        if (invalid == 1) view.control = reinterpret_cast<pc::GmControl *>(1);
        if (invalid == 2) view.replies = reinterpret_cast<pc::GmReply *>(f.commands.data());
        if (invalid == 3) view.commands = nullptr;
        if (invalid == 4) f.control.core_count = 9;
        if (invalid == 5) f.control.nodes_address = UINT64_MAX - 31;
        if (invalid == 6) f.control.tasks_address = reinterpret_cast<uint64_t>(f.replies.data());
        if (invalid == 7) f.control.poll_limit = 0;
        const pc::GmMasterPlan plan(view);
        CHECK(!plan.Valid());
        CHECK(plan.Issue(f.slots, 0, 0, f.io).status == pc::SlotStatus::Invalid);
        CHECK(plan.Poll(f.slots, 0, f.io).transition.completed_count == 0);
        CHECK(f.io.publications == 0 && f.io.refreshes == 0 && f.slots.Epoch() == 0);
    }
    return 0;
}

bool SameReply(const pc::GmMasterReply &a, const pc::GmMasterReply &b) {
    if (a.error != b.error || a.transition.status != b.transition.status ||
        a.transition.completed_count != b.transition.completed_count) return false;
    for (uint32_t i = 0; i < a.transition.completed_count; ++i)
        if (!SameTicket(a.transition.completed[i], b.transition.completed[i])) return false;
    return true;
}

int CheckOwnedPlanEquivalentReplay() {
    GmFixture checked, owned;
    const pc::GmMasterPlan plan(owned.View());
    CHECK(plan.Valid());
    for (uint64_t epoch = 1; epoch <= 3; ++epoch) {
        CHECK(pc::GmMasterBegin(checked.View(), checked.slots, epoch, checked.io) == pc::SlotStatus::Applied);
        CHECK(pc::GmMasterBegin(owned.View(), owned.slots, epoch, owned.io) == pc::SlotStatus::Applied);
        for (uint32_t core = 0; core < 8; ++core) {
            const auto expected = checked.Hello(core);
            owned.replies[core].epoch = epoch;
            owned.replies[core].done_epoch = 0;
            owned.replies[core].word = 0;
            const auto actual = plan.Poll(owned.slots, core, owned.io);
            CHECK(actual.error == 0 && actual.transition.status == expected.status);
        }
        uint32_t sequence = 0;
        for (uint32_t task : {2U, 11U, 1U}) {
            const auto a = pc::GmMasterIssue(checked.View(), checked.slots, 3, task, checked.io);
            const auto b = plan.Issue(owned.slots, 3, task, owned.io);
            CHECK(a.status == pc::SlotStatus::Applied && b.status == a.status && SameTicket(a.ticket, b.ticket));
            sequence = a.ticket.sequence;
            const bool fin = task == 1;
            const auto expected = checked.Response(3, sequence, task, fin);
            owned.replies[3].epoch = epoch;
            owned.replies[3].word = pc::EncodeTaskWord(sequence, task, fin);
            const auto actual = plan.Poll(owned.slots, 3, owned.io);
            CHECK(SameReply(expected, actual));
            CHECK(SameCore(*checked.slots.State(3), *owned.slots.State(3)));
        }
        CHECK(pc::GmMasterStop(checked.View(), checked.slots, checked.io) == pc::SlotStatus::Applied);
        CHECK(pc::GmMasterStop(owned.View(), owned.slots, owned.io) == pc::SlotStatus::Applied);
        for (uint32_t core = 0; core < 8; ++core) {
            checked.replies[core].done_epoch = owned.replies[core].done_epoch = epoch;
            CHECK(SameCore(*checked.slots.State(core), *owned.slots.State(core)));
        }
        CHECK(pc::GmMasterWorkersExited(checked.View(), checked.slots, checked.io));
        CHECK(pc::GmMasterWorkersExited(owned.View(), owned.slots, owned.io));
        CHECK(checked.io.publications == owned.io.publications && checked.io.refreshes == owned.io.refreshes);
        CHECK(checked.io.fault == 0 && owned.io.fault == 0);
    }
    return 0;
}

int CheckOwnedPlanLiveGuards() {
    for (uint32_t invalid = 0; invalid < 7; ++invalid) {
        GmFixture f;
        const pc::GmMasterPlan plan(f.View());
        CHECK(plan.Valid());
        CHECK(pc::GmMasterBegin(f.View(), f.slots, 1, f.io) == pc::SlotStatus::Applied);
        CHECK(f.Hello(0).status == pc::SlotStatus::Applied);
        if (invalid == 0) f.control.abort_epoch = 1;
        if (invalid == 1) f.control.stop_epoch = 1;
        if (invalid == 2) f.control.epoch = 2;
        if (invalid == 3) f.commands[0].seed_epoch = 0;
        if (invalid == 4) f.tasks[0].node_id = 99;
        if (invalid == 5) f.nodes[0].kind = static_cast<pc::TaskKind>(99);
        if (invalid == 6) f.io.within_deadline = false;
        const auto before = *f.slots.State(0);
        CHECK(plan.Issue(f.slots, 0, 0, f.io).status == pc::SlotStatus::Invalid);
        CHECK(SameCore(before, *f.slots.State(0)) && f.commands[0].word == 0);
        if (invalid == 6) CHECK(f.control.abort_epoch == 1);
    }
    return 0;
}

int CheckOwnedPlanBadReplies() {
    for (uint32_t invalid = 0; invalid < 5; ++invalid) {
        GmFixture f;
        const pc::GmMasterPlan plan(f.View());
        CHECK(plan.Valid());
        CHECK(pc::GmMasterBegin(f.View(), f.slots, 1, f.io) == pc::SlotStatus::Applied);
        CHECK(f.Hello(0).status == pc::SlotStatus::Applied);
        const auto task = plan.Issue(f.slots, 0, 0, f.io);
        CHECK(task.status == pc::SlotStatus::Applied);
        f.replies[0].word = pc::EncodeTaskWord(task.ticket.sequence, 0);
        if (invalid == 0) f.replies[0].epoch = 2;
        if (invalid == 1) f.replies[0].word = 1;
        if (invalid == 2) f.replies[0].word = pc::EncodeTaskWord(2, 0);
        if (invalid == 3) f.replies[0].word = pc::EncodeTaskWord(1, 4);
        if (invalid == 4) f.replies[0].error = 99;
        const auto before = *f.slots.State(0);
        const auto response = plan.Poll(f.slots, 0, f.io);
        CHECK(response.error != 0 && response.transition.completed_count == 0);
        CHECK(f.control.abort_epoch == 1 && SameCore(before, *f.slots.State(0)));
    }
    return 0;
}
}  // namespace

namespace {
pc::GmMasterReply OwnedResponse(GmFixture &f, const pc::GmMasterPlan &plan,
                               uint32_t core, uint32_t sequence, uint32_t task, bool fin) {
    f.replies[core].epoch = f.slots.Epoch();
    f.replies[core].word = pc::EncodeTaskWord(sequence, task, fin);
    return plan.Poll(f.slots, core, f.io);
}

int CheckOwnedTicketReplay() {
    GmFixture checked, owned;
    const pc::GmMasterPlan plan(owned.View());
    for (uint64_t epoch = 1; epoch <= 3; ++epoch) {
        CHECK(pc::GmMasterBegin(checked.View(), checked.slots, epoch, checked.io) == pc::SlotStatus::Applied);
        CHECK(pc::GmMasterBegin(owned.View(), owned.slots, epoch, owned.io) == pc::SlotStatus::Applied);
        for (uint32_t core = 0; core < 8; ++core) {
            CHECK(checked.Hello(core).status == pc::SlotStatus::Applied);
            owned.replies[core].epoch = epoch;
            owned.replies[core].word = 0;
            owned.replies[core].done_epoch = 0;
            CHECK(plan.Poll(owned.slots, core, owned.io).transition.status == pc::SlotStatus::Applied);
            for (uint32_t step = 0; step < 33; ++step) {
                const uint32_t task = (step + core) % 12;
                const auto a = pc::GmMasterIssue(checked.View(), checked.slots, core, task, checked.io);
                const auto b = plan.Issue(owned.slots, core, task, owned.io);
                CHECK(a.status == pc::SlotStatus::Applied && b.status == a.status);
                CHECK(SameTicket(a.ticket, b.ticket));
                const bool fin = step == 32;
                const auto expected = checked.Response(core, a.ticket.sequence, task, fin);
                const auto actual = OwnedResponse(owned, plan, core, b.ticket.sequence, task, fin);
                CHECK(SameReply(expected, actual));
                CHECK(SameCore(*checked.slots.State(core), *owned.slots.State(core)));
            }
            checked.replies[core].done_epoch = owned.replies[core].done_epoch = epoch;
        }
        CHECK(pc::GmMasterStop(checked.View(), checked.slots, checked.io) == pc::SlotStatus::Applied);
        CHECK(pc::GmMasterStop(owned.View(), owned.slots, owned.io) == pc::SlotStatus::Applied);
        CHECK(pc::GmMasterWorkersExited(checked.View(), checked.slots, checked.io));
        CHECK(pc::GmMasterWorkersExited(owned.View(), owned.slots, owned.io));
    }
    CHECK(owned.io.fault == 0 && checked.io.fault == 0);
    return 0;
}

int CheckOwnedTicketRejectedIssue() {
    GmFixture f;
    const pc::GmMasterPlan plan(f.View());
    CHECK(pc::GmMasterBegin(f.View(), f.slots, 1, f.io) == pc::SlotStatus::Applied);
    CHECK(f.Hello(0).status == pc::SlotStatus::Applied);
    const auto a = plan.Issue(f.slots, 0, 2, f.io);
    CHECK(a.status == pc::SlotStatus::Applied);
    CHECK(plan.Issue(f.slots, 0, 11, f.io).status == pc::SlotStatus::NotConsumed);
    CHECK(OwnedResponse(f, plan, 0, a.ticket.sequence, 2, false).error == 0);
    const auto b = plan.Issue(f.slots, 0, 11, f.io);
    CHECK(b.status == pc::SlotStatus::Applied);
    const auto before = *f.slots.State(0);
    const auto command = f.commands[0].word;
    CHECK(plan.Issue(f.slots, 0, 1, f.io).status == pc::SlotStatus::Full);
    CHECK(plan.Issue(f.slots, 0, 12, f.io).status == pc::SlotStatus::Invalid);
    CHECK(SameCore(before, *f.slots.State(0)) && f.commands[0].word == command);
    const auto both = OwnedResponse(f, plan, 0, b.ticket.sequence, 11, true);
    CHECK(both.error == 0 && both.transition.completed_count == 2);
    CHECK(SameTicket(both.transition.completed[0], a.ticket));
    CHECK(SameTicket(both.transition.completed[1], b.ticket));
    return 0;
}

int CheckOwnedTicketUnownedReply() {
    GmFixture f;
    const pc::GmMasterPlan plan(f.View());
    CHECK(pc::GmMasterBegin(f.View(), f.slots, 1, f.io) == pc::SlotStatus::Applied);
    CHECK(f.Hello(0).status == pc::SlotStatus::Applied);
    // A private plan must not learn a ticket issued by a different owner.
    const auto issued = pc::GmMasterIssue(f.View(), f.slots, 0, 0, f.io);
    CHECK(issued.status == pc::SlotStatus::Applied);
    const auto before = *f.slots.State(0);
    const auto actual = OwnedResponse(f, plan, 0, issued.ticket.sequence, 0, true);
    CHECK(actual.error == static_cast<uint32_t>(pc::GmError::Invalid));
    CHECK(actual.transition.completed_count == 0 && SameCore(before, *f.slots.State(0)));
    CHECK(f.control.abort_epoch == 1);
    return 0;
}

int CheckOwnedTicketSubstitution() {
    for (uint32_t invalid = 0; invalid < 4; ++invalid) {
        GmFixture f;
        // Even equivalent descriptors cannot substitute a different issued ID.
        if (invalid == 0) f.tasks[1] = f.tasks[0];
        const pc::GmMasterPlan plan(f.View());
        CHECK(pc::GmMasterBegin(f.View(), f.slots, 1, f.io) == pc::SlotStatus::Applied);
        CHECK(f.Hello(0).status == pc::SlotStatus::Applied);
        CHECK(f.Hello(1).status == pc::SlotStatus::Applied);
        const auto a = plan.Issue(f.slots, 0, 0, f.io);
        CHECK(a.status == pc::SlotStatus::Applied);
        if (invalid == 1) CHECK(plan.Issue(f.slots, 1, 11, f.io).status == pc::SlotStatus::Applied);
        const auto before = *f.slots.State(0);
        auto sequence = a.ticket.sequence;
        uint32_t task = invalid == 0 ? 1 : 11;
        if (invalid == 2) sequence += 2;
        if (invalid == 3) task = f.control.task_count;
        const auto actual = OwnedResponse(f, plan, 0, sequence, task, true);
        CHECK(actual.error == static_cast<uint32_t>(pc::GmError::Invalid));
        CHECK(actual.transition.completed_count == 0 && SameCore(before, *f.slots.State(0)));
        CHECK(f.control.abort_epoch == 1);
    }
    return 0;
}
}  // namespace

extern "C" int CheckGmOwnedTicket(unsigned test) {
    switch (test) {
        case 0: return CheckOwnedTicketReplay();
        case 1: return CheckOwnedTicketRejectedIssue();
        case 2: return CheckOwnedTicketUnownedReply();
        case 3: return CheckOwnedTicketSubstitution();
        default: return __LINE__;
    }
}

extern "C" int CheckGmOwnedPlan(unsigned test) {
    switch (test) {
        case 0: return CheckOwnedPlanGeometry();
        case 1: return CheckOwnedPlanEquivalentReplay();
        case 2: return CheckOwnedPlanLiveGuards();
        case 3: return CheckOwnedPlanBadReplies();
        default: return __LINE__;
    }
}

extern "C" int CheckGmTaskMaster(unsigned test) {
    switch (test) {
        case 0: return CheckGmWord();
        case 1: return CheckGmBegin();
        case 2: return CheckGmCoalesced();
        case 3: return CheckGmReplay();
        case 4: return CheckGmBadReplies();
        case 5: return CheckGmBadDescriptors();
        case 6: return CheckGmGeometry();
        case 7: return CheckGmTimeoutAndStaleError();
        default: return __LINE__;
    }
}

namespace {
template <typename Slots = pc::CoreTaskSlots>
struct TypedDagFixture {
    std::vector<DependencyTask> plan;
    std::vector<uint32_t> edges;
    std::vector<pc::NodeDescriptor> nodes;
    std::vector<Block> memory;
    pc::GmDagHeader *header;
    bool prepared;

    TypedDagFixture(std::vector<DependencyTask> tasks, std::vector<uint32_t> fanout)
        : plan(std::move(tasks)), edges(std::move(fanout)), nodes(plan.size()), header(nullptr) {
        uint32_t parts = 0;
        for (uint32_t node = 0; node < plan.size(); ++node) {
            nodes[node].arguments = 8 * uint64_t(node + 1);
            nodes[node].function = node % 2;
            nodes[node].logical_count = plan[node].block_count;
            nodes[node].kind = node % 2 ? pc::TaskKind::Aic : pc::TaskKind::Aiv;
            parts += plan[node].block_count;
        }
        const pc::GmDagLayout layout(plan.size(), edges.size(), parts, 8);
        memory.resize(layout.bytes / 128);
        header = reinterpret_cast<pc::GmDagHeader *>(memory.data());
        prepared = pc::PrepareGmDag(header, layout.bytes, reinterpret_cast<uint64_t>(header),
            plan.data(), nodes.data(), plan.size(), edges.data(), edges.size(), parts, 8, 2, 100000, 1000000, Slots::kWireVersion);
    }
    pc::GmDagTypedView<Slots> View() {
        return pc::BindGmDag<Slots>(header, pc::GmDagLayout(header->node_count, header->edge_count,
            header->part_count, header->core_count));
    }
};

using DagFixture = TypedDagFixture<pc::CoreTaskSlots>;

// Protocol endpoints only. The dispatcher, DAG validation/queues, per-core
// lifecycle and completion aggregation all execute their actual production code.
template <typename Slots>
struct DagIO {
    struct Worker {
        uint64_t epoch = 0, raw = 0;
        uint32_t sequence = 0, delay = 0;
        bool busy = false;
    };
    TypedDagFixture<Slots> &fixture;
    std::array<Worker, 8> workers{};
    std::vector<std::vector<uint32_t>> parents;
    std::vector<uint32_t> fin_masks;
    uint64_t oracle_epoch = 0, persisted_epoch = 0;
    uint32_t polls = 0, limit = 500000, fault = 0, observed_gated = 0;
    bool stall = false, delay_parent = true, logical_remapped = false;
    bool batch_active = false, batch_result = false;
    uint32_t batch_starts = 0, batch_ends = 0, batch_polls = 0;
    std::array<pc::GmCommand, 8> published_commands{};
    bool issue_batch_active = false, issue_batch_result = false;
    bool instant_parent = false;
    uint32_t first_issue_reply_batch = 0;
    bool contiguous_second_wave = false;
    uint32_t issue_mask = 0, issue_starts = 0, issue_ends = 0, issue_polls = 0;

    void BeginIssueBatch(pc::GmCommand *, uint32_t count) {
        if (batch_active || issue_batch_active || count != 8 || issue_mask) fault = __LINE__;
        issue_batch_result = Poll();
        issue_batch_active = true;
        if (issue_starts == 0) first_issue_reply_batch = batch_starts;
        if (issue_starts == 1) contiguous_second_wave = batch_starts == first_issue_reply_batch;
        ++issue_starts;
    }
    void EndIssueBatch() {
        if (!issue_batch_active) fault = __LINE__;
        const auto view = fixture.View();
        for (uint32_t core = 0; core < 8; ++core)
            if (issue_mask & (uint32_t{1} << core)) published_commands[core] = view.commands[core];
        if (instant_parent) {
            for (uint32_t core = 0; core < 8; ++core) {
                if (!(issue_mask & (uint32_t{1} << core))) continue;
                const uint64_t raw = published_commands[core].word;
                const auto token = pc::DecodeTaskWord(raw);
                const auto part = view.parts[token.logical_task_id];
                if (part.node_id != 0) continue;
                auto &worker = workers[core];
                if (worker.busy || token.sequence != worker.sequence + 1 ||
                    view.gates[0].epoch != view.control->epoch) fault = __LINE__;
                worker.sequence = token.sequence;
                worker.raw = raw;
                worker.busy = false;
                fin_masks[0] |= uint32_t{1} << part.logical_index;
                view.replies[core].word = raw | pc::kGmFinBit;
            }
        }
        issue_mask = 0;
        issue_batch_active = false;
        ++issue_ends;
    }

    void BeginPollBatch(pc::GmReply *, uint32_t count) {
        if (batch_active || issue_batch_active || count != 8) fault = __LINE__;
        batch_result = Poll();
        batch_active = true;
        ++batch_starts;
    }
    void EndPollBatch() {
        if (!batch_active) fault = __LINE__;
        batch_active = false;
        ++batch_ends;
    }

    explicit DagIO(TypedDagFixture<Slots> &f) : fixture(f), parents(f.plan.size()), fin_masks(f.plan.size()) {
        for (uint32_t node = 0; node < f.plan.size(); ++node)
            for (uint32_t edge = 0; edge < f.plan[node].fanout_count; ++edge)
                parents[f.edges[f.plan[node].fanout_begin + edge]].push_back(node);
    }
    template <typename T> void Refresh(T *, uint32_t = 1) {}
    void RefreshRange(const void *, uint64_t) {}
    void PublishRange(const void *, uint64_t) {}
    template <typename T> void Publish(T *line) {
        const auto view = fixture.View();
        if constexpr (std::is_same_v<T, pc::GmCommand>) {
            const auto core = static_cast<uint32_t>(line - view.commands);
            if (core >= 8) { fault = __LINE__; return; }
            if (issue_batch_active) issue_mask |= uint32_t{1} << core;
            else published_commands[core] = *line;
        }
        if (reinterpret_cast<uint64_t>(line) == reinterpret_cast<uint64_t>(view.persistent))
            persisted_epoch = view.persistent->slots.Epoch();
        if (reinterpret_cast<uint64_t>(line) == reinterpret_cast<uint64_t>(fixture.header) &&
            fixture.header->status == static_cast<uint32_t>(pc::GmDagStatus::Complete) &&
            persisted_epoch != view.control->epoch) fault = __LINE__;
    }
    bool Poll() {
        if (batch_active) { ++batch_polls; return batch_result; }
        if (issue_batch_active) { ++issue_polls; return issue_batch_result; }
        if (++polls >= limit) return false;
        if (stall) return true;
        auto view = fixture.View();
        const uint64_t epoch = view.control->epoch;
        if (epoch == 0) return true;
        if (oracle_epoch != epoch) {
            oracle_epoch = epoch;
            std::fill(fin_masks.begin(), fin_masks.end(), 0);
        }
        for (uint32_t core = 0; core < 8; ++core) {
            auto &worker = workers[core];
            auto &reply = view.replies[core];
            if (worker.epoch != epoch) {
                worker = {};
                worker.epoch = epoch;
                worker.sequence = published_commands[core].seed_sequence;
                reply.word = 0;
                reply.epoch = epoch;
                reply.done_epoch = 0;
                reply.error = 0;
                continue;
            }
            if (view.control->abort_epoch == epoch) {
                reply.error = static_cast<uint32_t>(pc::GmError::Aborted);
                reply.done_epoch = epoch;
                continue;
            }
            if (worker.busy) {
                const auto token = pc::DecodeTaskWord(worker.raw);
                const auto part = view.parts[token.logical_task_id];
                const auto &node = view.nodes[part.node_id];
                if (view.gates[part.node_id].epoch != epoch) {
                    ++observed_gated;
                    continue;
                }
                if (worker.delay) { --worker.delay; continue; }
                for (uint32_t parent : parents[part.node_id])
                    if (fin_masks[parent] != (uint32_t{1} << view.nodes[parent].logical_count) - 1)
                        fault = __LINE__;
                const uint32_t bit = uint32_t{1} << part.logical_index;
                if (fin_masks[part.node_id] & bit) fault = __LINE__;
                fin_masks[part.node_id] |= bit;
                if (part.logical_index != core) logical_remapped = true;
                if (part.logical_index >= node.logical_count) fault = __LINE__;
                reply.word = worker.raw | pc::kGmFinBit;
                worker.busy = false;
            }
            if (view.control->stop_epoch == epoch) {
                reply.done_epoch = epoch;
                continue;
            }
            const uint64_t raw = Slots::kPendingNeedsAck ? published_commands[core].word :
                published_commands[core].leased_words[(uint64_t{worker.sequence} + 1) % 2];
            const auto token = pc::DecodeTaskWord(raw);
            if (raw == 0 || token.sequence <= worker.sequence) continue;
            if (token.fin || token.sequence != worker.sequence + 1 ||
                token.logical_task_id >= fixture.header->part_count) { fault = __LINE__; continue; }
            const auto part = view.parts[token.logical_task_id];
            worker.sequence = token.sequence;
            worker.raw = raw;
            worker.busy = true;
            worker.delay = delay_parent && part.node_id == 0 &&
                part.logical_index + 1 == view.nodes[0].logical_count ? 200 : 1;
            if constexpr (Slots::kPendingNeedsAck)
                reply.word = raw;  // Legacy ACK may overwrite FIN; V2 publishes FIN only.
        }
        return true;
    }
};

template <typename Slots>
DagIO(TypedDagFixture<Slots> &) -> DagIO<Slots>;

DagFixture DagChain(uint32_t count) {
    std::vector<DependencyTask> plan(count);
    std::vector<uint32_t> edges;
    for (uint32_t node = 0; node < count; ++node) {
        plan[node] = {uint32_t(edges.size()), uint32_t(node + 1 < count), uint32_t(node != 0), 8, 1, 0};
        if (node + 1 < count) edges.push_back(node + 1);
    }
    return DagFixture(std::move(plan), std::move(edges));
}

// Observe real reply reads and gate publications, not a second scheduler model.
template <typename Slots>
struct PromptGateIO : DagIO<Slots> {
    using Base = DagIO<Slots>;
    using Base::Base;
    uint32_t expected_core = 0, reads_in_batch = 0, closed_batch_reads = 0;
    uint32_t gate_read_count = 0, gate_publications = 0;
    bool inject_unread_error = false;
    std::array<uint32_t, 8> reply_reads{};

    void BeginPollBatch(pc::GmReply *replies, uint32_t count) {
        reads_in_batch = 0;
        Base::BeginPollBatch(replies, count);
    }
    void EndPollBatch() {
        closed_batch_reads = reads_in_batch;
        Base::EndPollBatch();
    }
    template <typename T> void Refresh(T *line, uint32_t count = 1) {
        if constexpr (std::is_same_v<T, pc::GmReply>) {
            if (this->batch_active && count == 1) {
                const uint32_t core = static_cast<uint32_t>(line - this->fixture.View().replies);
                if (core != expected_core || core >= 8) this->fault = __LINE__;
                expected_core = (core + 1) % 8;
                ++reads_in_batch;
                ++reply_reads[core];
            }
        }
        Base::Refresh(line, count);
    }
    template <typename T> void Publish(T *line) {
        if constexpr (std::is_same_v<T, pc::GmDagGate>) {
            if (this->batch_active || this->issue_batch_active) this->fault = __LINE__;
            const uint32_t node = static_cast<uint32_t>(line - this->fixture.View().gates);
            if (node == 1) {
                ++gate_publications;
                gate_read_count = closed_batch_reads;
                if (inject_unread_error) this->fixture.View().replies[7].error = 123;
            }
        }
        Base::Publish(line);
    }
};

template <typename Slots>
int CheckDagPromptGate(unsigned test) {
    const uint32_t parent_blocks = test == 1 ? 4 : 1;
    TypedDagFixture<Slots> f({{0, 1, 0, parent_blocks, 1, 0}, {1, 0, 1, 8, 1, 0}}, {1});
    CHECK(f.prepared);
    PromptGateIO<Slots> io(f);
    io.delay_parent = false;
    io.inject_unread_error = test == 2;
    const auto status = pc::DispatchGmDag(f.header, io);
    CHECK(io.fault == 0 && io.gate_publications == 1);
    CHECK(io.gate_read_count == parent_blocks);  // No scan-tail delay before the gate.
    CHECK(!io.batch_active && io.batch_starts == io.batch_ends);
    for (uint32_t reads : io.reply_reads) CHECK(reads >= 1);
    if (test == 2) {
        CHECK(status == pc::GmDagStatus::WorkerError);
        CHECK(f.View().control->abort_epoch == 1 && f.header->done_epoch == 0);
    } else {
        CHECK(status == pc::GmDagStatus::Complete && f.header->done_epoch == 1);
        CHECK(io.closed_batch_reads == 8);  // Final completion retains a full error-check scan.
        CHECK(f.header->completed_nodes == 2 && f.header->completed_parts == parent_blocks + 8);
    }
    return 0;
}

int CheckDag817() {
    auto f = DagChain(817);
    CHECK(f.prepared);
    DagIO io(f);
    CHECK(pc::DispatchGmDag(f.header, io) == pc::GmDagStatus::Complete);
    CHECK(io.fault == 0 && f.header->completed_nodes == 817 && f.header->completed_parts == 817 * 8);
    CHECK(f.header->early_parts > 0 && io.observed_gated > 0);
    CHECK(f.header->done_epoch == 1 && io.persisted_epoch == 1);
    return 0;
}

int CheckDagMixed() {
    DagFixture f({{0, 1, 1, 4, 1, 0}, {1, 1, 1, 8, 1, 0},
                  {2, 0, 2, 3, 0, 0}, {2, 2, 0, 5, 1, 0}}, {2, 2, 0, 1});
    CHECK(f.prepared);
    DagIO io(f);
    CHECK(pc::DispatchGmDag(f.header, io) == pc::GmDagStatus::Complete);
    CHECK(f.header->completed_nodes == 4 && f.header->completed_parts == 20);
    CHECK(io.fault == 0 && io.logical_remapped);
    for (uint32_t node = 0; node < f.nodes.size(); ++node)
        CHECK(io.fin_masks[node] == (uint32_t{1} << f.nodes[node].logical_count) - 1);
    return 0;
}

int CheckDagReplay() {
    auto f = DagChain(9);
    CHECK(f.prepared);
    DagIO io(f);
    std::array<uint32_t, 8> seeds{};
    for (uint64_t epoch = 1; epoch <= 3; ++epoch) {
        CHECK(pc::DispatchGmDag(f.header, io) == pc::GmDagStatus::Complete);
        const auto view = f.View();
        CHECK(view.control->epoch == epoch && f.header->done_epoch == epoch);
        for (uint32_t core = 0; core < 8; ++core) {
            CHECK(view.commands[core].seed_sequence == seeds[core]);
            seeds[core] = view.persistent->slots.State(core)->last_issued;
            CHECK(view.replies[core].done_epoch == epoch && view.replies[core].error == 0);
        }
        CHECK(f.header->completed_parts == 72 && io.fault == 0);
    }
    return 0;
}

int CheckDagInvalid() {
    for (uint32_t kind = 0; kind < 5; ++kind) {
        auto f = DagChain(3);
        CHECK(f.prepared);
        auto view = f.View();
        if (kind == 0) view.dependencies[1].wait_count = 2;
        if (kind == 1) view.parts[1].logical_index = 0;
        if (kind == 2) view.nodes[0].logical_count = 4;
        if (kind == 3) view.dependencies[0].predicated = 1;
        if (kind == 4) view.control->tasks_address += 8;
        DagIO io(f);
        CHECK(pc::DispatchGmDag(f.header, io) == pc::GmDagStatus::InvalidPlan);
        CHECK(view.control->epoch == 0 && view.control->abort_epoch == 0);
        CHECK(f.header->done_epoch == 0 && f.header->completed_parts == 0);
    }
    return 0;
}

int CheckDagQuiescence() {
    auto f = DagChain(2);
    CHECK(f.prepared);
    DagIO io(f);
    CHECK(pc::DispatchGmDag(f.header, io) == pc::GmDagStatus::Complete);
    auto view = f.View();
    const auto before = *view.persistent->slots.State(0);
    const auto progress = view.progress[0];
    view.replies[7].done_epoch = 0;
    CHECK(pc::DispatchGmDag(f.header, io) == pc::GmDagStatus::WorkerError);
    CHECK(view.control->epoch == 1 && view.control->abort_epoch == 0);
    CHECK(SameCore(before, *view.persistent->slots.State(0)));
    CHECK(view.progress[0].issued == progress.issued &&
          view.progress[0].completed_mask == progress.completed_mask);
    return 0;
}

int CheckDagPollBatch() {
    auto f = DagChain(817);
    CHECK(f.prepared);
    DagIO io(f);
    CHECK(pc::DispatchGmDag(f.header, io) == pc::GmDagStatus::Complete);
    CHECK(io.fault == 0 && !io.batch_active && io.batch_starts > 0);
    CHECK(io.batch_starts == io.batch_ends);
    CHECK(io.batch_polls >= io.batch_starts && io.batch_polls <= 8 * io.batch_starts);
    CHECK(f.header->completed_parts == 817 * 8 && f.header->done_epoch == 1);
    auto timeout = DagChain(2);
    CHECK(timeout.prepared);
    DagIO expired(timeout);
    expired.stall = true;
    expired.limit = 100;
    CHECK(pc::DispatchGmDag(timeout.header, expired) == pc::GmDagStatus::Timeout);
    CHECK(expired.fault == 0 && !expired.batch_active && expired.batch_starts == expired.batch_ends);
    CHECK(timeout.View().control->abort_epoch == 1 && timeout.header->done_epoch == 0);
    return 0;
}

int CheckDagIssueBatch() {
    auto f = DagChain(817);
    CHECK(f.prepared);
    DagIO io(f);
    CHECK(pc::DispatchGmDag(f.header, io) == pc::GmDagStatus::Complete);
    CHECK(io.fault == 0 && !io.issue_batch_active && io.issue_mask == 0);
    CHECK(io.issue_starts > 0 && io.issue_starts == io.issue_ends);
    CHECK(io.issue_polls == 817 * 8 && f.header->completed_parts == 817 * 8);
    CHECK(io.batch_starts == io.batch_ends && f.header->done_epoch == 1);
    return 0;
}

int CheckDagIssueEarlyReady() {
    DagFixture f({{0, 1, 0, 4, 1, 0}, {1, 0, 1, 8, 1, 0}}, {1});
    CHECK(f.prepared);
    DagIO io(f);
    io.instant_parent = true;
    io.delay_parent = false;
    CHECK(pc::DispatchGmDag(f.header, io) == pc::GmDagStatus::Complete);
    CHECK(io.fault == 0 && f.header->completed_nodes == 2 && f.header->completed_parts == 12);
    CHECK(f.header->early_parts > 0 && f.header->early_parts <= 8);
    CHECK(!io.issue_batch_active && io.issue_starts == io.issue_ends);
    return 0;
}

int CheckDagTimeout() {
    auto f = DagChain(2);
    CHECK(f.prepared);
    DagIO io(f);
    io.stall = true;
    io.limit = 100;
    CHECK(pc::DispatchGmDag(f.header, io) == pc::GmDagStatus::Timeout);
    CHECK(f.View().control->abort_epoch == 1 && f.header->done_epoch == 0);
    CHECK(f.header->completed_nodes == 0 && io.fault == 0);
    return 0;
}
}  // namespace

extern "C" int CheckGmDag(unsigned test) {
    switch (test) {
        case 0: return CheckDag817();
        case 1: return CheckDagMixed();
        case 2: return CheckDagReplay();
        case 3: return CheckDagInvalid();
        case 4: return CheckDagQuiescence();
        case 5: return CheckDagTimeout();
        case 6: return CheckDagPollBatch();
        case 7: return CheckDagIssueBatch();
        case 8: return CheckDagIssueEarlyReady();
        default: return __LINE__;
    }
}

extern "C" int CheckGmDagKernelResult(unsigned test) {
    if (test > 4) return __LINE__;
    auto f = DagChain(3);
    CHECK(f.prepared);
    DagIO io(f);
    auto view = f.View();
    if (test == 1) view.control->tasks_address += 8;
    if (test == 2) { io.stall = true; io.limit = 100; }
    if (test == 3) {
        CHECK(pc::DispatchGmDag(f.header, io) == pc::GmDagStatus::Complete);
        view.replies[7].done_epoch = 0;
    }
    auto *input = test == 4 ? nullptr : f.header;
    unsigned reports = 0;
    auto reported = pc::GmDagStatus::Idle;
    pc::GmDagHeader *reported_header = nullptr;
    const auto result = pc::RunGmDagKernel(input, io,
        [&](pc::GmDagStatus status, pc::GmDagHeader *header) {
            ++reports;
            reported = status;
            reported_header = header;
        });
    if (test == 0) {
        CHECK(result == 0 && reports == 0 && io.fault == 0);
        CHECK(f.header->done_epoch == 1 && f.header->completed_parts == 24);
    } else {
        CHECK(result != 0 && reports == 1 && reported_header == input);
        const auto expected = test == 2 ? pc::GmDagStatus::Timeout :
            test == 3 ? pc::GmDagStatus::WorkerError : pc::GmDagStatus::InvalidPlan;
        CHECK(reported == expected);
        if (test == 2) CHECK(view.control->abort_epoch == 1 && f.header->done_epoch == 0);
        if (test == 3) CHECK(view.control->epoch == 1 && f.header->done_epoch == 1);
    }
    return 0;
}

extern "C" int CheckGmPollFailureLatch(unsigned test) {
    if (test > 2) return __LINE__;
    GmFixture f;
    CHECK(pc::GmMasterBegin(f.View(), f.slots, 1, f.io) == pc::SlotStatus::Applied);
    constexpr uint32_t core = 2;
    f.replies[core].epoch = 1;
    if (test == 0) f.replies[core].word = pc::kGmFinBit;
    if (test == 1) f.replies[core].error = static_cast<uint32_t>(pc::GmError::Invalid);
    if (test == 2) f.control.epoch = 2;
    const auto publications = f.io.publications;
    const auto response = pc::GmMasterPoll(f.View(), f.slots, core, f.io);
    const auto reason = test == 0 ? pc::detail::GmPollFailure::ZeroSequence :
        test == 1 ? pc::detail::GmPollFailure::WorkerError : pc::detail::GmPollFailure::OwnerEpoch;
    CHECK(f.control.padding[0] == 1);
    const uint64_t event = uint64_t{core} | (uint64_t{static_cast<uint32_t>(reason)} << 8) |
        (uint64_t{static_cast<uint32_t>(pc::GmError::Invalid)} << 32);
    CHECK(f.control.padding[1] == event);
    CHECK(f.control.padding[2] == (test == 0 ? pc::kGmFinBit : 0));
    CHECK(f.control.padding[3] == (test == 2 ? 0U : 1U));
    CHECK(f.control.padding[4] == (test == 2 ? 2U : 1U));
    CHECK(f.control.padding[5] == (test == 1 ? static_cast<uint32_t>(pc::GmError::Invalid) : 0U));
    if (test == 2) {
        CHECK(response.error == 0 && response.transition.status == pc::SlotStatus::Invalid);
        CHECK(f.control.abort_epoch == 0 && f.io.publications == publications);
    } else {
        CHECK(response.error == static_cast<uint32_t>(pc::GmError::Invalid));
        CHECK(f.control.abort_epoch == 1);
    }
    f.replies[core].word = 0;
    f.replies[core].error = static_cast<uint32_t>(pc::GmError::Aborted);
    (void)pc::GmMasterPoll(f.View(), f.slots, core, f.io);
    CHECK(f.control.padding[1] == event);
    CHECK(f.control.padding[2] == (test == 0 ? pc::kGmFinBit : 0));
    CHECK(f.io.fault == 0);
    return 0;
}

extern "C" int CheckGmHelloPhase(unsigned test) {
    if (test > 5) return __LINE__;
    GmFixture f;
    CHECK(pc::GmMasterBegin(f.View(), f.slots, 1, f.io) == pc::SlotStatus::Applied);
    pc::GmMasterPlan plan(f.View());
    CHECK(plan.Valid());
    constexpr uint32_t core = 3;
    f.replies[core].epoch = 1;
    if (test == 0) {
        for (const uint64_t raw : {pc::kGmFinBit, pc::EncodeTaskWord(7, 1, true),
                                  pc::EncodeTaskWord(UINT32_MAX, 11)}) {
            f.replies[core].word = raw;
            const auto response = plan.PollHello(f.slots, core, f.io);
            CHECK(response.error == 0 && response.transition.status == pc::SlotStatus::Ignored);
            CHECK(response.transition.completed_count == 0 && f.control.abort_epoch == 0);
            CHECK(!f.slots.State(core)->ready);
            CHECK(plan.Issue(f.slots, core, 0, f.io).status == pc::SlotStatus::NotReady);
            CHECK(f.commands[core].word == 0 && f.slots.State(core)->last_issued == 0);
        }
        f.replies[core].word = 0;
        const auto hello = plan.PollHello(f.slots, core, f.io);
        CHECK(hello.error == 0 && hello.transition.status == pc::SlotStatus::Applied);
        CHECK(plan.Issue(f.slots, core, 0, f.io).status == pc::SlotStatus::Applied);
        return 0;
    }
    if (test == 1 || test == 5) {
        CHECK(plan.PollHello(f.slots, core, f.io).transition.status == pc::SlotStatus::Applied);
        CHECK(plan.Issue(f.slots, core, 0, f.io).status == pc::SlotStatus::Applied);
    }
    if (test == 2) f.replies[core].error = static_cast<uint32_t>(pc::GmError::Invalid);
    if (test == 3) f.replies[core].epoch = 2;
    if (test == 4) {
        f.replies[core].word = pc::kGmFinBit;
        CHECK(plan.PollHello(f.slots, core, f.io).transition.status == pc::SlotStatus::Ignored);
        f.io.within_deadline = false;
    }
    if (test == 5) f.replies[core].word = pc::kGmFinBit;
    const auto response = test == 5 ? plan.Poll(f.slots, core, f.io) :
        plan.PollHello(f.slots, core, f.io);
    const auto expected = test == 4 ? pc::GmError::Timeout : pc::GmError::Invalid;
    CHECK(response.error == static_cast<uint32_t>(expected));
    CHECK(f.control.abort_epoch == 1 && response.transition.completed_count == 0);
    CHECK(f.io.fault == 0);
    return 0;
}


namespace {
int CheckLeaseCreditAndReuse() {
    GmFixture f;
    f.control.version = pc::kGmLeasedVersion;
    pc::CoreTaskLeases slots;
    const pc::GmMasterPlan plan(f.View());
    CHECK(plan.Valid());
    CHECK(pc::GmMasterBegin(f.View(), slots, 1, f.io) == pc::SlotStatus::Applied);
    for (uint32_t core = 0; core < 8; ++core) {
        f.replies[core].epoch = 1;
        CHECK(plan.PollHello(slots, core, f.io).transition.status == pc::SlotStatus::Applied);
    }
    const auto a = plan.Issue(slots, 0, 2, f.io);
    const auto b = plan.Issue(slots, 0, 11, f.io);  // No ACK/read from the worker.
    CHECK(a.status == pc::SlotStatus::Applied && b.status == pc::SlotStatus::Applied);
    CHECK(!slots.State(0)->running_consumed && slots.State(0)->last_completed == 0);
    CHECK(f.commands[0].word == 0);
    CHECK(f.commands[0].leased_words[1] == pc::EncodeTaskWord(a.ticket.sequence, 2));
    CHECK(f.commands[0].leased_words[0] == pc::EncodeTaskWord(b.ticket.sequence, 11));
    const auto before = *slots.State(0);
    CHECK(plan.Issue(slots, 0, 1, f.io).status == pc::SlotStatus::Full);
    CHECK(SameCore(before, *slots.State(0)));
    CHECK(plan.Poll(slots, 0, f.io).transition.status == pc::SlotStatus::Ignored);
    CHECK(SameCore(before, *slots.State(0)));  // HELLO is no completion.
    CHECK(pc::GmMasterStop(f.View(), slots, f.io) == pc::SlotStatus::Busy);
    f.replies[0].word = pc::EncodeTaskWord(a.ticket.sequence, 2, true);
    auto result = plan.Poll(slots, 0, f.io);
    CHECK(result.error == 0 && result.transition.completed_count == 1);
    CHECK(SameTicket(result.transition.completed[0], a.ticket));
    const auto c = plan.Issue(slots, 0, 1, f.io);
    CHECK(c.status == pc::SlotStatus::Applied && c.ticket.sequence == 3);
    CHECK(f.commands[0].leased_words[0] == pc::EncodeTaskWord(b.ticket.sequence, 11));
    CHECK(f.commands[0].leased_words[1] == pc::EncodeTaskWord(c.ticket.sequence, 1));
    f.replies[0].word = pc::EncodeTaskWord(c.ticket.sequence, 1, true);
    result = plan.Poll(slots, 0, f.io);
    CHECK(result.error == 0 && result.transition.completed_count == 2);
    CHECK(SameTicket(result.transition.completed[0], b.ticket));
    CHECK(SameTicket(result.transition.completed[1], c.ticket));
    CHECK(slots.State(0)->last_completed == 3 && f.io.fault == 0);
    CHECK(pc::GmMasterStop(f.View(), slots, f.io) == pc::SlotStatus::Applied);
    return 0;
}

int CheckLeaseInvalidReply(uint32_t fault) {
    GmFixture f;
    f.control.version = 2;
    pc::CoreTaskLeases slots;
    const pc::GmMasterPlan plan(f.View());
    CHECK(pc::GmMasterBegin(f.View(), slots, 3, f.io) == pc::SlotStatus::Applied);
    f.replies[0].epoch = 3;
    CHECK(plan.PollHello(slots, 0, f.io).transition.status == pc::SlotStatus::Applied);
    CHECK(plan.Issue(slots, 0, 2, f.io).status == pc::SlotStatus::Applied);
    CHECK(plan.Issue(slots, 0, 11, f.io).status == pc::SlotStatus::Applied);
    f.replies[0].word = pc::EncodeTaskWord(2, 11, true);
    if (fault == 0) f.replies[0].word = pc::EncodeTaskWord(1, 2);  // ACK forbidden.
    if (fault == 1) f.replies[0].word = pc::EncodeTaskWord(2, 1, true);  // Wrong ID.
    if (fault == 2) f.replies[0].word = pc::EncodeTaskWord(3, 11, true);
    if (fault == 3) f.replies[0].epoch = 4;
    if (fault == 4) f.replies[0].error = 77;
    const auto before = *slots.State(0);
    const auto result = plan.Poll(slots, 0, f.io);
    CHECK(result.error != 0 && result.transition.completed_count == 0);
    CHECK(SameCore(before, *slots.State(0)) && f.control.abort_epoch == 3);
    CHECK(f.commands[0].leased_words[0] == pc::EncodeTaskWord(2, 11));
    CHECK(f.commands[0].leased_words[1] == pc::EncodeTaskWord(1, 2));
    CHECK(f.io.fault == 0);
    return 0;
}

int CheckLeaseReplay() {
    GmFixture f;
    f.control.version = 2;
    pc::CoreTaskLeases slots;
    const pc::GmMasterPlan plan(f.View());
    for (uint64_t epoch = 1; epoch <= 9; ++epoch) {
        CHECK(pc::GmMasterBegin(f.View(), slots, epoch, f.io) == pc::SlotStatus::Applied);
        for (uint32_t core = 0; core < 8; ++core) {
            CHECK(f.commands[core].seed_sequence == 2 * (epoch - 1));
            CHECK(!f.commands[core].leased_words[0] && !f.commands[core].leased_words[1]);
            CHECK(plan.PollHello(slots, core, f.io).transition.status == pc::SlotStatus::Ignored);
            f.replies[core].epoch = epoch;
            f.replies[core].word = 0;
            f.replies[core].done_epoch = 0;
            CHECK(plan.PollHello(slots, core, f.io).transition.status == pc::SlotStatus::Applied);
            const auto a = plan.Issue(slots, core, core, f.io);
            const auto b = plan.Issue(slots, core, core + 4, f.io);
            CHECK(a.status == pc::SlotStatus::Applied && b.status == pc::SlotStatus::Applied);
            const auto before = *slots.State(core);
            auto result = slots.Observe(core, {epoch - 1, b.ticket.sequence, pc::ResponseKind::Fin});
            CHECK(result.status == pc::SlotStatus::Ignored && SameCore(before, *slots.State(core)));
            f.replies[core].word = pc::EncodeTaskWord(b.ticket.sequence, core + 4, true);
            result = plan.Poll(slots, core, f.io).transition;
            CHECK(result.completed_count == 2);
            CHECK(SameTicket(result.completed[0], a.ticket) && SameTicket(result.completed[1], b.ticket));
            CHECK(plan.Poll(slots, core, f.io).transition.status == pc::SlotStatus::Ignored);
            f.replies[core].done_epoch = epoch;
        }
        CHECK(pc::GmMasterStop(f.View(), slots, f.io) == pc::SlotStatus::Applied);
        CHECK(pc::GmMasterWorkersExited(f.View(), slots, f.io));
    }
    CHECK(f.io.fault == 0);
    return 0;
}

int CheckLeaseVersionIsolation() {
    GmFixture f;
    pc::CoreTaskLeases leases;
    CHECK(pc::GmMasterBegin(f.View(), leases, 1, f.io) == pc::SlotStatus::Invalid);
    CHECK(leases.Epoch() == 0 && f.control.epoch == 0 && f.io.publications == 0);
    f.control.version = 2;
    CHECK(pc::GmMasterBegin(f.View(), f.slots, 1, f.io) == pc::SlotStatus::Invalid);
    CHECK(f.slots.Epoch() == 0 && f.control.epoch == 0 && f.io.publications == 0);
    f.control.version = 99;
    CHECK(pc::GmMasterBegin(f.View(), leases, 1, f.io) == pc::SlotStatus::Invalid);
    return 0;
}

int CheckLeaseDag(uint32_t variant) {
    const uint32_t count = variant == 0 ? 817 : 17;
    std::vector<DependencyTask> tasks(count);
    std::vector<uint32_t> edges;
    for (uint32_t node = 0; node < count; ++node) {
        tasks[node] = {uint32_t(edges.size()), uint32_t(node + 1 < count), uint32_t(node != 0),
                       variant == 1 ? (node % 8 + 1) : 8, 1, 0};
        if (node + 1 < count) edges.push_back(node + 1);
    }
    TypedDagFixture<pc::CoreTaskLeases> f(std::move(tasks), std::move(edges));
    CHECK(f.prepared && f.header->version == 2 && f.View().control->version == 2);
    DagIO io(f);
    for (uint64_t epoch = 1; epoch <= (variant == 2 ? 7U : 1U); ++epoch) {
        CHECK(pc::DispatchGmDag(f.header, io) == pc::GmDagStatus::Complete);
        CHECK(f.header->completed_nodes == count && f.header->done_epoch == epoch);
        CHECK(f.header->completed_parts == f.header->part_count);
        CHECK(f.header->early_parts > 0 && io.observed_gated > 0);
        if (variant == 0) CHECK(io.contiguous_second_wave);
        CHECK(io.fault == 0 && f.View().control->abort_epoch == 0);
        for (uint32_t node = 0; node < count; ++node)
            CHECK(io.fin_masks[node] == (uint32_t{1} << f.nodes[node].logical_count) - 1);
    }
    return 0;
}
}  // namespace

extern "C" int CheckGmLeasedCommands(unsigned test) {
    if (test == 0) return CheckLeaseCreditAndReuse();
    if (test >= 1 && test <= 5) return CheckLeaseInvalidReply(test - 1);
    if (test == 6) return CheckLeaseReplay();
    if (test == 7) return CheckLeaseVersionIsolation();
    if (test >= 8 && test <= 10) return CheckLeaseDag(test - 8);
    return __LINE__;
}

extern "C" int CheckGmDagPromptGate(unsigned test, unsigned version) {
    if (test > 2) return __LINE__;
    if (version == 1) return CheckDagPromptGate<pc::CoreTaskSlots>(test);
    if (version == 2) return CheckDagPromptGate<pc::CoreTaskLeases>(test);
    return __LINE__;
}
