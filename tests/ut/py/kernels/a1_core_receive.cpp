/* Copyright (c) PyPTO Contributors.
 * SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
 */
#include <vector>
#include "core_task_dag_entry.h"

namespace pc = simpler::a1::per_core;
namespace {
struct alignas(128) Block { uint8_t data[128]; };
pc::GmControl *active_control = nullptr;
pc::GmCommand *active_command = nullptr;
uint32_t control_reads = 0;
uint32_t injection = 0;
bool injected = false;
}

// Mutate the control after the receive loop's first check, when the command
// cache line is acquired. Never infer device ordering from this CPU mock.
void TestDcci(void *address) {
    if (!active_control) return;
    if (address == active_control) ++control_reads;
    if (address != active_command || injected) return;
    injected = true;
    if (injection == 1 || injection == 6) active_control->abort_epoch = 1;
    if (injection == 2 || injection == 6) active_control->stop_epoch = 1;
    if (injection == 3) active_control->epoch = 2;
}

#define CHECK(condition) do { if (!(condition)) return __LINE__; } while (0)

template <bool Deferred>
int CheckReceive(uint32_t variant) {
    if (variant > 8) return -1;
    const uint32_t version = variant == 7 ? 1 : 2;
    const pc::GmDagLayout layout(1, 0, 4, 8);
    std::vector<Block> storage(layout.bytes / 128);
    auto *header = reinterpret_cast<pc::GmDagHeader *>(storage.data());
    simpler::a1::DependencyTask dependency{};
    dependency.block_count = 4;
    pc::NodeDescriptor node{};
    node.arguments = 128;
    node.function = 0;
    node.logical_count = 4;
    node.kind = pc::TaskKind::Aiv;
    CHECK(pc::PrepareGmDag(header, layout.bytes, reinterpret_cast<uint64_t>(header),
        &dependency, &node, 1, nullptr, 0, 4, 8, 1, 4, 10000, version));
    auto view = pc::BindGmDag(header, layout);
    view.control->epoch = 1;
    view.commands[0].seed_epoch = 1;
    view.commands[0].seed_sequence = 0;
    pc::GmDagWorkerSession session;
    active_control = nullptr;
    active_command = nullptr;
    CHECK(pc::GmDagCoreBegin(header, 0, 8, session, version) == pc::GmCoreStatus::Ready);
    const uint64_t word = pc::EncodeTaskWord(1, 0);
    if (version == 2) view.commands[0].leased_words[1] = word;
    else view.commands[0].word = word;
    view.gates[0].epoch = variant == 4 ? 2 : (variant == 5 ? 0 : 1);
    control_reads = 0;
    injection = variant;
    injected = false;
    active_control = view.control;
    active_command = view.commands;
    pc::GmInvocation invocation{};
    const auto status = variant == 8 ?
        pc::GmCoreReceive(view.control, view.commands, view.replies, session.worker, invocation) :
        pc::GmDagCoreReceive<Deferred>(header, session, invocation);
    pc::GmCoreStatus expected = pc::GmCoreStatus::Ready;
    if (variant == 1) expected = pc::GmCoreStatus::Aborted;
    if (variant == 2 || variant == 3 || variant == 4 || variant == 6 || (variant == 7 && Deferred))
        expected = pc::GmCoreStatus::Invalid;
    if (variant == 5) expected = pc::GmCoreStatus::Timeout;
    CHECK(status == expected);
    if (status == pc::GmCoreStatus::Ready) {
        CHECK(invocation.arguments == node.arguments && invocation.function == 0 && invocation.node_id == 0);
        CHECK(invocation.logical_index == 0 && invocation.logical_count == 4 && invocation.kind == pc::TaskKind::Aiv);
        CHECK(invocation.logical_task_id == 0 && invocation.sequence == 1);
        CHECK(control_reads == (variant == 8 ? 2U : (Deferred ? 2U : 3U)));
        CHECK(session.worker.busy && session.worker.active && session.worker.last_sequence == 1);
        CHECK(view.replies[0].word == (version == 1 ? word : 0));
        CHECK((variant == 8 ? pc::GmCoreComplete(view.replies, session.worker) :
            pc::GmDagCoreComplete(header, session)) == pc::GmCoreStatus::Ready);
        CHECK(view.replies[0].word == (word | pc::kGmFinBit));
        CHECK(!session.worker.busy);
    } else {
        CHECK(invocation.arguments == 0 && invocation.sequence == 0);
        CHECK(session.current_node == simpler::a1::kNoReadyTask);
        CHECK(!session.worker.active && !session.worker.busy);
        CHECK(view.replies[0].done_epoch == 1);
        CHECK(view.replies[0].error == static_cast<uint32_t>(expected));
        CHECK((view.replies[0].word & pc::kGmFinBit) == 0);
    }
    active_control = nullptr;
    active_command = nullptr;
    return 0;
}

extern "C" int CheckGatedCoreReceive(uint32_t variant, uint32_t deferred) {
    return deferred ? CheckReceive<true>(variant) : CheckReceive<false>(variant);
}
