/* Copyright (c) PyPTO Contributors.
 * SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
 */
#include <array>
#include <memory>
#include <new>
#include <vector>

#include "core_task_dag_dispatcher.h"
#include "dependency_plan_adapter.h"

namespace pc = simpler::a1::per_core;
using namespace simpler::a1;
#define CHECK(expression) do { if (!(expression)) return __LINE__; } while (false)

struct TestIO {
    pc::GmDagView view;
    uint32_t admitted = 0, issued = 0, completed = 0, budget = 10000;
    std::array<uint32_t, 8> sequence{};
    bool premature = false;

    template <typename T> void Refresh(T *, uint32_t = 1) {}
    void RefreshRange(void *, uint64_t) {}
    void PublishRange(void *, uint64_t) {}
    template <typename T> void Publish(T *) {}
    void Publish(pc::GmControl *control) {
        for (uint32_t core = 0; core < control->core_count; ++core) {
            auto &reply = view.replies[core];
            if (reply.epoch != control->epoch) {
                sequence[core] = view.commands[core].seed_sequence;
                reply.word = 0;
                reply.epoch = control->epoch;
                reply.error = 0;
            }
            if (control->stop_epoch == control->epoch || control->abort_epoch == control->epoch)
                reply.done_epoch = control->epoch;
        }
    }
    void BeginIssueBatch(pc::GmCommand *, uint32_t) {}
    void EndIssueBatch() {
        for (uint32_t core = 0; core < view.header->core_count; ++core) {
            const uint32_t next = sequence[core] + 1;
            const auto word = pc::DecodeTaskWord(view.commands[core].leased_words[next % 2]);
            if (word.sequence != next) continue;
            ++issued;
            premature = premature || view.parts[word.logical_task_id].node_id >= admitted;
        }
    }
    void BeginPollBatch(pc::GmReply *, uint32_t) {
        for (uint32_t core = 0; core < view.header->core_count; ++core) {
            const uint32_t next = sequence[core] + 1;
            const auto word = pc::DecodeTaskWord(view.commands[core].leased_words[next % 2]);
            if (word.sequence != next) continue;
            const auto node = view.parts[word.logical_task_id].node_id;
            if (view.gates[node].epoch != view.control->epoch) continue;
            premature = premature || node >= admitted;
            sequence[core] = next;
            view.replies[core].word = pc::EncodeTaskWord(next, word.logical_task_id, true);
            ++completed;
        }
    }
    void EndPollBatch() {}
    bool Poll() { return budget && --budget; }
};

struct IncrementalSubmission {
    static constexpr bool kIncremental = true;
    TestIO &io;
    uint32_t mode;
    bool started_before_end = false;

    template <typename Admit>
    bool Submit(pc::GmDagHeader *, const Admit &admit) {
        for (uint32_t node = 0; node < 3; ++node) {
            io.admitted = node + 1;
            if (mode == 2 && node == 1) return admit(2);
            if (!admit(node)) return false;
            if (node == 0) {
                started_before_end = io.issued > 0;
                if (mode == 1) return false;
            }
        }
        return true;
    }
};

extern "C" int CheckIncrementalDispatch(unsigned kind) {
    const pc::GmDagLayout layout(3, 2, 3, 1);
    auto *memory = ::operator new(layout.bytes, std::align_val_t{128});
    struct Release {
        void operator()(void *p) const { ::operator delete(p, std::align_val_t{128}); }
    };
    std::unique_ptr<void, Release> owner(memory);
    std::array<DependencyTask, 3> tasks{{{0,1,0,1,1,0}, {1,1,1,1,1,0}, {2,0,1,1,1,0}}};
    std::array<uint32_t, 2> edges{{1,2}};
    std::array<pc::NodeDescriptor, 3> nodes{};
    for (uint32_t id = 0; id < 3; ++id) {
        nodes[id].arguments = 4096 + id * 128;
        nodes[id].function = id;
        nodes[id].logical_count = 1;
    }
    CHECK(pc::PrepareGmDag(memory, layout.bytes, reinterpret_cast<uint64_t>(memory),
        tasks.data(), nodes.data(), 3, edges.data(), 2, 3, 1, 3, 10000, 1000000, pc::kGmLeasedVersion));
    auto *header = static_cast<pc::GmDagHeader *>(memory);
    TestIO io{pc::BindGmDag(header, layout)};
    IncrementalSubmission submission{io, kind};
    if (kind == 0 || kind == 3) {
        CHECK(pc::DispatchGmDag(header, io, submission) == pc::GmDagStatus::Complete);
        CHECK(submission.started_before_end);
        CHECK(!io.premature && io.completed == 3);
        CHECK(header->completed_nodes == 3 && header->completed_parts == 3);
        if (kind == 3) {
            io.admitted = io.issued = io.completed = 0;
            CHECK(pc::DispatchGmDag(header, io, submission) == pc::GmDagStatus::Complete);
            CHECK(!io.premature && io.completed == 3 && header->done_epoch == 2);
        }
    } else if (kind == 1 || kind == 2) {
        CHECK(pc::DispatchGmDag(header, io, submission) == pc::GmDagStatus::InvalidPlan);
        CHECK(header->status == static_cast<uint32_t>(pc::GmDagStatus::InvalidPlan));
        CHECK(io.view.control->abort_epoch == io.view.control->epoch);
        CHECK(!io.premature);
    } else if (kind == 4) {
        io.admitted = 3;
        CHECK(pc::DispatchGmDag(header, io) == pc::GmDagStatus::Complete);
        CHECK(!io.premature && io.completed == 3);
    } else if (kind == 5) {
        std::array<DependencyState, 3> states{};
        std::array<uint32_t, 3> ready{}, early{};
        DependencyScheduler scheduler(tasks.data(), 3, edges.data(), 2,
                                      states.data(), ready.data(), early.data());
        CHECK(scheduler.Reset(0));
        CHECK(scheduler.PopReady() == kNoReadyTask);
        CHECK(!scheduler.ObservePublished(0,1) && !scheduler.Admit(1));
        CHECK(scheduler.Admit(0) && scheduler.PopReady() == 0);
        CHECK(scheduler.ObservePublished(0,1));
        CHECK(scheduler.PopEarly() == kNoReadyTask);
        CHECK(!scheduler.CanExecute(1) && !scheduler.ObservePublished(1,1));
        CHECK(scheduler.Admit(1) && scheduler.PopEarly() == 1);
        CHECK(scheduler.ObservePublished(1,1));
        CHECK(!scheduler.ObserveCompleted(1));
        CHECK(scheduler.ObserveCompleted(0));
        CHECK(scheduler.PopReady() == 1);
        CHECK(scheduler.ObserveCompleted(1));
        CHECK(scheduler.PopReady() == kNoReadyTask && scheduler.PopEarly() == kNoReadyTask);
        CHECK(scheduler.Admit(2) && scheduler.PopReady() == 2);
        CHECK(scheduler.ObservePublished(2,1) && scheduler.ObserveCompleted(2));
        CHECK(scheduler.CompletedCount() == 3 && !scheduler.Admit(3));
    } else if (kind == 6) {
        DependencyPlanAdapter builder;
        CHECK(!builder.Predecessors(0));
        CHECK(builder.AddTask({{128,256,MemoryAccessMode::Write}}, 1, true));
        CHECK(builder.Predecessors(0) && builder.Predecessors(0)->empty());
        CHECK(builder.AddTask({{128,256,MemoryAccessMode::Read}}, 1, true));
        CHECK(*builder.Predecessors(1) == std::vector<uint32_t>{0});
        CHECK(!builder.Predecessors(2));
    } else return __LINE__;
    return 0;
}
