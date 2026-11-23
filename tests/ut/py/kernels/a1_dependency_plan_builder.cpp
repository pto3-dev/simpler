/* Copyright (c) PyPTO Contributors.
 * SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
 */
#include <algorithm>
#include <vector>

#include "dependency_plan_adapter.h"

using namespace simpler::a1;

namespace {
#define CHECK(condition) do { if (!(condition)) return __LINE__; } while (false)
using Mode = MemoryAccessMode;

std::vector<std::vector<bool>> Reachability(const RecordedDependencyPlan &plan) {
    const uint32_t count = plan.tasks.size();
    std::vector<std::vector<bool>> result(count, std::vector<bool>(count));
    for (uint32_t parent = 0; parent < count; ++parent) {
        const auto &task = plan.tasks[parent];
        for (uint32_t e = 0; e < task.fanout_count; ++e) result[parent][plan.edges[task.fanout_begin + e]] = true;
    }
    for (uint32_t k = 0; k < count; ++k)
        for (uint32_t i = 0; i < count; ++i)
            for (uint32_t j = 0; j < count; ++j)
                if (result[i][k] && result[k][j]) result[i][j] = true;
    return result;
}

int CheckHazards() {
    DependencyPlanAdapter builder;
    CHECK(builder.AddTask({{100, 200, Mode::Write}}, 8, true));
    CHECK(builder.AddTask({{100, 150, Mode::Read}}, 8, false));
    CHECK(builder.AddTask({{150, 200, Mode::Read}}, 8, true));
    CHECK(builder.AddTask({{100, 150, Mode::Write}}, 8, false));
    CHECK(builder.AddTask({{150, 200, Mode::Write}}, 8, false));
    RecordedDependencyPlan plan;
    CHECK(builder.Freeze(plan));
    auto reach = Reachability(plan);
    CHECK(reach[0][1] && reach[0][2] && reach[1][3] && reach[2][4]);
    CHECK(!reach[1][2] && !reach[2][1] && !reach[1][4] && !reach[2][3] && !reach[3][4]);
    CHECK(plan.tasks[0].allow_early_resolve && !plan.tasks[1].allow_early_resolve);
    CHECK(plan.tasks[0].block_count == 8 && plan.tasks[3].wait_count == 2);
    return 0;
}

int CheckSplitHistory() {
    DependencyPlanAdapter builder;
    CHECK(builder.AddTask({{1000, 2000, Mode::Read}}, 8, false));
    CHECK(builder.AddTask({{1200, 1400, Mode::Read}}, 8, false));
    CHECK(builder.AddTask({{1400, 1600, Mode::Write}}, 8, false));
    CHECK(builder.AddTask({{1200, 1400, Mode::Write}}, 8, false));
    CHECK(builder.AddTask({{1400, 1600, Mode::Read}}, 8, false));
    CHECK(builder.AddTask({{2000, 2100, Mode::ReadWrite}}, 8, false));
    RecordedDependencyPlan plan;
    CHECK(builder.Freeze(plan));
    const auto reach = Reachability(plan);
    CHECK(reach[0][2] && reach[0][3] && reach[1][3] && reach[2][4]);
    CHECK(!reach[1][2] && !reach[2][3] && !reach[3][4]);
    for (uint32_t id = 0; id < 5; ++id) CHECK(!reach[id][5]);
    return 0;
}

int CheckSelfAliasing() {
    DependencyPlanAdapter builder;
    CHECK(builder.AddTask({{100, 200, Mode::Write}}, 8, false));
    CHECK(builder.AddTask({{100, 200, Mode::Read}, {120, 140, Mode::Write},
                           {100, 180, Mode::ReadWrite}, {140, 170, Mode::Read}}, 8, true));
    CHECK(builder.AddTask({{120, 140, Mode::Read}}, 8, false));
    RecordedDependencyPlan plan;
    CHECK(builder.Freeze(plan));
    CHECK(plan.tasks[1].wait_count == 1);
    const auto reach = Reachability(plan);
    CHECK((reach == std::vector<std::vector<bool>>{{false, true, true}, {false, false, true}, {false, false, false}}));
    return 0;
}

int CheckExplicitAndFailure() {
    DependencyPlanAdapter builder;
    CHECK(builder.AddTask({}, 8, true));
    CHECK(builder.AddTask({}, 8, false, {0, 0}));
    CHECK(builder.AddTask({}, 20, false, {0, 1}));
    RecordedDependencyPlan plan;
    CHECK(builder.Freeze(plan));
    CHECK(plan.tasks[1].wait_count == 1 && plan.tasks[2].wait_count == 2);
    CHECK(plan.tasks[2].block_count == 20 && Reachability(plan)[0][2]);
    CHECK(!builder.AddTask({}, 8, false, {3}));
    CHECK(!builder.Freeze(plan) && plan.tasks.empty() && plan.edges.empty());
    CHECK(!builder.AddTask({}, 8, false));
    return 0;
}

int CheckInvalidRanges() {
    for (uint32_t test = 0; test < 4; ++test) {
        DependencyPlanAdapter builder;
        MemoryAccess access{100, 200, Mode::Read};
        if (test == 0) access.begin = 0;
        if (test == 1) access.end = access.begin;
        if (test == 2) access.end = access.begin - 1;
        if (test == 3) access.mode = static_cast<Mode>(99);
        CHECK(!builder.AddTask({access}, 8, false));
        RecordedDependencyPlan plan;
        CHECK(!builder.Freeze(plan));
    }
    DependencyPlanAdapter builder;
    CHECK(!builder.AddTask({}, 0, false));
    return 0;
}

int CheckRandomizedViews() {
    uint32_t random = 17;
    const auto next = [&random]() { random = random * 1664525 + 1013904223; return random; };
    for (uint32_t trial = 0; trial < 100; ++trial) {
        constexpr uint32_t count = 24;
        DependencyPlanAdapter builder;
        std::vector<std::vector<MemoryAccess>> accesses(count);
        std::vector<std::vector<bool>> oracle(count, std::vector<bool>(count));
        for (uint32_t id = 0; id < count; ++id) {
            const uint32_t arguments = next() % 3 + 1;
            for (uint32_t arg = 0; arg < arguments; ++arg) {
                const uint64_t begin = 4096 + next() % 64;
                accesses[id].push_back({begin, begin + next() % 16 + 1, static_cast<Mode>(next() % 3)});
            }
            CHECK(builder.AddTask(accesses[id], 8, next() % 2));
            for (uint32_t parent = 0; parent < id; ++parent) {
                for (const auto &old : accesses[parent]) for (const auto &now : accesses[id])
                    if (old.begin < now.end && now.begin < old.end &&
                        (old.mode != Mode::Read || now.mode != Mode::Read)) oracle[parent][id] = true;
            }
        }
        for (uint32_t k = 0; k < count; ++k)
            for (uint32_t i = 0; i < count; ++i)
                for (uint32_t j = 0; j < count; ++j)
                    if (oracle[i][k] && oracle[k][j]) oracle[i][j] = true;
        RecordedDependencyPlan plan;
        CHECK(builder.Freeze(plan));
        CHECK(Reachability(plan) == oracle);
        std::vector<DependencyState> states(count);
        std::vector<uint32_t> ready(count), early(count);
        DependencyScheduler scheduler(plan.tasks.data(), count, plan.edges.data(), plan.edges.size(),
                                      states.data(), ready.data(), early.data());
        CHECK(scheduler.Reset());
    }
    return 0;
}
int CheckOrderedGenerationDedup() {
    DependencyPlanAdapter builder;
    constexpr uint32_t count = 65;
    for (uint32_t id = 0; id < count; ++id) {
        std::vector<uint32_t> repeated;
        for (uint32_t parent = id; parent > 0; --parent) {
            repeated.push_back(parent - 1);
            repeated.push_back(parent - 1);
        }
        CHECK(builder.AddTask({}, 8, true, repeated));
        const auto *parents = builder.Predecessors(id);
        CHECK(parents && parents->size() == id);
        for (uint32_t index = 0; index < id; ++index)
            CHECK((*parents)[index] == index);
    }
    RecordedDependencyPlan plan;
    CHECK(builder.Freeze(plan));
    CHECK(plan.edges.size() == count * (count - 1) / 2);
    for (uint32_t parent = 0; parent < count; ++parent) {
        const auto &task = plan.tasks[parent];
        CHECK(task.wait_count == parent);
        CHECK(task.fanout_count == count - parent - 1);
        for (uint32_t index = 0; index < task.fanout_count; ++index)
            CHECK(plan.edges[task.fanout_begin + index] == parent + index + 1);
    }
    return 0;
}

int CheckResetAndGrowth() {
    DependencyPlanAdapter builder;
    for (uint32_t epoch = 0; epoch < 4; ++epoch) {
        builder.Reset();
        for (uint32_t id = 0; id < 80; ++id) CHECK(builder.AddTask({{100, 200, Mode::Read}}, 8, true));
        CHECK(builder.AddTask({{100, 200, Mode::Write}}, 8, true));
        const auto *parents = builder.Predecessors(80);
        CHECK(parents && parents->size() == 80);
        for (uint32_t id = 0; id < 80; ++id) CHECK((*parents)[id] == id);
        RecordedDependencyPlan plan;
        CHECK(builder.Freeze(plan));
        const auto reach = Reachability(plan);
        for (uint32_t id = 0; id < 80; ++id) {
            CHECK(reach[id][80]);
            for (uint32_t other = 0; other < 80; ++other) CHECK(!reach[id][other]);
        }
    }
    return 0;
}

int CheckTypedAliasAndOwner() {
    DependencyPlanAdapter builder;
    simpler::hbg::Tensor reader{}, writer{}, independent{};
    const uint32_t eight = 8, four = 4;
    reader.init_external(reinterpret_cast<void *>(4096), 1024, &eight, 1, DataType::FLOAT16, 0);
    reader.start_offset = 2; // byte interval [4100, 4116)
    writer.init_external(reinterpret_cast<void *>(4104), 1024, &four, 1, DataType::INT8, 0);
    independent.init_external(reinterpret_cast<void *>(8192), 1024, &four, 1, DataType::INT8, 0);
    TensorRef refs[1];
    TensorArgType tags[1] = {TensorArgType::INPUT};
    DepInputs args{1, refs, tags, 0, nullptr};
    refs[0] = &reader;
    CHECK(builder.AddTensorTask(args, 8, true));
    refs[0] = &writer; tags[0] = TensorArgType::INOUT;
    CHECK(builder.AddTensorTask(args, 8, true));
    refs[0] = &independent; tags[0] = TensorArgType::INPUT;
    CHECK(builder.AddTensorTask(args, 8, true));
    independent.owner_task_id = TaskId::make_global(0);
    independent.manual_dep = true;
    tags[0] = TensorArgType::NO_DEP;
    CHECK(builder.AddTensorTask(args, 8, true));
    RecordedDependencyPlan plan;
    CHECK(builder.Freeze(plan));
    const auto reach = Reachability(plan);
    CHECK(reach[0][1] && reach[0][3]);
    CHECK(!reach[0][2] && !reach[1][2] && !reach[2][3] && !reach[1][3]);
    return 0;
}

int CheckWideIntervalAndNull() {
    DependencyPlanAdapter builder;
    const uint64_t end = uint64_t(UINT32_MAX) + 8192;
    CHECK(builder.AddTask({{4096, end, Mode::Write}}, 8, true));
    CHECK(builder.AddTask({{end - 32, end - 16, Mode::Read}}, 8, true));
    RecordedDependencyPlan plan;
    CHECK(builder.Freeze(plan) && Reachability(plan)[0][1]);
    TensorRef refs[1];
    TensorArgType tags[1] = {TensorArgType::INPUT};
    const DepInputs args{1, refs, tags, 0, nullptr};
    CHECK(!builder.AddTensorTask(args, 8, true));
    CHECK(!builder.Freeze(plan));
    return 0;
}
}  // namespace

extern "C" int CheckDependencyPlanBuilder(unsigned test) {
    switch (test) {
        case 0: return CheckHazards();
        case 1: return CheckSplitHistory();
        case 2: return CheckSelfAliasing();
        case 3: return CheckExplicitAndFailure();
        case 4: return CheckInvalidRanges();
        case 5: return CheckRandomizedViews();
        case 6: return CheckOrderedGenerationDedup();
        case 7: return CheckResetAndGrowth();
        case 8: return CheckTypedAliasAndOwner();
        case 9: return CheckWideIntervalAndNull();
        default: return __LINE__;
    }
}
