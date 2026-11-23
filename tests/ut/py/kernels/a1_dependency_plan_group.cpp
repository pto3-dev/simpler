/* Copyright (c) PyPTO Contributors.
 * SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
 */
#include <algorithm>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

#include "dependency_plan_group.h"

using namespace simpler::a1;

#define CHECK(condition)                                                                                               \
    do {                                                                                                               \
        if (!(condition)) {                                                                                            \
            std::fprintf(stderr, "failed at line %d\n", __LINE__);                                                     \
            return 1;                                                                                                  \
        }                                                                                                              \
    } while (false)

RecordedDependencyPlan Plan(uint32_t count, const std::vector<std::pair<uint32_t, uint32_t>> &edges) {
    RecordedDependencyPlan plan;
    plan.tasks.resize(count);
    for (uint32_t id = 0; id < count; ++id) {
        auto &task = plan.tasks[id];
        task = {static_cast<uint32_t>(plan.edges.size()), 0, 0, 8, 1, 0};
        for (const auto &edge : edges) {
            if (edge.first == id) {
                plan.edges.push_back(edge.second);
                ++task.fanout_count;
            }
            if (edge.second == id)
                ++task.wait_count;
        }
    }
    return plan;
}

std::vector<std::vector<bool>> Reach(const RecordedDependencyPlan &plan) {
    const auto count = plan.tasks.size();
    std::vector<std::vector<bool>> reach(count, std::vector<bool>(count));
    for (size_t id = 0; id < count; ++id) {
        const auto &task = plan.tasks[id];
        for (uint32_t edge = 0; edge < task.fanout_count; ++edge)
            reach[id][plan.edges[task.fanout_begin + edge]] = true;
    }
    for (size_t k = 0; k < count; ++k)
        for (size_t i = 0; i < count; ++i)
            for (size_t j = 0; j < count; ++j)
                if (reach[i][k] && reach[k][j])
                    reach[i][j] = true;
    return reach;
}

int CheckOracle(const std::vector<RecordedDependencyPlan> &plans) {
    RecordedDependencyPlan joined;
    CHECK(JoinSerialDependencyPlans(plans, 65536, joined));
    auto actual = Reach(joined);
    size_t base = 0;
    for (const auto &plan : plans) {
        auto expected = Reach(plan);
        for (size_t i = 0; i < plan.tasks.size(); ++i) {
            for (size_t j = 0; j < plan.tasks.size(); ++j)
                CHECK(actual[base + i][base + j] == expected[i][j]);
            for (size_t next = base + plan.tasks.size(); next < joined.tasks.size(); ++next) {
                CHECK(actual[base + i][next]);
                CHECK(!actual[next][base + i]);
            }
            CHECK(joined.tasks[base + i].block_count == plan.tasks[i].block_count);
            CHECK(joined.tasks[base + i].allow_early_resolve == plan.tasks[i].allow_early_resolve);
            CHECK(joined.tasks[base + i].predicated == plan.tasks[i].predicated);
        }
        base += plan.tasks.size();
    }
    CHECK(base == joined.tasks.size());
    std::vector<DependencyState> states(base);
    std::vector<uint32_t> ready(base), early(base);
    DependencyScheduler scheduler(joined.tasks.data(), static_cast<uint32_t>(base), joined.edges.data(),
                                  static_cast<uint32_t>(joined.edges.size()), states.data(), ready.data(),
                                  early.data());
    CHECK(scheduler.Reset());
    return 0;
}

int Basic() { return CheckOracle({Plan(3, {{0, 1}, {1, 2}}), Plan(2, {{0, 1}})}); }

int ForkJoin() {
    return CheckOracle({Plan(4, {{0, 1}, {0, 2}, {1, 3}, {2, 3}}), Plan(5, {{0, 2}, {1, 2}, {2, 3}, {2, 4}})});
}

int Disconnected() { return CheckOracle({Plan(4, {{0, 1}, {2, 3}}), Plan(3, {}), Plan(2, {})}); }

int NonMonotonic() { return CheckOracle({Plan(4, {{3, 1}, {1, 0}, {0, 2}}), Plan(3, {{2, 0}, {0, 1}})}); }

int Flags() {
    auto a = Plan(4, {{3, 1}, {1, 0}, {0, 2}}), b = Plan(2, {{0, 1}});
    a.tasks[0].block_count = 4;
    a.tasks[1].allow_early_resolve = 0;
    b.tasks[1].predicated = 1;
    return CheckOracle({a, b});
}

int Full817() {
    std::vector<RecordedDependencyPlan> plans;
    for (uint32_t layer = 0; layer < 48; ++layer) {
        const uint32_t count = layer == 0 ? 18 : 17;
        std::vector<std::pair<uint32_t, uint32_t>> edges;
        for (uint32_t id = 1; id < count; ++id)
            edges.push_back({id - 1, id});
        plans.push_back(Plan(count, edges));
    }
    RecordedDependencyPlan joined;
    CHECK(JoinSerialDependencyPlans(plans, 65536, joined));
    CHECK(joined.tasks.size() == 817 && joined.edges.size() == 816);
    for (uint32_t id = 0; id < 817; ++id) {
        CHECK(joined.tasks[id].wait_count == uint32_t(id != 0));
        CHECK(joined.tasks[id].fanout_count == uint32_t(id != 816));
        if (id != 816)
            CHECK(joined.edges[joined.tasks[id].fanout_begin] == id + 1);
    }
    return 0;
}

int Randomized() {
    uint32_t seed = 0x54f0e1;
    const auto random = [&seed]() {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        return seed;
    };
    for (uint32_t trial = 0; trial < 100; ++trial) {
        std::vector<RecordedDependencyPlan> plans;
        const auto count = 1 + random() % 5;
        for (uint32_t layer = 0; layer < count; ++layer) {
            const uint32_t nodes = 1 + random() % 8;
            std::vector<uint32_t> permutation;
            for (uint32_t id = 0; id < nodes; ++id)
                permutation.push_back(id);
            for (uint32_t id = nodes - 1; id; --id)
                std::swap(permutation[id], permutation[random() % (id + 1)]);
            std::vector<std::pair<uint32_t, uint32_t>> edges;
            for (uint32_t i = 0; i < nodes; ++i)
                for (uint32_t j = i + 1; j < nodes; ++j)
                    if (random() % 4 == 0)
                        edges.push_back({permutation[i], permutation[j]});
            plans.push_back(Plan(nodes, edges));
            for (auto &task : plans.back().tasks)
                task.allow_early_resolve = random() & 1;
        }
        CHECK(CheckOracle(plans) == 0);
    }
    return 0;
}

int EarlyGate() {
    RecordedDependencyPlan joined;
    CHECK(JoinSerialDependencyPlans({Plan(2, {{0, 1}}), Plan(2, {{0, 1}})}, 65536, joined));
    std::vector<DependencyState> states(4);
    std::vector<uint32_t> ready(4), early(4);
    DependencyScheduler scheduler(joined.tasks.data(), 4, joined.edges.data(),
                                  static_cast<uint32_t>(joined.edges.size()), states.data(), ready.data(),
                                  early.data());
    CHECK(scheduler.Reset() && scheduler.PopReady() == 0);
    CHECK(scheduler.ObservePublished(0, 8) && scheduler.CanExecute(0));
    CHECK(scheduler.PopEarly() == 1 && scheduler.ObservePublished(1, 8));
    CHECK(!scheduler.CanExecute(1) && scheduler.PopEarly() == kNoReadyTask);
    CHECK(scheduler.ObserveCompleted(0) && scheduler.CanExecute(1));
    CHECK(scheduler.PopEarly() == 2 && scheduler.ObservePublished(2, 8));
    CHECK(!scheduler.CanExecute(2));
    CHECK(scheduler.ObserveCompleted(1) && scheduler.CanExecute(2));
    CHECK(scheduler.PopEarly() == 3 && scheduler.ObservePublished(3, 8));
    CHECK(!scheduler.CanExecute(3));
    CHECK(scheduler.ObserveCompleted(2) && scheduler.CanExecute(3));
    CHECK(scheduler.ObserveCompleted(3) && scheduler.CompletedCount() == 4);
    return 0;
}

int Malformed() {
    const auto valid = Plan(2, {{0, 1}});
    for (int variant = 0; variant < 7; ++variant) {
        auto bad = valid;
        if (variant == 0)
            bad.tasks[0].fanout_begin = UINT32_MAX;
        if (variant == 1)
            bad.edges[0] = 2;
        if (variant == 2)
            bad.tasks[1].wait_count = 0;
        if (variant == 3)
            bad = Plan(2, {{0, 1}, {1, 0}});
        if (variant == 4)
            bad.tasks[0].block_count = 0;
        if (variant == 5)
            bad.tasks[0].allow_early_resolve = 2;
        if (variant == 6)
            bad.edges[0] = 0;
        auto output = valid;
        CHECK(!JoinSerialDependencyPlans({valid, bad}, 65536, output));
        CHECK(output.tasks.empty() && output.edges.empty());
    }
    return 0;
}

int Limits() {
    RecordedDependencyPlan output;
    CHECK(!JoinSerialDependencyPlans({Plan(2, {}), Plan(2, {})}, 3, output));
    CHECK(output.tasks.empty() && output.edges.empty());
    CHECK(JoinSerialDependencyPlans({Plan(2, {}), Plan(2, {})}, 4, output));
    CHECK(output.tasks.size() == 4 && output.edges.size() == 4);
    return 0;
}

int Empty() {
    RecordedDependencyPlan output;
    CHECK(!JoinSerialDependencyPlans({}, 65536, output));
    CHECK(!JoinSerialDependencyPlans({Plan(1, {})}, 0, output));
    CHECK(!JoinSerialDependencyPlans({Plan(1, {}), Plan(0, {})}, 65536, output));
    CHECK(output.tasks.empty() && output.edges.empty());
    return 0;
}

int InputsUnchanged() {
    const std::vector<RecordedDependencyPlan> plans = {Plan(2, {{0, 1}}), Plan(2, {})};
    const auto copies = plans;
    RecordedDependencyPlan output;
    CHECK(JoinSerialDependencyPlans(plans, 65536, output));
    for (size_t group = 0; group < plans.size(); ++group) {
        CHECK(plans[group].edges == copies[group].edges);
        for (size_t task = 0; task < plans[group].tasks.size(); ++task) {
            const auto &a = plans[group].tasks[task], &b = copies[group].tasks[task];
            CHECK(a.fanout_begin == b.fanout_begin && a.fanout_count == b.fanout_count &&
                  a.wait_count == b.wait_count && a.block_count == b.block_count &&
                  a.allow_early_resolve == b.allow_early_resolve && a.predicated == b.predicated);
        }
    }
    return 0;
}

int AliasedOutput() {
    std::vector<RecordedDependencyPlan> plans = {Plan(2, {{0, 1}}), Plan(1, {})};
    CHECK(!JoinSerialDependencyPlans(plans, 65536, plans[0]));
    CHECK(plans[0].tasks.size() == 2 && plans[0].edges == std::vector<uint32_t>{1});
    CHECK(plans[0].tasks[1].wait_count == 1);
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 2)
        return 2;
    const std::string name = argv[1];
    if (name == "basic")
        return Basic();
    if (name == "fork-join")
        return ForkJoin();
    if (name == "disconnected")
        return Disconnected();
    if (name == "non-monotonic")
        return NonMonotonic();
    if (name == "flags")
        return Flags();
    if (name == "full-817")
        return Full817();
    if (name == "randomized")
        return Randomized();
    if (name == "early-gate")
        return EarlyGate();
    if (name == "malformed")
        return Malformed();
    if (name == "limits")
        return Limits();
    if (name == "empty")
        return Empty();
    if (name == "input-ownership")
        return InputsUnchanged();
    if (name == "aliased-output")
        return AliasedOutput();
    return 2;
}
