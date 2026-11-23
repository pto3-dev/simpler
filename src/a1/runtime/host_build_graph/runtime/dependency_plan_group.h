/* Copyright (c) PyPTO Contributors.
 * SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
 */
#pragma once

#include <cstdint>
#include <utility>
#include <vector>

#include "dependency_plan.h"

namespace simpler::a1 {

// Fragment sinks gate every source of the following fragment. Internal DAG
// edges, block counts, predicate flags and early-resolve flags remain intact.
inline bool JoinSerialDependencyPlans(const std::vector<RecordedDependencyPlan> &plans, uint32_t max_tasks,
                                      RecordedDependencyPlan &output) {
    for (const auto &plan : plans)
        if (&plan == &output)
            return false;
    output = {};
    if (plans.empty() || !max_tasks)
        return false;
    struct Fragment {
        uint32_t base;
        std::vector<uint32_t> sources;
        std::vector<uint32_t> sinks;
    };
    std::vector<Fragment> fragments;
    uint64_t task_count = 0, edge_count = 0;
    for (const auto &plan : plans) {
        if (plan.tasks.empty() || plan.tasks.size() > max_tasks - task_count || plan.edges.size() > UINT32_MAX)
            return false;
        const auto count = static_cast<uint32_t>(plan.tasks.size());
        std::vector<DependencyState> states(count);
        std::vector<uint32_t> ready(count), early(count);
        DependencyScheduler scheduler(plan.tasks.data(), count, plan.edges.data(),
                                      static_cast<uint32_t>(plan.edges.size()), states.data(), ready.data(),
                                      early.data());
        if (!scheduler.Reset())
            return false;
        Fragment fragment{static_cast<uint32_t>(task_count), {}, {}};
        for (uint32_t id = 0; id < count; ++id) {
            const auto &task = plan.tasks[id];
            edge_count += task.fanout_count;
            if (edge_count > UINT32_MAX)
                return false;
            if (!task.wait_count)
                fragment.sources.push_back(id);
            if (!task.fanout_count)
                fragment.sinks.push_back(id);
        }
        if (!fragments.empty()) {
            edge_count += static_cast<uint64_t>(fragments.back().sinks.size()) * fragment.sources.size();
            if (edge_count > UINT32_MAX)
                return false;
        }
        task_count += count;
        fragments.push_back(std::move(fragment));
    }
    RecordedDependencyPlan joined;
    joined.tasks.reserve(static_cast<size_t>(task_count));
    joined.edges.reserve(static_cast<size_t>(edge_count));
    for (size_t index = 0; index < plans.size(); ++index) {
        const auto &plan = plans[index];
        const auto &fragment = fragments[index];
        for (const auto &task : plan.tasks) {
            auto target = task;
            target.fanout_begin = static_cast<uint32_t>(joined.edges.size());
            if (!task.wait_count && index)
                target.wait_count += static_cast<uint32_t>(fragments[index - 1].sinks.size());
            for (uint32_t edge = 0; edge < task.fanout_count; ++edge)
                joined.edges.push_back(fragment.base + plan.edges[task.fanout_begin + edge]);
            if (!task.fanout_count && index + 1 < fragments.size()) {
                const auto &next = fragments[index + 1];
                for (uint32_t source : next.sources)
                    joined.edges.push_back(next.base + source);
            }
            target.fanout_count = static_cast<uint32_t>(joined.edges.size()) - target.fanout_begin;
            joined.tasks.push_back(target);
        }
    }
    output = std::move(joined);
    return true;
}

} // namespace simpler::a1
