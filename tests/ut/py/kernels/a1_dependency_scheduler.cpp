/* Copyright (c) PyPTO Contributors.
 * SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
 */
#include "dependency_scheduler.h"
#include <array>
#include <vector>

using namespace simpler::a1;

#define CHECK(expression) do { if (!(expression)) return __LINE__; } while (false)

extern "C" int CheckDependencyScheduler(unsigned kind) {
    // 0 -> {1,2} -> 3, with task 0 using two logical blocks.
    std::array<DependencyTask, 4> tasks{{
        {0, 2, 0, 2, 1, 0}, {2, 1, 1, 1, 1, 0},
        {3, 1, 1, 1, 1, 0}, {4, 0, 2, 1, 1, 0}
    }};
    std::array<uint32_t, 4> edges{{1, 2, 3, 3}};
    std::array<DependencyState, 4> states{};
    std::array<uint32_t, 4> ready{}, early{};
    DependencyScheduler scheduler(tasks.data(), tasks.size(), edges.data(), edges.size(),
                                  states.data(), ready.data(), early.data());
    CHECK(scheduler.Reset());
    if (kind == 0) {
        CHECK(scheduler.PopReady() == 0);
        CHECK(scheduler.PopReady() == kNoReadyTask);
        CHECK(scheduler.ObservePublished(0, 1));
        CHECK(scheduler.PopEarly() == kNoReadyTask);
        CHECK(scheduler.ObservePublished(0, 2));
        CHECK(scheduler.PopEarly() == 1);
        CHECK(scheduler.PopEarly() == 2);
        CHECK(!scheduler.CanExecute(1));
        CHECK(scheduler.ObservePublished(1, 1)); // staged but still gated
        CHECK(scheduler.ObservePublished(2, 1));
        CHECK(scheduler.PopEarly() == kNoReadyTask); // no transitive premature staging
        CHECK(!scheduler.ObserveCompleted(1));
        CHECK(scheduler.ObserveCompleted(0));
        CHECK(scheduler.PopEarly() == 3);
        CHECK(scheduler.PopReady() == 1);
        CHECK(scheduler.PopReady() == 2);
        CHECK(scheduler.ObservePublished(3, 1));
        CHECK(!scheduler.CanExecute(3));
        CHECK(scheduler.ObserveCompleted(2));
        CHECK(!scheduler.CanExecute(3));
        CHECK(scheduler.ObserveCompleted(1));
        CHECK(scheduler.CanExecute(3));
        CHECK(scheduler.PopReady() == 3);
        CHECK(scheduler.ObserveCompleted(3));
        CHECK(scheduler.CompletedCount() == 4);
    } else if (kind == 1) {
        CHECK(!scheduler.ObservePublished(4, 1));
        CHECK(!scheduler.ObservePublished(0, 3));
        CHECK(!scheduler.ObservePublished(1, 1));
        CHECK(scheduler.ObservePublished(0, 2));
        CHECK(!scheduler.ObservePublished(0, 1));
        CHECK(scheduler.ObservePublished(0, 2)); // idempotent observation
        CHECK(scheduler.PopEarly() == 1);
        CHECK(scheduler.PopEarly() == 2);
        CHECK(scheduler.PopEarly() == kNoReadyTask);
        CHECK(scheduler.ObserveCompleted(0));
        CHECK(!scheduler.ObserveCompleted(0));
        CHECK(!scheduler.ObservePublished(0, 2));
    } else if (kind == 2) {
        tasks[0].allow_early_resolve = 0;
        CHECK(scheduler.Reset());
        CHECK(scheduler.ObservePublished(0, 2));
        CHECK(scheduler.PopEarly() == kNoReadyTask);
        CHECK(!scheduler.ObservePublished(1, 1));
        CHECK(scheduler.ObserveCompleted(0));
        CHECK(scheduler.PopReady() == 1);
        CHECK(scheduler.PopReady() == 2);
        CHECK(scheduler.PopReady() == kNoReadyTask);
    } else if (kind == 3) {
        tasks[1].predicated = 1;
        CHECK(scheduler.Reset());
        CHECK(scheduler.ObservePublished(0, 2));
        CHECK(scheduler.PopEarly() == 2);
        CHECK(scheduler.PopEarly() == kNoReadyTask);
        CHECK(!scheduler.ObservePublished(1, 1));
        CHECK(scheduler.ObserveCompleted(0));
        CHECK(scheduler.ObservePublished(1, 1));
        CHECK(scheduler.CanExecute(1));
    } else if (kind == 4) {
        CHECK(scheduler.ObservePublished(0, 2));
        CHECK(scheduler.ObserveCompleted(0));
        CHECK(scheduler.PopEarly() == kNoReadyTask); // stale early entries
        CHECK(scheduler.Reset());
        CHECK(scheduler.CompletedCount() == 0);
        CHECK(scheduler.PopReady() == 0);
        CHECK(scheduler.PopEarly() == kNoReadyTask);
        CHECK(states[0].published_blocks == 0);
        CHECK(states[1].remaining_wait == 1);
    } else if (kind == 5) {
        edges[0] = 4;
        CHECK(!scheduler.Reset());
        CHECK(!scheduler.ObservePublished(0, 2));
        CHECK(scheduler.PopReady() == kNoReadyTask);
        CHECK(scheduler.PopEarly() == kNoReadyTask);
        edges[0] = 1;
        tasks[2].wait_count = 2;
        CHECK(!scheduler.Reset());
        tasks[2].wait_count = 1;
        tasks[0].fanout_count = UINT32_MAX;
        CHECK(!scheduler.Reset());
    } else if (kind == 6) {
        // Fully cyclic graph with internally consistent indegrees.
        for (unsigned i = 0; i < 4; ++i) {
            tasks[i] = {i, 1, 1, 1, 1, 0};
            edges[i] = (i + 1) % 4;
        }
        CHECK(!scheduler.Reset());
    } else if (kind == 7) {
        tasks[0].allow_early_resolve = 0;
        CHECK(scheduler.Reset());
        CHECK(scheduler.PopReady() == 0);
        CHECK(scheduler.ObservePublished(0, 2));
        CHECK(scheduler.ObserveCompleted(0));
        CHECK(scheduler.PopReady() == 1);
        CHECK(scheduler.PopReady() == 2);
        CHECK(scheduler.ObservePublished(1, 1));
        CHECK(scheduler.PopEarly() == kNoReadyTask);
        CHECK(scheduler.ObserveCompleted(1));
        CHECK(scheduler.ObservePublished(2, 1));
        CHECK(scheduler.PopEarly() == 3);
        CHECK(scheduler.ObservePublished(3, 1));
        CHECK(!scheduler.CanExecute(3));
        CHECK(scheduler.ObserveCompleted(2));
        CHECK(scheduler.CanExecute(3));
    } else {
        return -1;
    }
    return 0;
}
