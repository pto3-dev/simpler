/* Copyright (c) PyPTO Contributors.
 * SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
 */
#pragma once
#include <vector>
#include "dependency_scheduler.h"
namespace simpler::a1 {
struct RecordedDependencyPlan {
    std::vector<DependencyTask> tasks;
    std::vector<uint32_t> edges;
};
}  // namespace simpler::a1
