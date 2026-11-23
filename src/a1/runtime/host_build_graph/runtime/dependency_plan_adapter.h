/* Copyright (c) PyPTO Contributors.
 * SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
 */
#pragma once
#include "dependency_plan.h"
#include "host_build_graph/task_dependency_analyzer.h"

namespace simpler::a1 {
using simpler::hbg::MemoryAccess;
using simpler::hbg::MemoryAccessMode;
// Format adapter only. Dependency discovery belongs to common HBG analysis.
class DependencyPlanAdapter {
public:
    bool AddTask(const std::vector<MemoryAccess> &accesses, uint32_t blocks, bool early,
                 const std::vector<uint32_t> &explicit_predecessors = {}) {
        if (!valid_ || !blocks || !analyzer_.AddTask(accesses, explicit_predecessors)) return Fail();
        return Record(blocks, early);
    }
    bool AddTensorTask(const DepInputs &inputs, uint32_t blocks, bool early) {
        if (!valid_ || !blocks || !analyzer_.AddTensorTask(inputs)) return Fail();
        return Record(blocks, early);
    }
    void Reset() { analyzer_.Reset(); tasks_.clear(); parents_.clear(); valid_ = true; }
    bool Freeze(RecordedDependencyPlan &output) const {
        output = {};
        if (!valid_) return false;
        output.tasks = tasks_;
        uint64_t edges = 0;
        for (const auto &parents : parents_) {
            edges += parents.size();
            if (edges > UINT32_MAX) { output = {}; return false; }
            for (uint32_t parent : parents) ++output.tasks[parent].fanout_count;
        }
        uint32_t offset = 0;
        std::vector<uint32_t> cursor;
        cursor.reserve(tasks_.size());
        for (auto &task : output.tasks) {
            task.fanout_begin = offset;
            cursor.push_back(offset);
            offset += task.fanout_count;
        }
        output.edges.resize(edges);
        for (uint32_t child = 0; child < parents_.size(); ++child)
            for (uint32_t parent : parents_[child]) output.edges[cursor[parent]++] = child;
        return true;
    }

    const std::vector<uint32_t> *Predecessors(uint32_t id) const {
        return valid_ ? analyzer_.Predecessors(id) : nullptr;
    }
    uint32_t TaskCount() const { return analyzer_.TaskCount(); }
private:
    bool Record(uint32_t blocks, bool early) {
        const auto *parents = analyzer_.Predecessors(analyzer_.TaskCount() - 1);
        if (!parents) return Fail();
        tasks_.push_back({0, 0, static_cast<uint32_t>(parents->size()), blocks, uint32_t(early), 0});
        parents_.push_back(*parents);
        return true;
    }
    bool Fail() { valid_ = false; return false; }
    bool valid_ = true;
    simpler::hbg::TaskDependencyAnalyzer analyzer_;
    std::vector<DependencyTask> tasks_;
    std::vector<std::vector<uint32_t>> parents_;
};
}  // namespace simpler::a1
