/* Copyright (c) PyPTO Contributors.
 * SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
 */
#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

#include "host_build_graph/host/dep_compute.h"

namespace simpler::hbg {

enum class MemoryAccessMode { Read, Write, ReadWrite };
struct MemoryAccess {
    uint64_t begin;
    uint64_t end;
    MemoryAccessMode mode;
};

// A dependency-only byte-address space. These descriptors are never passed to
// a kernel or dereferenced. A common symbolic base makes pointer-offset aliases
// visible to the ordinary TensorMap lookup, including different element types.
// Large intervals are split into representable contiguous INT8 views.
class TaskDependencyAnalyzer {
public:
    bool AddTask(const std::vector<MemoryAccess> &accesses,
                 const std::vector<uint32_t> &explicit_predecessors = {}) {
        if (!Begin(explicit_predecessors)) return false;
        for (const auto &access : accesses) {
            if (!Append(access)) return Fail();
        }
        return Analyze();
    }

    bool AddTensorTask(const DepInputs &inputs) {
        if (!Begin({}) || inputs.tensor_count < 0 || inputs.explicit_dep_count < 0 ||
            (inputs.tensor_count && (!inputs.tensors || !inputs.arg_types)) ||
            (inputs.explicit_dep_count && !inputs.explicit_deps)) return Fail();
        for (int32_t i = 0; i < inputs.explicit_dep_count; ++i)
            if (!AddOwner(inputs.explicit_deps[i])) return Fail();
        for (int32_t i = 0; i < inputs.tensor_count; ++i) {
            const auto tag = inputs.arg_types[i];
            // OUTPUT must be materialized by its backend before analysis.
            if (tag == TensorArgType::OUTPUT) return Fail();
            if (inputs.tensors[i].refers_to(static_cast<const Tensor *>(nullptr))) return Fail();
            const auto &tensor = inputs.tensors[i].ref();
            if (tensor.owner_task_id.is_valid() && !AddOwner(tensor.owner_task_id)) return Fail();
            if (tag == TensorArgType::NO_DEP || tensor.manual_dep) continue;
            if (tag != TensorArgType::INPUT && tag != TensorArgType::INOUT &&
                tag != TensorArgType::OUTPUT_EXISTING) return Fail();
            const uint64_t element_bytes = get_element_size(tensor.dtype);
            if (!element_bytes || !tensor.ndims || tensor.ndims > MAX_TENSOR_DIMS) return Fail();
            uint64_t extent = 1;
            for (uint32_t axis = 0; axis < tensor.ndims; ++axis) {
                if (!tensor.shapes[axis] || !tensor.strides[axis]) return Fail();
                const uint64_t contribution = uint64_t(tensor.shapes[axis] - 1) * tensor.strides[axis];
                if (contribution > UINT64_MAX - extent) return Fail();
                extent += contribution;
            }
            if (tensor.start_offset > (UINT64_MAX - tensor.buffer.addr) / element_bytes) return Fail();
            const uint64_t begin = tensor.buffer.addr + tensor.start_offset * element_bytes;
            if (extent > (UINT64_MAX - begin) / element_bytes) return Fail();
            const auto mode = tag == TensorArgType::INPUT ? MemoryAccessMode::Read :
                tag == TensorArgType::INOUT ? MemoryAccessMode::ReadWrite : MemoryAccessMode::Write;
            if (!Append({begin, begin + extent * element_bytes, mode})) return Fail();
        }
        return Analyze();
    }

    void Reset() {
        if (writers_.num_buckets) writers_.reset();
        if (readers_.num_buckets) readers_.reset();
        predecessors_.clear();
        marks_.clear();
        valid_ = true;
    }
    uint32_t TaskCount() const { return static_cast<uint32_t>(predecessors_.size()); }
    const std::vector<uint32_t> *Predecessors(uint32_t id) const {
        return valid_ && id < predecessors_.size() ? &predecessors_[id] : nullptr;
    }
    bool valid() const { return valid_; }

private:
    bool Begin(const std::vector<uint32_t> &explicit_predecessors) {
        if (!valid_ || predecessors_.size() >= INT32_MAX) return Fail();
        const auto id = TaskCount();
        marks_.resize(id, UINT32_MAX);
        parents_.clear();
        tensors_.clear();
        tags_.clear();
        for (auto parent : explicit_predecessors) {
            if (parent >= id) return Fail();
            AddParent(parent);
        }
        return true;
    }
    void AddParent(uint32_t parent) {
        const auto id = TaskCount();
        if (parent != id && marks_[parent] != id) {
            marks_[parent] = id;
            parents_.push_back(parent);
        }
    }
    bool AddOwner(TaskId owner) {
        if (!owner.is_valid() || !owner.is_global() || owner.local_id() < 0 ||
            uint32_t(owner.local_id()) >= TaskCount()) return false;
        AddParent(static_cast<uint32_t>(owner.local_id()));
        return true;
    }
    bool Append(const MemoryAccess &access) {
        if (!access.begin || access.end <= access.begin ||
            (access.mode != MemoryAccessMode::Read && access.mode != MemoryAccessMode::Write &&
             access.mode != MemoryAccessMode::ReadWrite)) return false;
        for (uint64_t begin = access.begin; begin < access.end;) {
            const auto bytes = static_cast<uint32_t>(std::min<uint64_t>(access.end - begin, UINT32_MAX));
            Tensor tensor{};
            tensor.init_external(reinterpret_cast<void *>(uintptr_t{1}), UINT64_MAX, &bytes, 1, DataType::INT8, 0);
            tensor.start_offset = begin - 1;
            tensors_.push_back(tensor);
            tags_.push_back(access.mode == MemoryAccessMode::Read ? TensorArgType::INPUT : TensorArgType::INOUT);
            begin += bytes;
        }
        return true;
    }
    bool Analyze() {
        const auto id = TaskCount();
        if (tensors_.size() > INT32_MAX ||
            !writers_.reserve(static_cast<int32_t>(tensors_.size()), static_cast<int32_t>(id + 1)) ||
            !readers_.reserve(static_cast<int32_t>(tensors_.size()), static_cast<int32_t>(id + 1))) return Fail();
        if (refs_capacity_ < tensors_.size()) {
            refs_ = std::make_unique<TensorRef[]>(tensors_.size());
            refs_capacity_ = tensors_.size();
        }
        for (size_t i = 0; i < tensors_.size(); ++i) refs_[i] = &tensors_[i];
        const DepInputs inputs{static_cast<int32_t>(tensors_.size()), refs_.get(), tags_.data(), 0, nullptr};
        const auto emit = [&](TaskId producer) {
            if (!producer.is_global() || producer.local_id() < 0 || uint32_t(producer.local_id()) > id) return false;
            AddParent(static_cast<uint32_t>(producer.local_id()));
            return true;
        };
        // Reuse the same producer inference and output registration as ordinary
        // HBG submission. Reader tracking augments it for externally reused memory.
        if (!compute_task_fanin(inputs, writers_, false, emit)) return Fail();
        for (size_t i = 0; i < tensors_.size(); ++i) {
            if (tags_[i] == TensorArgType::INPUT) continue;
            bool okay = true;
            readers_.lookup(tensors_[i], [&](ChipTensorMapEntry &entry, OverlapStatus overlap) {
                if (!emit(entry.producer_task_id)) { okay = false; return false; }
                if (overlap == OverlapStatus::COVERED) readers_.remove_entry(entry);
                return true;
            });
            if (!okay) return Fail();
        }
        const auto task = TaskId::make_global(static_cast<int32_t>(id));
        register_task_outputs(inputs, task, writers_, false);
        for (size_t i = 0; i < tensors_.size(); ++i)
            if (tags_[i] == TensorArgType::INPUT) readers_.insert(tensors_[i], task);
        std::sort(parents_.begin(), parents_.end());
        predecessors_.push_back(parents_);
        return true;
    }
    bool Fail() { valid_ = false; return false; }
    bool valid_ = true;
    ChipTensorMap writers_, readers_;
    std::vector<Tensor> tensors_;
    std::vector<TensorArgType> tags_;
    std::unique_ptr<TensorRef[]> refs_;
    size_t refs_capacity_ = 0;
    std::vector<uint32_t> marks_, parents_;
    std::vector<std::vector<uint32_t>> predecessors_;
};

}  // namespace simpler::hbg
