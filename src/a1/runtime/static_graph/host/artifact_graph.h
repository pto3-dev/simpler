/* Copyright (c) PyPTO Contributors.
 * SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
 */
// Included after the native A1 runtime types. Host orchestration records once;
// its prepared native CANN launches are subsequently captured by the caller.
#include <cstdarg>
#include <deque>
#include <sys/mman.h>
#include <unistd.h>
#include <dlfcn.h>
#include "host_build_graph/host/orchestration/orchestration_api.h"

namespace simpler::a1 {

constexpr char kArtifactAbi[] = "a1.host_build_graph.v1";

struct RecordingContext {
    // The shared orchestration interface requires this exact prefix.
    OrchContext interface{};
    Context *owner = nullptr;
    Run *run = nullptr;
    std::deque<simpler::hbg::Tensor> tensors;
    int scopes = 0;
};
static_assert(std::is_standard_layout_v<RecordingContext>);
static_assert(offsetof(RecordingContext, interface) == 0);

RecordingContext &Recording(OrchContext *ctx) {
    Require(ctx != nullptr);
    return *reinterpret_cast<RecordingContext *>(ctx);
}

ChipTensor Boundary(const simpler::hbg::Tensor &source) {
    ChipTensor result{};
    result.buffer = source.buffer;
    result.start_offset = source.start_offset;
    result.ndims = source.ndims;
    result.dtype = source.dtype;
    result.address_space = source.address_space;
    result.transfer = TensorTransfer::NONE;
    for (uint32_t i = 0; i < source.ndims; ++i) {
        result.shapes[i] = source.shapes[i];
        result.strides[i] = source.strides[i];
    }
    ValidateTensor(result);
    return result;
}

simpler::hbg::Tensor Adopt(const ChipTensor &source) {
    ValidateTensor(source);
    simpler::hbg::Tensor result{};
    result.init_external(reinterpret_cast<void *>(source.buffer.addr), source.buffer.size,
                         source.shapes, source.ndims, source.dtype, 0);
    result.start_offset = source.start_offset;
    for (uint32_t i = 0; i < source.ndims; ++i) result.strides[i] = source.strides[i];
    result.extent_elem_cache = 1;
    result.is_contiguous = true;
    uint64_t stride = 1;
    for (int32_t i = int32_t(source.ndims) - 1; i >= 0; --i) {
        result.extent_elem_cache += uint64_t(source.shapes[i] - 1) * source.strides[i];
        result.is_contiguous = result.is_contiguous && source.strides[i] == stride;
        stride *= source.shapes[i];
    }
    return result;
}

// A vLLM graph may reveal its input addresses during capture. Prepare these
// small immutable descriptors on the worker's separate stream and wait for
// that stream before returning. No metadata upload enters the replay graph.
void PublishOnWorkerStream(aclrtStream stream, void *destination, const void *source,
                           size_t bytes, const char *operation) {
    void *buffer = nullptr;
    Check(aclrtMallocHost(&buffer, bytes), "allocate pinned graph binding");
    std::unique_ptr<void, decltype(&aclrtFreeHost)> pinned(buffer, &aclrtFreeHost);
    std::memcpy(pinned.get(), source, bytes);
    Check(aclrtMemcpyAsync(destination, bytes, pinned.get(), bytes, ACL_MEMCPY_HOST_TO_DEVICE, stream),
          operation);
    Check(aclrtSynchronizeStream(stream), "complete graph binding upload");
}

// Every descriptor is converted by field; HBG and native A1/TMR tensors have
// different layouts despite both occupying 128 bytes.
void PublishLaunch(aclrtStream stream, PreparedLaunch &launch, const std::vector<ChipTensor> &boundary,
                   const std::vector<uint64_t> &scalars) {
    const auto tensors = EncodeNativeDescriptors(boundary);
    const size_t bytes = tensors.size();
    if (bytes) {
        Check(aclrtMalloc(&launch.descriptors, bytes, ACL_MEM_MALLOC_NORMAL_ONLY), "allocate leaf descriptors");
        launch.descriptor_bytes = bytes;
        PublishOnWorkerStream(stream, launch.descriptors, tensors.data(), bytes, "publish leaf descriptors");
    }
    std::vector<uint64_t> slots;
    for (size_t i = 0; i < boundary.size(); ++i)
        slots.push_back(reinterpret_cast<uint64_t>(launch.descriptors) + i * NativeDescriptorBytes());
    slots.insert(slots.end(), scalars.begin(), scalars.end());
    Require(!slots.empty());
    launch.slot_bytes = slots.size() * sizeof(uint64_t);
    Check(aclrtMalloc(&launch.slots, launch.slot_bytes, ACL_MEM_MALLOC_NORMAL_ONLY), "allocate leaf slots");
    PublishOnWorkerStream(stream, launch.slots, slots.data(), launch.slot_bytes, "publish leaf slots");
}

// Each prepared run owns its storage until its captured launches are released.
void *AllocateArtifactTemporary(Run &run, size_t bytes) {
    constexpr size_t kPage = size_t{2} << 20;
    constexpr size_t kAlignment = 512;
    if (!run.graph || bytes < 256 * 1024) {
        void *value = nullptr;
        Check(aclrtMalloc(&value, bytes, ACL_MEM_MALLOC_NORMAL_ONLY), "allocate intermediate");
        try { run.temporaries.push_back(value); }
        catch (...) { aclrtFree(value); throw; }
        return value;
    }
    Require(bytes <= SIZE_MAX - (kPage - 1));
    const size_t extent = (bytes + kAlignment - 1) & ~(kAlignment - 1);
    auto *best = static_cast<TemporarySlab *>(nullptr);
    for (auto &slab : run.temporary_slabs) {
        const size_t remaining = slab.capacity - slab.used;
        if (remaining >= extent && (!best || remaining < best->capacity - best->used)) best = &slab;
    }
    if (!best) {
        const size_t capacity = (bytes + kPage - 1) & ~(kPage - 1);
        void *address = nullptr;
        Check(aclrtMalloc(&address, capacity, ACL_MEM_MALLOC_HUGE_ONLY), "allocate huge graph temporary slab");
        try { run.temporary_slabs.push_back({address, 0, capacity}); }
        catch (...) { aclrtFree(address); throw; }
        best = &run.temporary_slabs.back();
    }
    auto *value = static_cast<uint8_t *>(best->address) + best->used;
    best->used += extent;
    return value;
}

TaskOutputTensors Materialize(RecordingContext &recording, const CoreTaskArgs &args,
                             std::vector<ChipTensor> *boundary, TaskId creator = TaskId::invalid()) {
    Require(!args.has_error());
    TaskOutputTensors outputs;
    for (int32_t i = 0; i < args.tensor_count(); ++i) {
        const simpler::hbg::Tensor *tensor = nullptr;
        if (args.tag(i) == TensorArgType::OUTPUT) {
            const auto &info = args.tensor(i).create_info();
            const size_t bytes = info.buffer_size_bytes();
            Require(bytes > 0);
            void *buffer = AllocateArtifactTemporary(*recording.run, bytes);
            recording.tensors.emplace_back();
            init_tensor_from_create_info(recording.tensors.back(), info, buffer, bytes);
            recording.tensors.back().owner_task_id = creator;
            tensor = &recording.tensors.back();
            outputs.materialize_output(*tensor);
        } else {
            tensor = &args.tensor(i).ref();
        }
        auto resolved = Boundary(*tensor);
        if (boundary) boundary->push_back(resolved);
    }
    return outputs;
}

void RecordDependencies(RecordingContext &recording, const CoreTaskArgs &args,
                        const std::vector<ChipTensor> &boundary, uint32_t blocks) {
    auto &builder = recording.run->dependency_builder;
    std::vector<simpler::hbg::Tensor> tensors;
    tensors.reserve(boundary.size());
    std::unique_ptr<TensorRef[]> references(new TensorRef[boundary.size()]);
    std::vector<TensorArgType> types;
    types.reserve(boundary.size());
    for (size_t i = 0; i < boundary.size(); ++i) {
        const auto tag = args.tag(static_cast<int32_t>(i));
        tensors.push_back(Adopt(boundary[i]));
        if (tag != TensorArgType::OUTPUT) {
            const auto &source = args.tensor(static_cast<int32_t>(i)).ref();
            tensors.back().owner_task_id = source.owner_task_id;
            tensors.back().manual_dep = source.manual_dep;
        }
        references[i] = &tensors.back();
        types.push_back(tag == TensorArgType::OUTPUT ? TensorArgType::OUTPUT_EXISTING : tag);
    }
    const DepInputs inputs{static_cast<int32_t>(tensors.size()), references.get(), types.data(),
                          static_cast<int32_t>(args.explicit_dep_count()), args.explicit_deps_data()};
    Require(builder.AddTensorTask(inputs, blocks, args.allow_early_resolve()));
}

TaskOutputTensors RecordSubmit(OrchContext *ctx, const MixedKernels &mixed, const CoreTaskArgs &args) {
    auto &recording = Recording(ctx);
    Require(args.predicate().op == PredicateOp::NONE, PTO_RUNTIME_ERR_UNSUPPORTED);
    Require(!args.launch_spec.require_sync_start(), PTO_RUNTIME_ERR_UNSUPPORTED);
    int32_t id = -1;
    for (int32_t candidate : {mixed.aic_kernel_id, mixed.aiv0_kernel_id, mixed.aiv1_kernel_id}) {
        if (candidate == INVALID_KERNEL_ID) continue;
        Require(id < 0, PTO_RUNTIME_ERR_UNSUPPORTED);  // A1 has one coupled native entry.
        id = candidate;
    }
    const auto found = recording.run->callable->leaves.find(id);
    Require(found != recording.run->callable->leaves.end());
    auto &leaf = *found->second;
    Require(size_t(args.tensor_count()) == leaf.signature.size());
    for (int32_t i = 0; i < args.tensor_count(); ++i) {
        const auto tag = args.tag(i);
        const auto expected = leaf.signature[i];
        Require(expected != ArgDirection::SCALAR);
        Require(expected == ArgDirection::INOUT ||
                (expected == ArgDirection::IN && (tag == TensorArgType::INPUT || tag == TensorArgType::NO_DEP)) ||
                (expected == ArgDirection::OUT && (tag == TensorArgType::OUTPUT || tag == TensorArgType::OUTPUT_EXISTING)));
    }
    const int blocks = args.launch_spec.block_num();
    Require(blocks > 0 && blocks <= 65535);
    std::vector<ChipTensor> boundary;
    const auto task_id = TaskId::make_global(int32_t(recording.run->dependency_builder.TaskCount()));
    auto outputs = Materialize(recording, args, &boundary, task_id);
    for (const auto &tensor : boundary) Require(tensor.is_contiguous(), PTO_RUNTIME_ERR_UNSUPPORTED);
    std::vector<uint64_t> scalars(args.scalar_count());
    args.pack_scalars(scalars.data());
    recording.run->launches.emplace_back();
    auto &launch = recording.run->launches.back();
    launch.inputs.resize(boundary.size());
    for (size_t i = 0; i < boundary.size(); ++i) {
        if (leaf.signature[i] != ArgDirection::IN) continue;
        const auto &t = boundary[i];
        const auto element = get_element_size(t.dtype);
        size_t bytes = element;
        for (uint32_t axis = 0; axis < t.ndims; ++axis) bytes *= t.shapes[axis];
        launch.inputs[i] = {t.buffer.addr + t.start_offset * element, bytes, t.dtype};
    }
    launch.function_id = id;
    launch.kernel = leaf.kernel;
    launch.blocks = blocks;
    RecordDependencies(recording, args, boundary, blocks);
    PublishLaunch(recording.owner->stream, launch, boundary, scalars);
    outputs.set_task_id(task_id);
    return outputs;
}

TaskOutputTensors RecordAlloc(OrchContext *ctx, const CoreTaskArgs &args) {
    for (int32_t i = 0; i < args.tensor_count(); ++i) Require(args.tag(i) == TensorArgType::OUTPUT);
    Require(args.scalar_count() == 0);
    return Materialize(Recording(ctx), args, nullptr);
}
void RecordScopeBegin(OrchContext *ctx) { ++Recording(ctx).scopes; }
void RecordScopeEnd(OrchContext *ctx) { --Recording(ctx).scopes; }
void RecordDone(OrchContext *) {}
bool RecordFatal(OrchContext *) { return false; }
void RecordReport(OrchContext *, int32_t, const char *, const char *, ...) { throw Refused{PTO_RUNTIME_ERR_UNSUPPORTED}; }
void RecordLog(const char *, const char *, ...) {}
int32_t RecordClusters(OrchContext *) { return 8; }
int32_t RecordAiv(OrchContext *) { return 8; }
uint64_t RejectRead(OrchContext *, const simpler::hbg::Tensor &, uint32_t, const uint32_t[]) {
    throw Refused{PTO_RUNTIME_ERR_UNSUPPORTED};
}
void RejectWrite(OrchContext *, const simpler::hbg::Tensor &, uint32_t, const uint32_t[], uint64_t) {
    throw Refused{PTO_RUNTIME_ERR_UNSUPPORTED};
}
TaskOutputTensors RejectDummy(OrchContext *, const CoreTaskArgs &) { throw Refused{PTO_RUNTIME_ERR_UNSUPPORTED}; }
GraphScopeResult RejectGraph(OrchContext *, uint64_t, const GraphTaskArgs &) { throw Refused{PTO_RUNTIME_ERR_UNSUPPORTED}; }
bool RejectPrepare(OrchContext *, void *, const GraphTaskArgs &) { throw Refused{PTO_RUNTIME_ERR_UNSUPPORTED}; }
void RejectAbort(OrchContext *, void *) { throw Refused{PTO_RUNTIME_ERR_UNSUPPORTED}; }
bool RejectEnd(OrchContext *) { throw Refused{PTO_RUNTIME_ERR_UNSUPPORTED}; }
void RejectCommit(OrchContext *) {}
bool RejectStart(OrchContext *, const GraphTaskArgs &, void *) { throw Refused{PTO_RUNTIME_ERR_UNSUPPORTED}; }
void RejectWait(OrchContext *) {}

const OrchOps &RecordingOps() {
    static const OrchOps ops{RecordSubmit, RecordScopeBegin, RecordScopeEnd, RecordDone, RecordFatal, RecordReport,
        RecordLog, RecordLog, RecordLog, RecordLog, RecordLog, RejectRead, RejectWrite, RecordAlloc, RejectDummy,
        RecordClusters, RecordAiv, RejectGraph, RejectPrepare, RejectAbort, RejectEnd, RejectCommit, nullptr,
        RejectStart, RejectWait};
    return ops;
}

void PrepareArtifact(Context &ctx, Run &run, const ChipStorageTaskArgs &args) {
    simpler::hbg::EntryArgsStorage storage;
    for (int32_t i = 0; i < args.tensor_count(); ++i) storage.add_tensor(Adopt(args.tensor(i)));
    for (int32_t i = 0; i < args.scalar_count(); ++i) storage.add_scalar(args.scalar(i));
    ChipTaskArgs entry;
    entry.create_from_entry_storage(storage);
    RecordingContext recording{};
    recording.interface.ops = &RecordingOps();
    recording.interface.pending_scope_mode = ScopeMode::AUTO;
    recording.owner = &ctx;
    recording.run = &run;
    using ConfigFunction = OrchestrationConfig (*)(const ChipTaskArgs &);
    auto configure = reinterpret_cast<ConfigFunction>(dlsym(run.callable->library, "aicpu_orchestration_config"));
    Require(configure != nullptr);
    const auto config = configure(entry);
    Require(config.expected_arg_count == args.tensor_count() + args.scalar_count());
    run.callable->bind(&recording.interface);
    try { run.callable->entry(entry); }
    catch (...) { run.callable->bind(nullptr); throw; }
    run.callable->bind(nullptr);
    Require(recording.scopes == 0 && !run.launches.empty());
    Require(run.dependency_builder.Freeze(run.dependency_plan) &&
            run.dependency_plan.tasks.size() == run.launches.size());
}

void RegisterArtifact(Callable &target, const ChipCallable &source) {
    Require(source.child_count() > 0 && source.child_count() <= CHIP_MAX_CHILDREN);
    // Private memfd avoids filename races and avoids exposing untrusted files.
    const int fd = memfd_create("pypto-a1-orchestration", MFD_CLOEXEC);
    Require(fd >= 0, PTO_RUNTIME_ERR_INTERNAL);
    try {
        const auto *data = static_cast<const uint8_t *>(source.binary_data());
        size_t offset = 0;
        while (offset < source.binary_size()) {
            const auto n = write(fd, data + offset, source.binary_size() - offset);
            Require(n > 0, PTO_RUNTIME_ERR_INTERNAL);
            offset += size_t(n);
        }
        const auto path = "/proc/self/fd/" + std::to_string(fd);
        target.library = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!target.library) throw std::runtime_error(dlerror());
        target.bind = reinterpret_cast<void (*)(OrchContext *)>(dlsym(target.library, "framework_bind_orch_context"));
        target.entry = reinterpret_cast<void (*)(const ChipTaskArgs &)>(dlsym(target.library, source.func_name()));
        Require(target.bind && target.entry);
        // Retain fd: dlopen caches by path as well as inode. Closing and reusing
        // its number could alias another callable to this orchestration object.
        target.library_fd = fd;
        for (int32_t i = 0; i < source.child_count(); ++i) {
            const auto &child = source.child(i);
            const int id = source.child_func_id(i);
            Require(id >= 0 && !target.leaves.count(id));
            Require(child.binary_size() >= 64 && std::memcmp(child.binary_data(), "\177ELF", 4) == 0);
            auto leaf = std::make_unique<Callable>();
            const auto *binary = static_cast<const uint8_t *>(child.binary_data());
            leaf->image.assign(binary, binary + child.binary_size());
            for (int j = 0; j < child.sig_count(); ++j) leaf->signature.push_back(child.sig(j));
            rtDevBinary_t image{}; image.magic = RT_DEV_BINARY_MAGIC_ELF;
            image.data = leaf->image.data(); image.length = leaf->image.size();
            Check(rtRegisterAllKernel(&image, &leaf->kernel), "register artifact leaf");
            target.leaves.emplace(id, std::move(leaf));
        }
    } catch (...) {
        if (target.library_fd < 0) close(fd);
        throw;
    }
}

}  // namespace simpler::a1
