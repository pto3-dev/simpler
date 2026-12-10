/* Copyright (c) PyPTO Contributors.
 * SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
 */
// A1 static device roots use the canonical ChipCallable and ChipStorageTaskArgs
// ABI. Their binary is a linked CANN ELF, not an AICPU orchestration shared
// object. Prepared artifacts may opt into owned AICPU dependency dispatch;
// unsupported orchestration capabilities are rejected.
#include <dlfcn.h>
#include <unistd.h>
#include <acl/acl.h>
#include <runtime/rt.h>
#include <runtime/rt_model.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "call_config.h"
#include "callable.h"
#include "native_run_storage_tag.h"
#include "runtime_c_api.h"
#include "task_args.h"
#include "native_tensor_adapter.h"
#include "peer_window.h"
#include "../../host_build_graph/runtime/dependency_plan_adapter.h"
#include "../../host_build_graph/runtime/dependency_plan_group.h"
#include "../../host_build_graph/runtime/dependency_mailbox.h"
#include "../../per_core/runtime/core_task_dag_wire.h"
#include "aicpu_loader/host/load_aicpu_op.h"

struct OrchContext;
struct ChipTaskArgs;

namespace simpler::a1 {

constexpr char kStaticRootAbi[] = "a1.static_graph.v1";
constexpr char kLeasedRootAbi[] = "a1.per_core.leased.v2";

struct Context;

struct Callable {
    uint32_t per_core_command_version = 1;
    std::vector<uint8_t> image;
    std::vector<ArgDirection> signature;
    void *kernel = nullptr;
    size_t bindings = 0;
    void *library = nullptr;
    int library_fd = -1;
    void (*bind)(OrchContext *) = nullptr;
    void (*entry)(const ChipTaskArgs &) = nullptr;
    std::unordered_map<int32_t, std::unique_ptr<Callable>> leaves;
    ~Callable() {
        if (kernel) (void)rtDevBinaryUnRegister(kernel);
        if (library) (void)dlclose(library);
        if (library_fd >= 0) (void)close(library_fd);
    }
};

struct GraphInputSpan {
    uint64_t address = 0;
    size_t bytes = 0;
    DataType dtype{};
};

struct PreparedLaunch {
    std::vector<GraphInputSpan> inputs;
    A1PeerWindow *exchange = nullptr;
    GraphInputSpan send, receive;
    uint32_t exchange_timeout = 0;
    int32_t function_id = -1;
    void *kernel = nullptr;
    void *descriptors = nullptr;
    void *slots = nullptr;
    size_t descriptor_bytes = 0;
    size_t slot_bytes = 0;
    uint32_t blocks = 1;
};

struct HostCopyback {
    void *host = nullptr;
    void *device = nullptr;
    size_t bytes = 0;
};

struct DependencyExecution;
struct DependencyDispatchSession;

struct TemporarySlab {
    void *address;
    size_t used;
    size_t capacity;
};

struct Run {
    Context *owner = nullptr;
    Callable *callable = nullptr;
    void *descriptors = nullptr;
    void *slots = nullptr;
    size_t descriptor_bytes = 0;
    size_t slot_bytes = 0;
    aclrtStream last_stream = nullptr;
    aclrtEvent completion = nullptr;
    bool graph = false;
    bool captured = false;
    bool launched = false;
    uint32_t parents = 0;
    bool has_peer_exchange = false;
    std::vector<Run *> children;
    std::vector<PreparedLaunch> launches;
    std::unique_ptr<DependencyExecution> dependency;
    DependencyPlanAdapter dependency_builder;
    RecordedDependencyPlan dependency_plan;
    std::vector<void *> temporaries;
    std::vector<TemporarySlab> temporary_slabs;
    std::vector<HostCopyback> copybacks;
    bool copied_back = false;
    NativeRunDescriptor descriptor{};
};

struct RunStorage {
    uint64_t magic;
    Run *run;
};

struct Context {
    std::shared_ptr<DependencyDispatchSession> dependency_dispatch;
    std::mutex mutex;
    aclrtContext context = nullptr;
    aclrtStream stream = nullptr;
    bool borrowed = false;
    bool closed = false;
    int device = -1;
    std::unordered_map<int32_t, std::unique_ptr<Callable>> callables;
    std::unordered_set<Run *> runs;
    std::unordered_map<void *, size_t> allocations;
};

void Check(int status, const char *operation) {
    if (status != 0) throw std::runtime_error(std::string(operation) + ": " + std::to_string(status));
}

// No C++ exception may cross the C ABI. Preserve the specific admission errors.
struct Refused {
    int code;
};

void Require(bool valid, int code = PTO_RUNTIME_ERR_INVALID_ARGUMENT) {
    if (!valid) throw Refused{code};
}

template <typename Action> int Invoke(Action action) noexcept {
    try {
        action();
        return 0;
    } catch (const Refused &error) {
        return error.code;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "[A1 runtime] %s\n", error.what());
        return PTO_RUNTIME_ERR_INTERNAL;
    }
}

Context &Get(DeviceContextHandle handle) {
    Require(handle != nullptr);
    return *static_cast<Context *>(handle);
}

void ValidateContext(Context &ctx) {
    Require(ctx.context && !ctx.closed, PTO_RUNTIME_ERR_INVALID_STATE);
    aclrtContext current = nullptr;
    Check(aclrtGetCurrentContext(&current), "get current context");
    Require(current == ctx.context, PTO_RUNTIME_ERR_INVALID_STATE);
}

Run &GetRun(Context &ctx, RuntimeHandle storage) {
    Require(storage != nullptr);
    auto *carrier = static_cast<RunStorage *>(storage);
    Require(carrier->magic == kNativeRunContextMagic && carrier->run, PTO_RUNTIME_ERR_INVALID_STATE);
    Require(ctx.runs.count(carrier->run) != 0, PTO_RUNTIME_ERR_INVALID_STATE);
    return *carrier->run;
}

void Initialize(Context &ctx, int device, bool borrowed) {
    Require(!ctx.context && !ctx.closed, PTO_RUNTIME_ERR_INVALID_STATE);
    if (!borrowed) {
        const int status = aclInit(nullptr);
        if (status != ACL_ERROR_REPEAT_INITIALIZE) Check(status, "initialize ACL");
        Check(aclrtSetDevice(device), "set device");
    }
    aclrtContext current = nullptr;
    int32_t current_device = -1;
    Check(aclrtGetCurrentContext(&current), "get initialization context");
    Check(aclrtGetDevice(&current_device), "get initialization device");
    const char *soc = aclrtGetSocName();
    Require(current && current_device == device && soc && std::strcmp(soc, "Ascend310P3") == 0);
    aclrtStream stream = nullptr;
    Check(aclrtCreateStream(&stream), "create owned execution stream");
    ctx.context = current;
    ctx.stream = stream;
    ctx.borrowed = borrowed;
    ctx.device = device;
}

void ValidateTensor(const ChipTensor &tensor) {
    Require(tensor.address_space == AddressSpace::DEVICE && tensor.transfer == TensorTransfer::NONE);
    Require(tensor.buffer.addr && tensor.ndims > 0 && tensor.ndims <= MAX_TENSOR_DIMS);
    const uint64_t element_bytes = get_element_size(tensor.dtype);
    Require(element_bytes > 0 && tensor.buffer.size <= UINT64_MAX - tensor.buffer.addr);
    uint64_t extent = 1;
    for (uint32_t axis = 0; axis < tensor.ndims; ++axis) {
        Require(tensor.shapes[axis] > 0 && tensor.strides[axis] > 0);
        const uint64_t span = uint64_t(tensor.shapes[axis] - 1) * tensor.strides[axis];
        Require(span <= UINT64_MAX - extent);
        extent += span;
    }
    Require(tensor.start_offset <= UINT64_MAX - extent);
    Require(tensor.start_offset + extent <= tensor.buffer.size / element_bytes);
}

#include "dependency_execution.h"

void PrepareArtifact(Context &ctx, Run &run, const ChipStorageTaskArgs &args);

void FreePrepared(Run &run) {
    if (run.dependency) { run.dependency->Close(); run.dependency.reset(); }
    for (auto &launch : run.launches) {
        if (launch.exchange) { a1_peer_window_unpin(launch.exchange); launch.exchange = nullptr; }
        if (launch.slots) Check(aclrtFree(launch.slots), "free artifact slots");
        if (launch.descriptors) Check(aclrtFree(launch.descriptors), "free artifact descriptors");
    }
    run.launches.clear();
    for (auto *buffer : run.temporaries) Check(aclrtFree(buffer), "free artifact intermediate");
    run.temporaries.clear();
    for (auto &slab : run.temporary_slabs) Check(aclrtFree(slab.address), "free graph temporary slab");
    run.temporary_slabs.clear();
    if (run.completion) {
        Check(aclrtDestroyEvent(run.completion), "destroy completion event");
        run.completion = nullptr;
    }
    if (run.slots) {
        Check(aclrtFree(run.slots), "free prepared argument slots");
        run.slots = nullptr;
        run.slot_bytes = 0;
    }
    if (run.descriptors) {
        Check(aclrtFree(run.descriptors), "free prepared tensor descriptors");
        run.descriptors = nullptr;
        run.descriptor_bytes = 0;
    }
}

void Prepare(Context &ctx, RuntimeHandle storage, int32_t id, const void *arguments,
             const CallConfig *config, const NativeRunDescriptor *descriptor, bool graph) {
    ValidateContext(ctx);
    Require(storage && arguments && config && descriptor);
    Require(reinterpret_cast<uintptr_t>(storage) % alignof(RunStorage) == 0);
    uint64_t tag = 0;
    std::memcpy(&tag, storage, sizeof(tag));
    Require(tag == 0, PTO_RUNTIME_ERR_INVALID_STATE);
    config->validate();
    Require(!config->diagnostics_any() && !config->runtime_env.any() && config->aicpu_thread_num == 0,
            PTO_RUNTIME_ERR_UNSUPPORTED);
    const auto entry = ctx.callables.find(id);
    Require(entry != ctx.callables.end(), PTO_RUNTIME_ERR_INVALID_STATE);
    auto &callable = *entry->second;
    const auto &args = *static_cast<const ChipStorageTaskArgs *>(arguments);
    Require(args.tensor_count() >= 0 && args.tensor_count() <= CHIP_MAX_TENSOR_ARGS &&
            args.scalar_count() >= 0 && args.scalar_count() <= CHIP_MAX_SCALAR_ARGS);
    Require(callable.library ? size_t(args.tensor_count()) == callable.signature.size() :
            size_t(args.tensor_count() + args.scalar_count()) == callable.signature.size());
    auto run = std::make_unique<Run>();
    run->owner = &ctx;
    run->callable = &callable;
    run->descriptor = *descriptor;
    run->graph = graph;
    try {
        ChipStorageTaskArgs resolved = args;
        std::unordered_map<uint64_t, std::pair<void *, size_t>> staging;
        std::vector<ChipTensor> tensors;
        for (int32_t i = 0; i < args.tensor_count(); ++i) {
            Require(callable.signature[i] != ArgDirection::SCALAR);
            auto &tensor = resolved.tensor(i);
            if (tensor.address_space == AddressSpace::HOST) {
                // Normal CompiledProgram eager calls use CPU carriers. Graph
                // runs must borrow already-resident DEVICE/NONE arguments.
                Require(callable.library && !graph && tensor.transfer == TensorTransfer::H2D &&
                        tensor.is_contiguous() && tensor.start_offset == 0, PTO_RUNTIME_ERR_UNSUPPORTED);
                const uint64_t host = tensor.buffer.addr;
                const size_t bytes = tensor.buffer.size;
                tensor.address_space = AddressSpace::DEVICE;
                tensor.transfer = TensorTransfer::NONE;
                ValidateTensor(tensor);
                auto found = staging.find(host);
                if (found == staging.end()) {
                    void *buffer = nullptr;
                    Check(aclrtMalloc(&buffer, bytes, ACL_MEM_MALLOC_NORMAL_ONLY), "allocate eager carrier");
                    try { run->temporaries.push_back(buffer); }
                    catch (...) { aclrtFree(buffer); throw; }
                    found = staging.emplace(host, std::make_pair(buffer, bytes)).first;
                }
                Require(found->second.second == bytes, PTO_RUNTIME_ERR_UNSUPPORTED);
                tensor.buffer.addr = reinterpret_cast<uint64_t>(found->second.first);
                if (callable.signature[i] != ArgDirection::OUT)
                    Check(aclrtMemcpy(found->second.first, bytes, reinterpret_cast<void *>(host), bytes,
                                      ACL_MEMCPY_HOST_TO_DEVICE), "stage eager input");
                if (callable.signature[i] != ArgDirection::IN)
                    run->copybacks.push_back({reinterpret_cast<void *>(host), found->second.first, bytes});
            }
            ValidateTensor(tensor);
            tensors.push_back(tensor);
        }
        if (!callable.library) for (int32_t i = 0; i < args.scalar_count(); ++i)
            Require(callable.signature[args.tensor_count() + i] == ArgDirection::SCALAR);
        Check(aclrtCreateEventExWithFlag(&run->completion, ACL_EVENT_SYNC), "create completion event");
        if (callable.library) {
            PrepareArtifact(ctx, *run, resolved);
        } else {
            const auto encoded = EncodeNativeDescriptors(tensors);
            const size_t tensor_bytes = encoded.size();
            if (tensor_bytes) {
                Check(aclrtMalloc(&run->descriptors, tensor_bytes, ACL_MEM_MALLOC_NORMAL_ONLY), "allocate descriptors");
                run->descriptor_bytes = tensor_bytes;
                Check(aclrtMemcpy(run->descriptors, tensor_bytes, encoded.data(), tensor_bytes,
                                  ACL_MEMCPY_HOST_TO_DEVICE), "publish descriptors");
            }
            std::vector<uint64_t> slots;
            for (size_t i = 0; i < tensors.size(); ++i)
                slots.push_back(reinterpret_cast<uint64_t>(run->descriptors) + i * NativeDescriptorBytes());
            for (int32_t i = 0; i < args.scalar_count(); ++i) slots.push_back(args.scalar(i));
            Require(!slots.empty());
            run->slot_bytes = slots.size() * sizeof(uint64_t);
            Check(aclrtMalloc(&run->slots, run->slot_bytes, ACL_MEM_MALLOC_NORMAL_ONLY), "allocate slots");
            Check(aclrtMemcpy(run->slots, run->slot_bytes, slots.data(), run->slot_bytes,
                              ACL_MEMCPY_HOST_TO_DEVICE), "publish slots");
        }
        ctx.runs.insert(run.get());
    } catch (...) {
        FreePrepared(*run);
        throw;
    }
    ++callable.bindings;
    new (storage) RunStorage{kNativeRunContextMagic, run.release()};
}

void CompleteHostCopies(Run &run) {
    if (run.copied_back) return;
    for (const auto &copy : run.copybacks)
        Check(aclrtMemcpy(copy.host, copy.bytes, copy.device, copy.bytes, ACL_MEMCPY_DEVICE_TO_HOST),
              "complete eager output");
    run.copied_back = true;
}

void Enqueue(Context &ctx, Run &run, aclrtStream stream) {
    ValidateContext(ctx);
    Require(stream != nullptr);
    aclmdlRICaptureStatus capture = ACL_MODEL_RI_CAPTURE_STATUS_NONE;
    if (run.graph) {
        aclmdlRI model = nullptr;
        Check(aclmdlRICaptureGetInfo(stream, &capture, &model), "query graph capture state");
        Require(capture == ACL_MODEL_RI_CAPTURE_STATUS_NONE || capture == ACL_MODEL_RI_CAPTURE_STATUS_ACTIVE,
                PTO_RUNTIME_ERR_INVALID_STATE);
    }
    if (run.last_stream && run.last_stream != stream) {
        // Completed uncaptured warmup may hand off to the capture stream.
        // A captured run stays pinned even after its warmup event is ready.
        Require(run.graph && !run.captured && run.completion, PTO_RUNTIME_ERR_INVALID_STATE);
        aclrtEventRecordedStatus status = ACL_EVENT_RECORDED_STATUS_NOT_READY;
        Check(aclrtQueryEventStatus(run.completion, &status), "validate warmup completion");
        Require(status == ACL_EVENT_RECORDED_STATUS_COMPLETE, PTO_RUNTIME_ERR_INVALID_STATE);
    }
    auto launch_one = [&](void *kernel, void *slots, uint32_t blocks) {
        uint64_t entry = reinterpret_cast<uint64_t>(slots);
        rtArgsEx_t args{};
        args.args = &entry;
        args.argsSize = sizeof(entry);
        rtTaskCfgInfo_t config{};
        config.schemMode = RT_SCHEM_MODE_BATCH;
        Check(rtKernelLaunchWithHandleV2(kernel, 0, blocks, &args, nullptr, stream, &config),
              "enqueue prepared A1 kernel");
        // Preserve the drain boundary even if a later launch in this list fails.
        run.last_stream = stream;
        run.launched = true;
    };
    if (run.dependency) {
        auto &execution = *run.dependency;
        Check(aclrtRecordEvent(execution.start, stream), "fork dependency dispatcher");
        Check(aclrtStreamWaitEvent(execution.dispatch->stream, execution.start), "wait for dependency inputs");
        uint64_t wire = reinterpret_cast<uint64_t>(execution.wire);
        execution.launched = true;
        execution.dispatch->launched = true;
        // Retain both stream drain boundaries even if a later enqueue fails.
        run.last_stream = stream;
        run.launched = true;
        Check(execution.dispatch->loader.LaunchBuiltInOp(execution.dispatch->stream, &wire, sizeof(wire), 1,
                                               host::KernelNames::RunName), "enqueue dependency dispatcher");
        launch_one(execution.root_kernel, execution.slots, execution.blocks);
        Check(aclrtRecordEvent(execution.finish, execution.dispatch->stream), "record dependency completion");
        Check(aclrtStreamWaitEvent(stream, execution.finish), "join dependency dispatcher");
    } else if (run.callable->library) {
        for (const auto &launch : run.launches) {
            if (launch.exchange) {
                run.last_stream = stream;
                run.launched = true;
                Check(a1_peer_window_exchange_tensor(launch.exchange,
                          reinterpret_cast<const void *>(launch.send.address),
                          reinterpret_cast<void *>(launch.receive.address), launch.receive.bytes,
                          stream, launch.exchange_timeout), "enqueue staged peer input");
            }
            launch_one(launch.kernel, launch.slots, launch.blocks);
        }
    } else {
        launch_one(run.callable->kernel, run.slots, 8);
    }
    run.last_stream = stream;
    run.launched = true;
    run.captured = run.captured || capture == ACL_MODEL_RI_CAPTURE_STATUS_ACTIVE;
    if (run.descriptor.accepted_state)
        __atomic_store_n(run.descriptor.accepted_state, run.descriptor.accepted_value, __ATOMIC_RELEASE);
    if (capture == ACL_MODEL_RI_CAPTURE_STATUS_NONE)
        Check(aclrtRecordEvent(run.completion, stream), "record completion boundary");
}

}  // namespace simpler::a1

#include "artifact_graph.h"
#include "chip_swimlane_wire.h"

using namespace simpler::a1;

extern "C" DeviceContextHandle create_device_context() {
    try { return new Context; } catch (...) { return nullptr; }
}

extern "C" const PipelineContract *get_pipeline_contract() {
    static const PipelineContract contract{PTO_PIPELINE_STATIC_ROOT_ABI_VERSION, 2, 1,
        {{PTO_PIPELINE_TASK_ARGS, PTO_PIPELINE_HOST_PER_RUN, 0},
         {PTO_PIPELINE_AICORE_STREAM, PTO_PIPELINE_EXEC_HANDLE, 0}}};
    return &contract;
}

extern "C" size_t get_runtime_size() { return sizeof(RunStorage); }
extern "C" size_t get_runtime_alignment() { return alignof(RunStorage); }

extern "C" int simpler_set_run_resource_grant_ctx(DeviceContextHandle handle, uint32_t granted) {
    return Invoke([&] { auto &ctx = Get(handle); std::lock_guard lock(ctx.mutex);
        Require(!ctx.context, PTO_RUNTIME_ERR_INVALID_STATE); Require(granted == 1, PTO_RUNTIME_ERR_UNSUPPORTED); });
}

extern "C" int simpler_init(DeviceContextHandle handle, int device, const uint8_t *, size_t,
    const uint8_t *, size_t, const uint8_t *, size_t, const CallConfig *, int sdma, const void *, uint64_t) {
    return Invoke([&] { auto &ctx = Get(handle); std::lock_guard lock(ctx.mutex);
        Require(!sdma, PTO_RUNTIME_ERR_UNSUPPORTED); Initialize(ctx, device, false); });
}

extern "C" int simpler_kernel_mode_init(DeviceContextHandle handle, int device, const uint8_t *, size_t,
    const uint8_t *, size_t, const uint8_t *, size_t, const CallConfig *config, uint64_t generation) {
    return Invoke([&] { auto &ctx = Get(handle); std::lock_guard lock(ctx.mutex);
        Require(generation && config); Require(!config->diagnostics_any(), PTO_RUNTIME_ERR_UNSUPPORTED);
        Initialize(ctx, device, true); });
}

extern "C" int simpler_validate_execution_context(DeviceContextHandle handle) {
    return Invoke([&] { ValidateContext(Get(handle)); });
}

extern "C" int simpler_validate_caller_stream(DeviceContextHandle handle, void *stream) {
    return Invoke([&] { ValidateContext(Get(handle)); Require(stream != nullptr);
        aclmdlRICaptureStatus status = ACL_MODEL_RI_CAPTURE_STATUS_NONE;
        aclmdlRI model = nullptr;
        Check(aclmdlRICaptureGetInfo(stream, &status, &model), "validate caller stream");
        Require(status == ACL_MODEL_RI_CAPTURE_STATUS_NONE, PTO_RUNTIME_ERR_UNSUPPORTED);
    });
}

extern "C" int simpler_register_callable(DeviceContextHandle handle, int32_t id, const void *blob) {
    return Invoke([&] {
        auto &ctx = Get(handle); std::lock_guard lock(ctx.mutex); ValidateContext(ctx);
        Require(blob && id >= 0 && id < 64);
        Require(ctx.runs.empty() && !ctx.callables.count(id), PTO_RUNTIME_ERR_INVALID_STATE);
        const auto &source = *static_cast<const ChipCallable *>(blob);
        const bool artifact = source.config_name_len() == sizeof(kArtifactAbi) - 1 &&
            std::memcmp(source.config_name(), kArtifactAbi, sizeof(kArtifactAbi) - 1) == 0;
        const bool static_root = source.config_name_len() == sizeof(kStaticRootAbi) - 1 &&
            std::memcmp(source.config_name(), kStaticRootAbi, sizeof(kStaticRootAbi) - 1) == 0;
        const bool leased_root = source.config_name_len() == sizeof(kLeasedRootAbi) - 1 &&
            std::memcmp(source.config_name(), kLeasedRootAbi, sizeof(kLeasedRootAbi) - 1) == 0;
        Require(artifact || ((static_root || leased_root) && source.child_count() == 0), PTO_RUNTIME_ERR_UNSUPPORTED);
        Require(source.sig_count() > 0 && source.sig_count() <= CHIP_MAX_TENSOR_ARGS);
        Require(source.binary_size() >= 64 && std::memcmp(source.binary_data(), "\177ELF", 4) == 0);
        auto callable = std::make_unique<simpler::a1::Callable>();
        callable->per_core_command_version = leased_root ? 2 : 1;
        const auto *binary = static_cast<const uint8_t *>(source.binary_data());
        callable->image.assign(binary, binary + source.binary_size());
        for (int i = 0; i < source.sig_count(); ++i) {
            const auto direction = source.sig(i);
            Require(direction == ArgDirection::IN || direction == ArgDirection::OUT ||
                    direction == ArgDirection::INOUT || direction == ArgDirection::SCALAR);
            callable->signature.push_back(direction);
        }
        if (artifact) {
            RegisterArtifact(*callable, source);
        } else {
            rtDevBinary_t image{}; image.magic = RT_DEV_BINARY_MAGIC_ELF;
            image.data = callable->image.data(); image.length = callable->image.size();
            Check(rtRegisterAllKernel(&image, &callable->kernel), "register static callable");
        }
        ctx.callables.emplace(id, std::move(callable));
    });
}

extern "C" int simpler_unregister_callable(DeviceContextHandle handle, int32_t id) {
    return Invoke([&] { auto &ctx = Get(handle); std::lock_guard lock(ctx.mutex); ValidateContext(ctx);
        Require(ctx.runs.empty(), PTO_RUNTIME_ERR_INVALID_STATE);
        const auto entry = ctx.callables.find(id);
        if (entry != ctx.callables.end()) {
            ctx.callables.erase(entry);
        }
    });
}

extern "C" int simpler_prepare_run(DeviceContextHandle handle, RuntimeHandle storage, int32_t id,
    const void *args, const CallConfig *config, const NativeRunDescriptor *descriptor) {
    return Invoke([&] { auto &ctx = Get(handle); std::lock_guard lock(ctx.mutex);
        Prepare(ctx, storage, id, args, config, descriptor, false); });
}

extern "C" int simpler_prepare_graph_segment(DeviceContextHandle handle, RuntimeHandle storage, int32_t id,
    const void *args, const CallConfig *config, const NativeRunDescriptor *descriptor) {
    return Invoke([&] { auto &ctx = Get(handle); std::lock_guard lock(ctx.mutex);
        Prepare(ctx, storage, id, args, config, descriptor, true); });
}

extern "C" int simpler_prepare_graph_run(DeviceContextHandle handle, RuntimeHandle storage) {
    return Invoke([&] { auto &ctx = Get(handle); std::lock_guard lock(ctx.mutex); ValidateContext(ctx);
        auto &run = GetRun(ctx, storage); Require(!run.launched, PTO_RUNTIME_ERR_INVALID_STATE); run.graph = true; });
}

extern "C" int simpler_enqueue_graph_run(DeviceContextHandle handle, RuntimeHandle storage, void *stream) {
    return Invoke([&] { auto &ctx = Get(handle); std::lock_guard lock(ctx.mutex);
        auto &run = GetRun(ctx, storage); Require(run.graph, PTO_RUNTIME_ERR_INVALID_STATE); Enqueue(ctx, run, stream); });
}

extern "C" int simpler_prepare_chip_swimlane(DeviceContextHandle handle, RuntimeHandle storage,
    const CallConfig *config, uint64_t *address, uint64_t *bytes) {
    return Invoke([&] {
        auto &ctx = Get(handle);
        std::lock_guard lock(ctx.mutex);
        ValidateContext(ctx);
        Require(config && address && bytes);
        config->validate();
        Require(config->enable_chip_swimlane == 4 && !config->enable_dump_args &&
                !config->enable_pmu && !config->enable_scope_stats && !config->runtime_env.any() &&
                config->aicpu_thread_num == 0, PTO_RUNTIME_ERR_UNSUPPORTED);
        auto &run = GetRun(ctx, storage);
        Require(run.graph && !run.launched && !run.captured && run.dependency,
                PTO_RUNTIME_ERR_INVALID_STATE);
        auto &execution = *run.dependency;
        Require(!execution.swimlane, PTO_RUNTIME_ERR_INVALID_STATE);
        per_core::GmDagHeader dag;
        Check(aclrtMemcpy(&dag, sizeof(dag), execution.wire, sizeof(dag), ACL_MEMCPY_DEVICE_TO_HOST),
              "read swimlane owner");
        Require(per_core::ValidGmDagHeader(&dag) && dag.chip_swimlane == 0,
                PTO_RUNTIME_ERR_UNSUPPORTED);
        per_core::SwimlaneHeader profile;
        profile.nodes = dag.node_count;
        profile.parts = dag.part_count;
        profile.cores = dag.core_count;
        profile.capacity = per_core::SwimlaneBytes(profile.nodes, profile.parts);
        std::vector<uint8_t> host(profile.capacity, 0);
        std::memcpy(host.data(), &profile, sizeof(profile));
        void *device = nullptr;
        Check(aclrtMalloc(&device, profile.capacity, ACL_MEM_MALLOC_NORMAL_ONLY), "allocate chip swimlane");
        try {
            Check(aclrtMemcpy(device, profile.capacity, host.data(), profile.capacity, ACL_MEMCPY_HOST_TO_DEVICE),
                  "initialize chip swimlane");
            const auto pointer = reinterpret_cast<uint64_t>(device);
            Check(aclrtMemcpy(static_cast<uint8_t *>(execution.wire) + offsetof(per_core::GmDagHeader, chip_swimlane),
                             sizeof(pointer), &pointer, sizeof(pointer), ACL_MEMCPY_HOST_TO_DEVICE),
                  "bind chip swimlane");
        } catch (...) {
            aclrtFree(device);
            throw;
        }
        execution.swimlane = device;
        execution.swimlane_bytes = profile.capacity;
        *address = reinterpret_cast<uint64_t>(device);
        *bytes = profile.capacity;
    });
}

extern "C" int simpler_static_graph_binding(DeviceContextHandle handle, RuntimeHandle storage,
                                             uint64_t *slots, uint32_t *cores) {
    return Invoke([&] { auto &ctx = Get(handle); std::lock_guard lock(ctx.mutex); ValidateContext(ctx);
        auto &run = GetRun(ctx, storage); Require(run.graph && slots && cores);
        Require(!run.callable->library, PTO_RUNTIME_ERR_UNSUPPORTED);
        *slots = reinterpret_cast<uint64_t>(run.slots); *cores = 8;
    });
}

extern "C" int simpler_bind_peer_graph_input(DeviceContextHandle handle, RuntimeHandle storage,
    uint64_t window, uint64_t received, uint64_t bytes, uint32_t source_arg, uint32_t timeout_ms) {
    return Invoke([&] {
        auto &ctx = Get(handle);
        std::lock_guard lock(ctx.mutex);
        ValidateContext(ctx);
        auto &run = GetRun(ctx, storage);
        Require(window && received && bytes && timeout_ms);
        Require(run.graph && run.callable->library && !run.launched && !run.parents &&
                run.children.empty() && !run.dependency, PTO_RUNTIME_ERR_INVALID_STATE);
        PreparedLaunch *consumer = nullptr;
        GraphInputSpan dst{};
        for (auto &launch : run.launches) {
            for (const auto &input : launch.inputs) {
                if (input.address != received) continue;
                Require(!consumer && input.bytes == bytes && !launch.exchange);
                consumer = &launch;
                dst = input;
            }
        }
        Require(consumer && source_arg < consumer->inputs.size());
        const auto src = consumer->inputs[source_arg];
        Require(src.address && src.bytes == bytes && src.dtype == dst.dtype &&
                (src.address + bytes <= received || received + bytes <= src.address));
        auto *peer = reinterpret_cast<A1PeerWindow *>(window);
        Check(a1_peer_window_pin(peer, bytes), "pin staged peer window");
        consumer->send = src;
        consumer->receive = dst;
        consumer->exchange_timeout = timeout_ms;
        consumer->exchange = peer;
        run.has_peer_exchange = true;
    });
}

extern "C" int simpler_recorded_graph_plan(DeviceContextHandle handle, RuntimeHandle storage,
                                            SimplerRecordedGraphPlan *snapshot) {
    return Invoke([&] { auto &ctx = Get(handle); std::lock_guard lock(ctx.mutex); ValidateContext(ctx);
        auto &run = GetRun(ctx, storage);
        Require(run.graph && snapshot && snapshot->version == SIMPLER_RECORDED_GRAPH_PLAN_VERSION &&
                snapshot->reserved == 0);
        Require(run.callable->library != nullptr, PTO_RUNTIME_ERR_UNSUPPORTED);
        const auto &plan = run.dependency_plan;
        Require(plan.tasks.size() == run.launches.size() && plan.tasks.size() <= UINT32_MAX &&
                plan.edges.size() <= UINT32_MAX, PTO_RUNTIME_ERR_INVALID_STATE);
        snapshot->task_count = static_cast<uint32_t>(plan.tasks.size());
        snapshot->edge_count = static_cast<uint32_t>(plan.edges.size());
        if (!snapshot->tasks && !snapshot->edges && !snapshot->task_capacity && !snapshot->edge_capacity) return;
        Require(snapshot->task_capacity >= snapshot->task_count && snapshot->edge_capacity >= snapshot->edge_count &&
                (!snapshot->task_count || snapshot->tasks) && (!snapshot->edge_count || snapshot->edges));
        for (uint32_t i = 0; i < snapshot->task_count; ++i) {
            const auto &task = plan.tasks[i];
            const auto &launch = run.launches[i];
            Require(task.block_count == launch.blocks && !task.predicated, PTO_RUNTIME_ERR_INVALID_STATE);
            snapshot->tasks[i] = {reinterpret_cast<uint64_t>(launch.slots), launch.function_id,
                                  launch.blocks, task.fanout_begin, task.fanout_count,
                                  task.wait_count, task.allow_early_resolve};
        }
        if (!plan.edges.empty()) std::copy(plan.edges.begin(), plan.edges.end(), snapshot->edges);
    });
}

extern "C" int simpler_prepare_dependency_graph(DeviceContextHandle handle, RuntimeHandle storage,
    const void *root_image, uint64_t root_bytes, const int32_t *functions, uint32_t function_count,
    const void *dispatcher, uint64_t dispatcher_bytes, const void *inner, uint64_t inner_bytes,
    uint64_t *wire_address, uint64_t *wire_bytes) {
    return Invoke([&] { auto &ctx = Get(handle); std::lock_guard lock(ctx.mutex); ValidateContext(ctx);
        Require(wire_address && wire_bytes);
        auto &run = GetRun(ctx, storage);
        auto execution = PrepareDependencyExecution(ctx, run, root_image, root_bytes, functions, function_count,
                                                     dispatcher, dispatcher_bytes, inner, inner_bytes);
        *wire_address = reinterpret_cast<uint64_t>(execution->wire);
        *wire_bytes = execution->wire_bytes;
        run.dependency = std::move(execution);
    });
}

static int PrepareDependencyGraphGroupImpl(DeviceContextHandle handle, RuntimeHandle storage,
    const SimplerDependencyGraphFragment *fragments, uint32_t fragment_count, uint32_t function_count,
    const void *dispatcher, uint64_t dispatcher_bytes, const void *inner, uint64_t inner_bytes,
    uint64_t *wire_address, uint64_t *wire_bytes, const uint32_t *logical_task_kinds, bool per_core) {
    return Invoke([&] { auto &ctx = Get(handle); std::lock_guard lock(ctx.mutex); ValidateContext(ctx);
        Require(wire_address && wire_bytes && function_count > 0 &&
                function_count <= kDependencyMailboxMaxTasks && (!per_core || logical_task_kinds));
        if (per_core)
            for (uint32_t function = 0; function < function_count; ++function) Require(logical_task_kinds[function] <= 1);
        auto &root = GetRun(ctx, storage);
        std::vector<Run *> retained;
        auto execution = PrepareDependencyGroup(ctx, root, fragments, fragment_count, function_count,
                                                 dispatcher, dispatcher_bytes, inner, inner_bytes, retained, logical_task_kinds);
        // Publication cannot allocate or fail after child ownership is committed.
        root.children = std::move(retained);
        for (auto *child : root.children) ++child->parents;
        *wire_address = reinterpret_cast<uint64_t>(execution->wire);
        *wire_bytes = execution->wire_bytes;
        root.dependency = std::move(execution);
    });
}

extern "C" int simpler_prepare_dependency_graph_group(DeviceContextHandle handle, RuntimeHandle storage,
    const SimplerDependencyGraphFragment *fragments, uint32_t fragment_count, uint32_t function_count,
    const void *dispatcher, uint64_t dispatcher_bytes, const void *inner, uint64_t inner_bytes,
    uint64_t *wire_address, uint64_t *wire_bytes) {
    return PrepareDependencyGraphGroupImpl(handle, storage, fragments, fragment_count, function_count,
        dispatcher, dispatcher_bytes, inner, inner_bytes, wire_address, wire_bytes, nullptr, false);
}

extern "C" int simpler_prepare_per_core_dependency_graph_group(DeviceContextHandle handle, RuntimeHandle storage,
    const SimplerDependencyGraphFragment *fragments, uint32_t fragment_count, uint32_t function_count,
    const uint32_t *logical_task_kinds, const void *dispatcher, uint64_t dispatcher_bytes,
    const void *inner, uint64_t inner_bytes, uint64_t *wire_address, uint64_t *wire_bytes) {
    return PrepareDependencyGraphGroupImpl(handle, storage, fragments, fragment_count, function_count,
        dispatcher, dispatcher_bytes, inner, inner_bytes, wire_address, wire_bytes, logical_task_kinds, true);
}

extern "C" int simpler_static_graph_pin_children(DeviceContextHandle handle, RuntimeHandle storage,
    const RuntimeHandle *children, uint32_t count) {
    return Invoke([&] { auto &ctx = Get(handle); std::lock_guard lock(ctx.mutex); ValidateContext(ctx);
        auto &root = GetRun(ctx, storage);
        Require(root.graph && !root.launched && root.children.empty(), PTO_RUNTIME_ERR_INVALID_STATE);
        Require(children && count > 0 && count <= 65536);
        std::unordered_set<Run *> seen;
        std::vector<Run *> retained;
        for (uint32_t i = 0; i < count; ++i) {
            auto &child = GetRun(ctx, children[i]);
            // Older-child ordering gives an acyclic ownership graph and a
            // deterministic newest-first destruction order in ChipWorker.
            Require(child.graph && child.descriptor.run_epoch < root.descriptor.run_epoch);
            if (seen.insert(&child).second) {
                Require(child.parents < UINT32_MAX, PTO_RUNTIME_ERR_INVALID_STATE);
                retained.push_back(&child);
            }
        }
        root.children = std::move(retained);
        for (auto *child : root.children) ++child->parents;
    });
}

extern "C" int simpler_launch_run_on_stream(DeviceContextHandle handle, RuntimeHandle storage,
    void *stream, RuntimeHandle predecessor) {
    return Invoke([&] { auto &ctx = Get(handle); std::lock_guard lock(ctx.mutex);
        Require(!predecessor, PTO_RUNTIME_ERR_UNSUPPORTED);
        auto &run = GetRun(ctx, storage); Require(!run.launched, PTO_RUNTIME_ERR_INVALID_STATE); Enqueue(ctx, run, stream); });
}

extern "C" int simpler_launch_run(DeviceContextHandle handle, RuntimeHandle storage) {
    return Invoke([&] { auto &ctx = Get(handle); std::lock_guard lock(ctx.mutex);
        auto &run = GetRun(ctx, storage); Require(!run.launched, PTO_RUNTIME_ERR_INVALID_STATE); Enqueue(ctx, run, ctx.stream); });
}

extern "C" int simpler_wait_run(DeviceContextHandle handle, RuntimeHandle storage) {
    return Invoke([&] { auto &ctx = Get(handle); std::lock_guard lock(ctx.mutex); ValidateContext(ctx);
        auto &run = GetRun(ctx, storage); Require(run.launched, PTO_RUNTIME_ERR_INVALID_STATE);
        Check(aclrtSynchronizeStreamWithTimeout(run.last_stream, 5000), "wait for prepared run");
        CompleteHostCopies(run); });
}

extern "C" int simpler_poll_run(DeviceContextHandle handle, RuntimeHandle storage) {
    int result = SIMPLER_NATIVE_RUN_POLL_NOT_READY;
    const int rc = Invoke([&] { auto &ctx = Get(handle); std::lock_guard lock(ctx.mutex); ValidateContext(ctx);
        auto &run = GetRun(ctx, storage);
        Require(run.launched && run.completion, PTO_RUNTIME_ERR_INVALID_STATE);
        aclrtEventRecordedStatus status = ACL_EVENT_RECORDED_STATUS_NOT_READY;
        Check(aclrtQueryEventStatus(run.completion, &status), "query completion boundary");
        if (status == ACL_EVENT_RECORDED_STATUS_COMPLETE) CompleteHostCopies(run);
        result = status == ACL_EVENT_RECORDED_STATUS_COMPLETE ?
            SIMPLER_NATIVE_RUN_POLL_COMPLETE : SIMPLER_NATIVE_RUN_POLL_NOT_READY;
    });
    return rc == 0 ? result : rc;
}

extern "C" size_t get_run_stream_set_create_count(DeviceContextHandle handle) {
    return handle && static_cast<Context *>(handle)->stream ? 1 : 0;
}

extern "C" int simpler_finalize_run(DeviceContextHandle handle, RuntimeHandle storage) {
    return Invoke([&] { auto &ctx = Get(handle); std::lock_guard lock(ctx.mutex); ValidateContext(ctx);
        auto &run = GetRun(ctx, storage);
        Require(run.parents == 0, PTO_RUNTIME_ERR_INVALID_STATE);
        // The caller must destroy consuming ACLGraphs before finalization. Waiting
        // here is teardown-only; enqueue never allocates or synchronizes.
        if (run.launched) Check(aclrtSynchronizeStreamWithTimeout(run.last_stream, 5000), "drain prepared run");
        FreePrepared(run);
        for (auto *child : run.children) --child->parents;
        --run.callable->bindings; ctx.runs.erase(&run); delete &run;
        static_cast<RunStorage *>(storage)->~RunStorage(); std::memset(storage, 0, sizeof(RunStorage));
    });
}

extern "C" int finalize_device(DeviceContextHandle handle) {
    return Invoke([&] { auto &ctx = Get(handle); std::lock_guard lock(ctx.mutex);
        if (ctx.closed) return;
        if (ctx.context) ValidateContext(ctx);
        Require(ctx.runs.empty(), PTO_RUNTIME_ERR_INVALID_STATE);
        if (ctx.dependency_dispatch) {
            ctx.dependency_dispatch->Close();
            ctx.dependency_dispatch.reset();
        }
        for (auto it = ctx.callables.begin(); it != ctx.callables.end();) {
            it = ctx.callables.erase(it);
        }
        for (auto it = ctx.allocations.begin(); it != ctx.allocations.end();) {
            Check(aclrtFree(it->first), "free caller allocation"); it = ctx.allocations.erase(it);
        }
        if (ctx.stream) { Check(aclrtDestroyStream(ctx.stream), "destroy owned execution stream"); ctx.stream = nullptr; }
        ctx.closed = true;
        // Never reset a device or finalize the process-wide ACL environment.
    });
}

extern "C" void destroy_device_context(DeviceContextHandle handle) {
    if (handle && finalize_device(handle) == 0) delete static_cast<Context *>(handle);
}

extern "C" void *device_malloc_ctx(DeviceContextHandle handle, size_t bytes) {
    void *result = nullptr;
    const int rc = Invoke([&] { auto &ctx = Get(handle); std::lock_guard lock(ctx.mutex); ValidateContext(ctx);
        Require(bytes > 0); Check(aclrtMalloc(&result, bytes, ACL_MEM_MALLOC_NORMAL_ONLY), "allocate caller memory");
        try { ctx.allocations.emplace(result, bytes); } catch (...) { aclrtFree(result); result = nullptr; throw; }
    });
    return rc == 0 ? result : nullptr;
}

extern "C" int device_free_caller_buffer_ctx(DeviceContextHandle handle, void *pointer) {
    return Invoke([&] { auto &ctx = Get(handle); std::lock_guard lock(ctx.mutex); ValidateContext(ctx);
        Require(ctx.runs.empty(), PTO_RUNTIME_ERR_INVALID_STATE);
        Require(ctx.allocations.count(pointer)); Check(aclrtFree(pointer), "free caller memory"); ctx.allocations.erase(pointer); });
}

extern "C" void device_free_ctx(DeviceContextHandle handle, void *pointer) {
    (void)device_free_caller_buffer_ctx(handle, pointer);
}

extern "C" size_t committed_device_memory_ctx(DeviceContextHandle handle) {
    size_t bytes = 0;
    (void)Invoke([&] { auto &ctx = Get(handle); std::lock_guard lock(ctx.mutex);
        for (const auto &entry : ctx.allocations) bytes += entry.second;
        for (const auto *run : ctx.runs) bytes += run->descriptor_bytes + run->slot_bytes;
    });
    return bytes;
}

extern "C" int device_memory_info_ctx(DeviceContextHandle handle, DeviceMemoryInfo *out) {
    return Invoke([&] { auto &ctx = Get(handle); ValidateContext(ctx); Require(out);
        size_t free = 0, total = 0; Check(aclrtGetMemInfo(ACL_HBM_MEM, &free, &total), "query memory");
        *out = {free, total}; });
}

extern "C" int copy_to_device_ctx(DeviceContextHandle handle, void *device, const void *host, size_t bytes) {
    return Invoke([&] { ValidateContext(Get(handle)); Require(device && host && bytes);
        Check(aclrtMemcpy(device, bytes, host, bytes, ACL_MEMCPY_HOST_TO_DEVICE), "copy host to device"); });
}

extern "C" int copy_from_device_ctx(DeviceContextHandle handle, void *host, const void *device, size_t bytes) {
    return Invoke([&] { ValidateContext(Get(handle)); Require(device && host && bytes);
        Check(aclrtMemcpy(host, bytes, device, bytes, ACL_MEMCPY_DEVICE_TO_HOST), "copy device to host"); });
}

extern "C" int simpler_run(DeviceContextHandle ctx, RuntimeHandle storage, int32_t id,
    const void *args, const CallConfig *config, const NativeRunDescriptor *descriptor) {
    int result = simpler_prepare_run(ctx, storage, id, args, config, descriptor);
    if (result != 0) return result;
    result = simpler_launch_run(ctx, storage);
    if (result == 0) result = simpler_wait_run(ctx, storage);
    const int finalized = simpler_finalize_run(ctx, storage);
    return result != 0 ? result : finalized;
}

// Optional functionality is implemented separately in unsupported.cpp. It must
// report unsupported, never silently claim the A2/A3 capabilities exist on A1.
