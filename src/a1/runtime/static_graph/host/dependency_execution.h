// Included after the A1 runtime's Check/Require helpers and run types.
struct DependencyDispatchSession {
    host::LoadAicpuOp loader;
    aclrtStream stream = nullptr;
    std::string dispatcher_image;
    std::string inner_image;
    bool launched = false;

    void Close() {
        if (stream && launched)
            Check(aclrtSynchronizeStreamWithTimeout(stream, 5000), "drain shared dependency dispatcher");
        Check(loader.Finalize(), "finalize shared dependency dispatcher");
        if (stream) { Check(aclrtDestroyStream(stream), "destroy shared dependency stream"); stream = nullptr; }
    }

    ~DependencyDispatchSession() {
        try { Close(); }
        catch (const std::exception &error) {
            std::fprintf(stderr, "[A1 dispatcher cleanup] %s\n", error.what());
            loader.ForgetWithoutUnload();
        }
    }
};

struct DependencyExecution {
    Callable root;
    void *root_kernel = nullptr;
    std::shared_ptr<DependencyDispatchSession> dispatch;
    void *wire = nullptr;
    void *descriptors = nullptr;
    void *slots = nullptr;
    uint64_t wire_bytes = 0;
    void *swimlane = nullptr;
    uint64_t swimlane_bytes = 0;
    uint32_t blocks = 0;
    aclrtEvent start = nullptr;
    aclrtEvent finish = nullptr;
    bool launched = false;

    void Close() {
        if (dispatch && launched)
            Check(aclrtSynchronizeStreamWithTimeout(dispatch->stream, 5000), "drain dependency dispatcher");
        if (start) { Check(aclrtDestroyEvent(start), "destroy dependency fork"); start = nullptr; }
        if (finish) { Check(aclrtDestroyEvent(finish), "destroy dependency join"); finish = nullptr; }
        if (slots) { Check(aclrtFree(slots), "free dependency slots"); slots = nullptr; }
        if (descriptors) { Check(aclrtFree(descriptors), "free dependency descriptor"); descriptors = nullptr; }
        if (wire) { Check(aclrtFree(wire), "free dependency mailbox"); wire = nullptr; }
        if (swimlane) { Check(aclrtFree(swimlane), "free chip swimlane"); swimlane = nullptr; }
    }

    ~DependencyExecution() {
        try { Close(); }
        catch (const std::exception &error) {
            std::fprintf(stderr, "[A1 dependency cleanup] %s\n", error.what());
        }
    }
};

std::unique_ptr<DependencyExecution> AllocateDependencyExecution(
    Context &ctx, const RecordedDependencyPlan &plan, const std::vector<DependencyInvocation> &invocations,
    const void *root_image, uint64_t root_bytes, uint32_t function_count,
    const void *dispatcher, uint64_t dispatcher_bytes, const void *inner, uint64_t inner_bytes,
    void *borrowed_root_kernel = nullptr, const uint32_t *logical_task_kinds = nullptr,
    uint32_t command_version = per_core::kGmTaskVersion
) {
    Require(!plan.tasks.empty() && plan.tasks.size() == invocations.size());
    const uint32_t blocks = logical_task_kinds ? 8 : plan.tasks.front().block_count;
    auto execution = std::make_unique<DependencyExecution>();
    execution->blocks = blocks;
    uint32_t part_count = 0;
    for (const auto &task : plan.tasks) {
        Require(task.block_count > 0 && task.block_count <= 8);
        Require(part_count <= UINT32_MAX - task.block_count);
        part_count += task.block_count;
    }
    const DependencyMailboxLayout legacy_layout(plan.tasks.size(), plan.edges.size(), blocks);
    const per_core::GmDagLayout per_core_layout(plan.tasks.size(), plan.edges.size(), part_count, blocks);
    execution->wire_bytes = logical_task_kinds ? per_core_layout.bytes : legacy_layout.bytes;
    Require(execution->wire_bytes / 4 <= UINT32_MAX && execution->wire_bytes <= SIZE_MAX - 127);
    std::vector<uint8_t> host_wire(execution->wire_bytes + 127, 0);
    auto *base = reinterpret_cast<uint8_t *>((reinterpret_cast<uintptr_t>(host_wire.data()) + 127) & ~uintptr_t{127});
    Check(aclrtMalloc(&execution->wire, execution->wire_bytes, ACL_MEM_MALLOC_NORMAL_ONLY), "allocate dependency mailbox");
    if (logical_task_kinds) {
        std::vector<per_core::NodeDescriptor> nodes;
        nodes.reserve(plan.tasks.size());
        for (size_t task = 0; task < plan.tasks.size(); ++task) {
            const auto &invocation = invocations[task];
            Require(invocation.function < function_count && logical_task_kinds[invocation.function] <= 1);
            per_core::NodeDescriptor node;
            node.arguments = invocation.arguments;
            node.function = invocation.function;
            node.logical_count = plan.tasks[task].block_count;
            node.kind = static_cast<per_core::TaskKind>(logical_task_kinds[invocation.function]);
            nodes.push_back(node);
        }
        Require(per_core::PrepareGmDag(base, execution->wire_bytes, reinterpret_cast<uint64_t>(execution->wire),
            plan.tasks.data(), nodes.data(), static_cast<uint32_t>(plan.tasks.size()), plan.edges.data(),
            static_cast<uint32_t>(plan.edges.size()), part_count, blocks, function_count, 10000000, 1000000, command_version));
    } else {
        DependencyMailboxHeader header{};
        header.version = kDependencyMailboxVersion;
        header.task_count = plan.tasks.size();
        header.edge_count = plan.edges.size();
        header.core_count = blocks;
        header.function_count = function_count;
        header.poll_limit = 10000000;
        header.capacity_bytes = legacy_layout.bytes;
        header.timeout_us = 1000000;
        std::memcpy(base, &header, sizeof(header));
        std::memcpy(base + legacy_layout.tasks, plan.tasks.data(), plan.tasks.size() * sizeof(DependencyTask));
        if (!plan.edges.empty())
            std::memcpy(base + legacy_layout.edges, plan.edges.data(), plan.edges.size() * sizeof(uint32_t));
        std::memcpy(base + legacy_layout.invocations, invocations.data(), invocations.size() * sizeof(DependencyInvocation));
    }
    Check(aclrtMemcpy(execution->wire, execution->wire_bytes, base, execution->wire_bytes, ACL_MEMCPY_HOST_TO_DEVICE),
          "publish dependency mailbox");
    const uint32_t shape = execution->wire_bytes / 4;
    const auto tensor = make_tensor_external(execution->wire, &shape, 1, DataType::INT32,
                                             AddressSpace::DEVICE, TensorTransfer::NONE);
    const auto encoded = EncodeNativeDescriptors({tensor});
    Check(aclrtMalloc(&execution->descriptors, encoded.size(), ACL_MEM_MALLOC_NORMAL_ONLY),
          "allocate dependency descriptor");
    Check(aclrtMemcpy(execution->descriptors, encoded.size(), encoded.data(), encoded.size(), ACL_MEMCPY_HOST_TO_DEVICE),
          "publish dependency descriptor");
    const uint64_t address = reinterpret_cast<uint64_t>(execution->descriptors);
    Check(aclrtMalloc(&execution->slots, sizeof(address), ACL_MEM_MALLOC_NORMAL_ONLY), "allocate dependency slots");
    Check(aclrtMemcpy(execution->slots, sizeof(address), &address, sizeof(address), ACL_MEMCPY_HOST_TO_DEVICE),
          "publish dependency slots");
    if (!borrowed_root_kernel) {
        const auto *image = static_cast<const uint8_t *>(root_image);
        execution->root.image.assign(image, image + root_bytes);
        rtDevBinary_t binary{};
        binary.magic = RT_DEV_BINARY_MAGIC_ELF;
        binary.data = execution->root.image.data();
        binary.length = execution->root.image.size();
        Check(rtRegisterAllKernel(&binary, &execution->root.kernel), "register dependency root");
        execution->root_kernel = execution->root.kernel;
    } else {
        execution->root_kernel = borrowed_root_kernel;
    }
    Check(aclrtCreateEventExWithFlag(&execution->start, ACL_EVENT_SYNC), "create dependency fork");
    Check(aclrtCreateEventExWithFlag(&execution->finish, ACL_EVENT_SYNC), "create dependency join");
    const std::string dispatcher_copy(static_cast<const char *>(dispatcher), dispatcher_bytes);
    const std::string inner_copy(static_cast<const char *>(inner), inner_bytes);
    if (ctx.dependency_dispatch) {
        Require(ctx.dependency_dispatch->dispatcher_image == dispatcher_copy &&
                ctx.dependency_dispatch->inner_image == inner_copy, PTO_RUNTIME_ERR_UNSUPPORTED);
    } else {
        auto session = std::make_shared<DependencyDispatchSession>();
        session->dispatcher_image = dispatcher_copy;
        session->inner_image = inner_copy;
        Check(aclrtCreateStream(&session->stream), "create shared dependency stream");
        Check(session->loader.BootstrapDispatcher(dispatcher, dispatcher_bytes, inner, inner_bytes,
                                                  session->stream, ctx.device), "bootstrap dependency dispatcher");
        Check(session->loader.Init({}), "load dependency dispatcher");
        ctx.dependency_dispatch = std::move(session);
    }
    execution->dispatch = ctx.dependency_dispatch;
    return execution;
}

std::unique_ptr<DependencyExecution> PrepareDependencyExecution(
    Context &ctx, Run &run, const void *root_image, uint64_t root_bytes,
    const int32_t *functions, uint32_t function_count,
    const void *dispatcher, uint64_t dispatcher_bytes, const void *inner, uint64_t inner_bytes
) {
    Require(run.graph && !run.launched && !run.dependency && !run.has_peer_exchange, PTO_RUNTIME_ERR_INVALID_STATE);
    Require(run.callable->library && root_image && root_bytes >= 64 && root_bytes <= UINT32_MAX &&
            std::memcmp(root_image, "\177ELF", 4) == 0 && functions && function_count &&
            function_count <= kDependencyMailboxMaxTasks &&
            dispatcher && dispatcher_bytes && inner && inner_bytes);
    const auto &plan = run.dependency_plan;
    Require(!plan.tasks.empty() && plan.tasks.size() <= kDependencyMailboxMaxTasks &&
            plan.edges.size() <= UINT32_MAX && plan.tasks.size() == run.launches.size());
    const uint32_t blocks = plan.tasks.front().block_count;
    Require(blocks && blocks <= 8, PTO_RUNTIME_ERR_UNSUPPORTED);
    std::unordered_map<int32_t, uint32_t> indices;
    for (uint32_t i = 0; i < function_count; ++i)
        Require(functions[i] >= 0 && indices.emplace(functions[i], i).second);
    std::vector<DependencyInvocation> invocations;
    for (size_t i = 0; i < plan.tasks.size(); ++i) {
        const auto &task = plan.tasks[i];
        const auto &launch = run.launches[i];
        Require(task.block_count == blocks && launch.blocks == blocks && !task.predicated,
                PTO_RUNTIME_ERR_UNSUPPORTED);
        const auto found = indices.find(launch.function_id);
        Require(found != indices.end());
        invocations.push_back({reinterpret_cast<uint64_t>(launch.slots), found->second, 0});
    }
    Require(indices.size() <= run.callable->leaves.size());
    for (const auto &entry : indices) Require(run.callable->leaves.count(entry.first) != 0);
    return AllocateDependencyExecution(ctx, plan, invocations, root_image, root_bytes, function_count,
                                       dispatcher, dispatcher_bytes, inner, inner_bytes);
}

// Child runs retain their own argument slots. Only immutable task/edge metadata
// is joined; sinks of each fragment gate the next fragment's sources.
std::unique_ptr<DependencyExecution> PrepareDependencyGroup(
    Context &ctx, Run &root, const SimplerDependencyGraphFragment *fragments, uint32_t fragment_count,
    uint32_t function_count, const void *dispatcher, uint64_t dispatcher_bytes,
    const void *inner, uint64_t inner_bytes, std::vector<Run *> &children,
    const uint32_t *logical_task_kinds = nullptr
) {
    Require(root.graph && !root.launched && !root.dependency && !root.has_peer_exchange && root.children.empty(),
            PTO_RUNTIME_ERR_INVALID_STATE);
    Require(!root.callable->library && root.callable->kernel && fragments && fragment_count &&
            fragment_count <= kDependencyMailboxMaxTasks && function_count &&
            function_count <= kDependencyMailboxMaxTasks && dispatcher && dispatcher_bytes && inner && inner_bytes);
    Require(root.callable->per_core_command_version == 1 || logical_task_kinds != nullptr,
            PTO_RUNTIME_ERR_UNSUPPORTED);
    std::unordered_set<Run *> seen;
    std::vector<bool> linked_functions(function_count, false);
    std::vector<RecordedDependencyPlan> plans;
    std::vector<DependencyInvocation> invocations;
    uint32_t blocks = 0;
    children.reserve(fragment_count);
    plans.reserve(fragment_count);
    for (uint32_t index = 0; index < fragment_count; ++index) {
        const auto &fragment = fragments[index];
        Require(!fragment.reserved && fragment.functions && fragment.root_cases && fragment.function_count &&
                fragment.function_count <= kDependencyMailboxMaxTasks);
        auto &child = GetRun(ctx, fragment.runtime);
        Require(child.graph && !child.launched && !child.dependency && !child.has_peer_exchange && child.children.empty() &&
                child.callable->library && child.descriptor.run_epoch < root.descriptor.run_epoch &&
                child.parents < UINT32_MAX && seen.insert(&child).second, PTO_RUNTIME_ERR_INVALID_STATE);
        const auto &plan = child.dependency_plan;
        Require(!plan.tasks.empty() && plan.tasks.size() == child.launches.size() &&
                plan.tasks.size() <= kDependencyMailboxMaxTasks - invocations.size());
        std::unordered_map<int32_t, uint32_t> mapping;
        for (uint32_t function = 0; function < fragment.function_count; ++function) {
            const int32_t local = fragment.functions[function];
            const uint32_t linked = fragment.root_cases[function];
            Require(local >= 0 && linked < function_count && child.callable->leaves.count(local) &&
                    mapping.emplace(local, linked).second);
            linked_functions[linked] = true;
        }
        for (size_t task_id = 0; task_id < plan.tasks.size(); ++task_id) {
            const auto &task = plan.tasks[task_id];
            const auto &launch = child.launches[task_id];
            if (!blocks) blocks = task.block_count;
            Require(task.block_count && task.block_count <= 8 && launch.blocks == task.block_count &&
                    (logical_task_kinds || task.block_count == blocks) &&
                    !task.predicated, PTO_RUNTIME_ERR_UNSUPPORTED);
            const auto function = mapping.find(launch.function_id);
            Require(function != mapping.end());
            invocations.push_back({reinterpret_cast<uint64_t>(launch.slots), function->second, 0});
        }
        plans.push_back(plan);
        children.push_back(&child);
    }
    Require(std::all_of(linked_functions.begin(), linked_functions.end(), [](bool value) { return value; }));
    RecordedDependencyPlan joined;
    Require(JoinSerialDependencyPlans(plans, kDependencyMailboxMaxTasks, joined));
    return AllocateDependencyExecution(ctx, joined, invocations, nullptr, 0, function_count,
                                       dispatcher, dispatcher_bytes, inner, inner_bytes, root.callable->kernel, logical_task_kinds, root.callable->per_core_command_version);
}
