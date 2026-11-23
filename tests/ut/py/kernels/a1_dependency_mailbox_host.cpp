/* Copyright (c) PyPTO Contributors.
 * SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
 */
#include <cstring>
#include <memory>

#include "dependency_mailbox.h"
#include "aicpu_loader/host/load_aicpu_op.h"

extern "C" uint64_t DependencyWireBytes(uint32_t tasks, uint32_t edges) {
    return simpler::a1::DependencyMailboxLayout(tasks, edges, 8).bytes;
}

extern "C" int DependencyPrepareWire(void *buffer, uint64_t bytes, const void *tasks,
                                     uint32_t count, const uint32_t *edges, uint32_t edge_count,
                                     const void *invocations, uint32_t functions) {
    using namespace simpler::a1;
    const DependencyMailboxLayout layout(count, edge_count, 8);
    if (!buffer || reinterpret_cast<uint64_t>(buffer) % alignof(DependencyMailboxHeader) ||
        bytes != layout.bytes || !count || !functions) return 1;
    std::memset(buffer, 0, bytes);
    auto *header = static_cast<DependencyMailboxHeader *>(buffer);
    header->version = kDependencyMailboxVersion;
    header->task_count = count;
    header->edge_count = edge_count;
    header->core_count = 8;
    header->function_count = functions;
    header->poll_limit = 10000000;
    header->capacity_bytes = bytes;
    header->timeout_us = 1000000;
    auto *base = static_cast<uint8_t *>(buffer);
    std::memcpy(base + layout.tasks, tasks, count * sizeof(DependencyTask));
    std::memcpy(base + layout.edges, edges, edge_count * sizeof(uint32_t));
    std::memcpy(base + layout.invocations, invocations, count * sizeof(DependencyInvocation));
    return 0;
}

extern "C" int DependencyLoaderCreate(void *stream, int device, const void *dispatcher,
                                      uint64_t dispatcher_bytes, const void *inner,
                                      uint64_t inner_bytes, void **result) {
    if (!result) return 1;
    auto loader = std::make_unique<host::LoadAicpuOp>();
    int code = loader->BootstrapDispatcher(dispatcher, dispatcher_bytes, inner, inner_bytes, stream, device);
    if (code) return code;
    code = loader->Init({});
    if (code) return code;
    *result = loader.release();
    return 0;
}

extern "C" int DependencyLoaderEnqueue(void *handle, void *stream, uint64_t wire) {
    if (!handle || !stream || !wire) return 1;
    return static_cast<host::LoadAicpuOp *>(handle)->LaunchBuiltInOp(
        stream, &wire, sizeof(wire), 1, host::KernelNames::RunName);
}

extern "C" int DependencyLoaderClose(void *handle) {
    if (!handle) return 0;
    auto *loader = static_cast<host::LoadAicpuOp *>(handle);
    const int code = loader->Finalize();
    if (!code) delete loader;
    return code;
}
