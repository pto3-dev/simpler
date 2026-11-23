/* Copyright (c) PyPTO Contributors.
 * SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
 */
#include <cstdio>

#include "core_task_aicpu_io.h"
#include "core_task_dag_dispatcher.h"

namespace {
void ReportGmDagFailure(simpler::a1::per_core::GmDagStatus status,
                       simpler::a1::per_core::GmDagHeader *header) {
    using namespace simpler::a1::per_core;
    if (!header) return;
    std::fprintf(stderr,
        "[simpler A1 DAG failure] status=%u done=%llu completed=%u/%u parts=%u/%u timeout_us=%llu polls=%u\n",
        static_cast<unsigned>(status), static_cast<unsigned long long>(header->done_epoch),
        header->completed_nodes, header->node_count, header->completed_parts, header->part_count,
        static_cast<unsigned long long>(header->timeout_us), header->poll_limit);
    if (!ValidGmDagHeader(header)) return;
    const GmDagLayout layout(header->node_count, header->edge_count, header->part_count, header->core_count);
    if (header->capacity_bytes < layout.bytes ||
        reinterpret_cast<uint64_t>(header) > UINT64_MAX - layout.bytes) return;
    auto view = BindGmDag(header, layout);
    GmAicpuIO snapshot(header->timeout_us);
    snapshot.Refresh(view.control);
    snapshot.Refresh(view.replies, header->core_count);
    std::fprintf(stderr, "[simpler A1 DAG failure] epoch=%llu abort=%llu stop=%llu\n",
        static_cast<unsigned long long>(view.control->epoch),
        static_cast<unsigned long long>(view.control->abort_epoch),
        static_cast<unsigned long long>(view.control->stop_epoch));
    for (uint32_t core = 0; core < header->core_count; ++core) {
        const auto &reply = view.replies[core];
        std::fprintf(stderr, "[simpler A1 DAG failure] core=%u word=%llx epoch=%llu done=%llu error=%u\n",
            core, static_cast<unsigned long long>(reply.word),
            static_cast<unsigned long long>(reply.epoch),
            static_cast<unsigned long long>(reply.done_epoch), reply.error);
    }
}
}  // namespace

extern "C" uint32_t simpler_aicpu_init(void *) { return 0; }
extern "C" uint32_t simpler_aicpu_exec(void *payload) {
    using namespace simpler::a1::per_core;
    if (!payload) return 1;
    const uint64_t address = *static_cast<const uint64_t *>(payload);
    if (!address || address % alignof(GmDagHeader)) return 1;
    auto *header = reinterpret_cast<GmDagHeader *>(address);
    GmAicpuIO io(header->timeout_us);
    return RunGmDagKernel(header, io, ReportGmDagFailure);
}
