/* Copyright (c) PyPTO Contributors.
 * SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
 */
#include "core_task_dag_entry.h"
#include "tensor.h"

// CANN compilation only. No numerical qualification or compiler contract claim.
static __aicore__ void CompileOnlyTypedEntry(__gm__ int64_t *args,
                                             int32_t logical_index, int32_t logical_count) {
    (void)args;
    (void)logical_index;
    (void)logical_count;
}

extern "C" __global__ AICORE void PerCoreDagCompileOnly(__gm__ int64_t *args) {
    namespace pc = simpler::a1::per_core;
    pc::GmCoreDrain();
    auto *tensor = reinterpret_cast<__gm__ Tensor *>(args[0]);
    auto *header = reinterpret_cast<__gm__ pc::GmDagHeader *>(tensor->buffer.addr);
    if (tensor->start_offset != 0) return;
    pc::GmDagWorkerSession session;
    if (pc::GmDagCoreBegin(header, get_block_idx(), get_block_num(), session) != pc::GmCoreStatus::Ready)
        return;
    pc::GmInvocation invocation;
    while (pc::GmDagCoreReceive(header, session, invocation) == pc::GmCoreStatus::Ready) {
        CompileOnlyTypedEntry(reinterpret_cast<__gm__ int64_t *>(invocation.arguments),
            static_cast<int32_t>(invocation.logical_index), static_cast<int32_t>(invocation.logical_count));
        if (pc::GmDagCoreComplete(header, session) != pc::GmCoreStatus::Ready) return;
    }
}
