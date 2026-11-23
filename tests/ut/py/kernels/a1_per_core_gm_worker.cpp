/* Copyright (c) PyPTO Contributors.
 * SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
 */
#include "core_task_entry.h"
#include "a1_per_core_gm_probe.h"
#include "tensor.h"

namespace {
namespace pc = simpler::a1::per_core;
namespace probe = gm_probe;

template <typename T>
__aicore__ inline void PublishTestLine(__gm__ T *line) {
    asm volatile("" ::: "memory");
    dcci(line, 0);
    asm volatile("" ::: "memory");
}

__aicore__ inline pc::GmCoreStatus WaitRelease(
    __gm__ probe::Wire *wire, __gm__ probe::Release *release, pc::GmWorkerSession &session) {
    for (uint32_t poll = 0; poll < session.config.poll_limit; ++poll) {
        pc::GmCoreAcquire(&wire->control);
        if (wire->control.epoch != session.epoch)
            return pc::GmCoreExit(wire->replies + session.core, session, pc::GmCoreStatus::Invalid);
        if (wire->control.abort_epoch == session.epoch)
            return pc::GmCoreExit(wire->replies + session.core, session, pc::GmCoreStatus::Aborted);
        pc::GmCoreAcquire(release);
        if (release->epoch == session.epoch) return pc::GmCoreStatus::Ready;
    }
    return pc::GmCoreExit(wire->replies + session.core, session, pc::GmCoreStatus::Timeout);
}

// Runtime test entry with explicit logical identity. No physical-core builtin is
// used for numerical partitioning; this is not a model-authored kernel escape.
__aicore__ inline bool RunTypedProbe(__gm__ probe::Params *params,
                                    uint32_t function, uint32_t logical, uint32_t count) {
    if (params->elements != probe::kElements || logical >= count ||
        count != (function == 0 ? 4U : 8U) || function > 2)
        return false;
    auto *input = reinterpret_cast<__gm__ volatile int32_t *>(params->input);
    auto *a = reinterpret_cast<__gm__ volatile int32_t *>(params->a);
    auto *b = reinterpret_cast<__gm__ volatile int32_t *>(params->b);
    auto *output = reinterpret_cast<__gm__ volatile int32_t *>(params->output);
    const uint32_t width = probe::kElements / count;
    const uint32_t begin = logical * width;
    for (uint32_t i = begin; i < begin + width; ++i) {
        if (function == 0) a[i] = input[i] + 1;
        else if (function == 1) b[i] = input[i] - 2;
        else output[i] = a[(i + 64) % probe::kElements] + b[(i + 192) % probe::kElements];
    }
    return true;
}
}  // namespace

extern "C" __global__ AICORE void PerCoreGmRoot(__gm__ int64_t *args) {
    // Flush before even loading the existing Tensor ABI frame. Begin also drains
    // its own boundary; this correctness probe makes no flush-cost optimization.
    pc::GmCoreDrain();
    auto *tensor = reinterpret_cast<__gm__ Tensor *>(args[0]);
    auto *wire = reinterpret_cast<__gm__ probe::Wire *>(tensor->buffer.addr);
    if (tensor->start_offset != 0 || get_block_num() != 8) return;
    pc::GmWorkerSession session;
    if (pc::GmCoreBegin(&wire->control, wire->commands, wire->replies,
                        get_block_idx(), session) != pc::GmCoreStatus::Ready)
        return;
    pc::GmInvocation invocation;
    while (pc::GmCoreReceive(&wire->control, wire->commands, wire->replies,
                            session, invocation) == pc::GmCoreStatus::Ready) {
        auto *trace = wire->trace + invocation.logical_task_id;
        trace->physical = session.core;
        trace->logical = invocation.logical_index;
        trace->count = invocation.logical_count;
        trace->function = invocation.function;
        trace->kind = static_cast<uint32_t>(invocation.kind);
        trace->sequence = invocation.sequence;
        trace->phase = 1;  // Receive already published the actual ACK.
        trace->epoch = session.epoch;
        PublishTestLine(trace);
        if (invocation.function == 0 &&
            WaitRelease(wire, wire->after_pending + session.core, session) != pc::GmCoreStatus::Ready)
            return;
        if (invocation.function == 1 && session.core < 2 &&
            WaitRelease(wire, wire->after_ack + session.core, session) != pc::GmCoreStatus::Ready)
            return;
#if defined(PYPTO_TEST_PUBLIC_DSL)
        const bool executed = RunPublicLogicalProbe(reinterpret_cast<__gm__ int64_t *>(invocation.arguments),
                                                    invocation.function, invocation.logical_index, invocation.logical_count);
#else
        const bool executed = RunTypedProbe(reinterpret_cast<__gm__ probe::Params *>(invocation.arguments),
                                           invocation.function, invocation.logical_index, invocation.logical_count);
#endif
        if (!executed) {
            pc::GmCoreExit(wire->replies + session.core, session, pc::GmCoreStatus::Invalid);
            return;
        }
        if (pc::GmCoreComplete(wire->replies, session) != pc::GmCoreStatus::Ready) return;
        trace->phase = 2;  // Actual FIN was published before this marker.
        PublishTestLine(trace);
    }
}
