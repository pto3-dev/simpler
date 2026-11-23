/* Copyright (c) PyPTO Contributors.
 * SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
 */
#include <cstring>
#include <new>

#include "a1_per_core_gm_probe.h"

extern "C" uint64_t PerCoreProbeWireBytes() { return sizeof(gm_probe::Wire); }
extern "C" uint64_t PerCoreProbeTraceOffset() { return offsetof(gm_probe::Wire, trace); }
extern "C" uint64_t PerCoreProbeReportOffset() { return offsetof(gm_probe::Wire, report); }
extern "C" uint64_t PerCoreProbeReplyOffset() { return offsetof(gm_probe::Wire, replies); }

extern "C" int PerCoreProbePrepare(void *buffer, uint64_t bytes, uint64_t device_wire,
                                   uint64_t input, uint64_t a, uint64_t b, uint64_t output,
                                   uint32_t abort_after_hello) {
    namespace probe = gm_probe;
    namespace pc = simpler::a1::per_core;
    if (!buffer || reinterpret_cast<uint64_t>(buffer) % alignof(probe::Wire) != 0 ||
        bytes != sizeof(probe::Wire) || device_wire == 0 || device_wire % 128 != 0 ||
        !input || !a || !b || !output || input % 128 || a % 128 || b % 128 || output % 128 ||
        abort_after_hello > 1) return 1;
    auto *wire = new (buffer) probe::Wire{};
    wire->control.nodes_address = device_wire + offsetof(probe::Wire, nodes);
    wire->control.tasks_address = device_wire + offsetof(probe::Wire, tasks);
    wire->control.core_count = 8;
    wire->control.node_count = 3;
    wire->control.task_count = probe::kTasks;
    wire->control.function_count = 3;
    wire->control.poll_limit = 100000000;
    wire->configuration.abort_after_hello = abort_after_hello;
    for (uint32_t node = 0; node < 3; ++node) {
        auto &descriptor = wire->nodes[node];
        descriptor.arguments = device_wire + offsetof(probe::Wire, params) + node * sizeof(probe::Params);
        descriptor.function = node;
        descriptor.logical_count = node == 0 ? 4 : 8;
        descriptor.kind = node == 1 ? pc::TaskKind::Aic : pc::TaskKind::Aiv;
        wire->params[node].input = input;
        wire->params[node].a = a;
        wire->params[node].b = b;
        wire->params[node].output = output;
    }
    for (uint32_t task = 0; task < probe::kTasks; ++task) {
        const uint32_t node = task < 4 ? 0 : task < 12 ? 1 : 2;
        wire->tasks[task] = {node, task - (node == 0 ? 0 : node == 1 ? 4 : 12)};
    }
    return 0;
}

// Test-only adapter: frames come from the existing prepared Tensor-ABI bindings.
extern "C" int PerCoreProbeSetTensorArguments(void *buffer, uint64_t bytes,
                                              uint64_t first, uint64_t second, uint64_t third) {
    namespace probe = gm_probe;
    namespace pc = simpler::a1::per_core;
    if (!buffer || reinterpret_cast<uint64_t>(buffer) % alignof(probe::Wire) != 0 ||
        bytes != sizeof(probe::Wire)) return 1;
    const uint64_t frames[] = {first, second, third};
    auto *wire = static_cast<probe::Wire *>(buffer);
    if (wire->control.node_count != 3 || wire->control.function_count != 3 ||
        wire->control.task_count != probe::kTasks || wire->control.core_count != 8) return 1;
    for (uint32_t node = 0; node < 3; ++node) {
        if (frames[node] == 0 || frames[node] % alignof(uint64_t) != 0 ||
            wire->nodes[node].function != node || wire->nodes[node].logical_count != (node == 0 ? 4U : 8U) ||
            wire->nodes[node].kind != (node == 1 ? pc::TaskKind::Aic : pc::TaskKind::Aiv)) return 1;
    }
    for (uint32_t node = 0; node < 3; ++node) wire->nodes[node].arguments = frames[node];
    return 0;
}
