// Copyright (c) PyPTO Contributors.
// SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
#pragma once
#include "chip_swimlane_wire.h"
namespace simpler::a1::per_core {
// A1 reads a clock published by AICPU. Boundary identity is core-local,
// while timestamps are quantized to the scheduler's measured refresh interval.
__aicore__ inline uint64_t SwimlaneCoreClock(__gm__ SwimlaneHeader *header) {
    dcci(reinterpret_cast<__gm__ uint8_t *>(header) + 64, 0);
    asm volatile("" ::: "memory");
    return header->ticks;
}
__aicore__ inline __gm__ SwimlanePart *SwimlaneCorePart(
    __gm__ SwimlaneHeader *header, uint32_t part) {
    return reinterpret_cast<__gm__ SwimlanePart *>(header + 1) + part;
}
__aicore__ inline void SwimlaneCoreBegin(__gm__ SwimlaneHeader *header,
    __gm__ SwimlanePart *record, uint64_t receive, uint64_t epoch,
    uint32_t core, uint32_t node, uint32_t logical, uint32_t function, uint32_t sequence) {
    record->receive = receive;
    record->start = SwimlaneCoreClock(header);
    record->end = 0;
    record->epoch = epoch;
    record->core = core;
    record->node = node;
    record->logical = logical;
    record->function = function;
    record->sequence = sequence;
}
__aicore__ inline void SwimlaneCoreEnd(__gm__ SwimlaneHeader *header,
                                      __gm__ SwimlanePart *record) {
    record->end = SwimlaneCoreClock(header);
    asm volatile("" ::: "memory");
    dcci(record, 0);
    asm volatile("" ::: "memory");
}
}  // namespace simpler::a1::per_core
