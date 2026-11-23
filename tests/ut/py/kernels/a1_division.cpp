/*
 * Copyright (c) PyPTO Contributors.
 * SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
 */
#include <pto/pto-inst.hpp>
#include "tensor.h"

constexpr unsigned ROWS = 16;
constexpr unsigned COLS = 128;
using Values = pto::Tile<pto::TileType::Vec, float, ROWS, COLS>;
using Global = pto::GlobalTensor<float, pto::Shape<1, 1, 1, ROWS, COLS>, pto::Stride<1, 1, 1, COLS, 1>>;

extern "C" __global__ AICORE void SingleLaunchEntry(__gm__ int64_t *args) {
    auto *src = reinterpret_cast<__gm__ float *>(reinterpret_cast<__gm__ Tensor *>(args[0])->buffer.addr);
    auto *vector = reinterpret_cast<__gm__ float *>(reinterpret_cast<__gm__ Tensor *>(args[1])->buffer.addr);
    auto *scalar = reinterpret_cast<__gm__ float *>(reinterpret_cast<__gm__ Tensor *>(args[2])->buffer.addr);
    auto *reciprocal = reinterpret_cast<__gm__ float *>(reinterpret_cast<__gm__ Tensor *>(args[3])->buffer.addr);
    Values denominator, numerator, quotient;
    pto::TASSIGN<0>(denominator);
    pto::TASSIGN<8192>(numerator);
    pto::TASSIGN<16384>(quotient);
    Global source(src), target(vector);
    pto::TLOAD(denominator, source);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    pto::TEXPANDS(numerator, 127.0f);
    pipe_barrier(PIPE_V);
    pto::TDIV(quotient, numerator, denominator);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    pto::TSTORE(target, quotient);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    for (unsigned i = 0; i < ROWS * COLS; ++i) {
        scalar[i] = 127.0f / denominator.GetValue(i);
        reciprocal[i] = 1.0f / quotient.GetValue(i);
    }
    pipe_barrier(PIPE_ALL);
    for (unsigned i = 0; i < ROWS * COLS; i += 8) {
        dcci((__gm__ void *)(scalar + i), cache_line_t::SINGLE_CACHE_LINE);
        dcci((__gm__ void *)(reciprocal + i), cache_line_t::SINGLE_CACHE_LINE);
    }
    pipe_barrier(PIPE_ALL);
}
