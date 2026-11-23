/* Copyright (c) PyPTO Contributors.
 * SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
 */
#include <pto/pto-inst.hpp>
#include "tensor.h"

#ifndef PYPTO_TEST_COLS
#define PYPTO_TEST_COLS 128
#define PYPTO_TEST_ROWS 16
#define PYPTO_TEST_ALIAS 0
#endif

extern "C" __global__ AICORE void SingleLaunchEntry(__gm__ int64_t *args) {
    constexpr unsigned rows = PYPTO_TEST_ROWS;
    constexpr unsigned cols = PYPTO_TEST_COLS;
    using Half = pto::Tile<pto::TileType::Vec, half, rows, cols>;
    using Byte = pto::Tile<pto::TileType::Vec, int8_t, rows, cols>;
    using HalfGlobal = pto::GlobalTensor<half, pto::Shape<1, 1, 1, rows, cols>, pto::Stride<1, 1, 1, cols, 1>>;
    using ByteGlobal = pto::GlobalTensor<int8_t, pto::Shape<1, 1, 1, rows, cols>, pto::Stride<1, 1, 1, cols, 1>>;
    Half input;
    Byte output;
    pto::TASSIGN<0>(input);
    pto::TASSIGN<PYPTO_TEST_ALIAS ? 0 : rows * cols * sizeof(half)>(output);
    auto *x = reinterpret_cast<__gm__ Tensor *>(args[0]);
    auto *y = reinterpret_cast<__gm__ Tensor *>(args[1]);
    HalfGlobal source(reinterpret_cast<__gm__ half *>(x->buffer.addr));
    ByteGlobal destination(reinterpret_cast<__gm__ int8_t *>(y->buffer.addr));
    pto::TLOAD(input, source);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    pto::TCVT(output, input, pto::RoundMode::CAST_TRUNC, pto::SaturationMode::ON);
    pipe_barrier(PIPE_V);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    pto::TSTORE(destination, output);
    pipe_barrier(PIPE_ALL);
}
