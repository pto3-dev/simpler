/*
 * Copyright (c) PyPTO Contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <pto/pto-inst.hpp>
#include "tensor.h"

constexpr unsigned ROWS = 16;
constexpr unsigned INNER = 32;
using MatA =
    pto::Tile<pto::TileType::Mat, int8_t, ROWS, 32, pto::BLayout::RowMajor, ROWS, 32, pto::SLayout::RowMajor, 512>;
using MatB = pto::Tile<pto::TileType::Mat, int8_t, 32, 16, pto::BLayout::RowMajor, 32, 16, pto::SLayout::ColMajor, 512>;
using Left =
    pto::Tile<pto::TileType::Left, int8_t, ROWS, 32, pto::BLayout::ColMajor, ROWS, 32, pto::SLayout::RowMajor, 512>;
using Right =
    pto::Tile<pto::TileType::Right, int8_t, 32, 16, pto::BLayout::RowMajor, 32, 16, pto::SLayout::ColMajor, 512>;
using Acc =
    pto::Tile<pto::TileType::Acc, int32_t, ROWS, 16, pto::BLayout::ColMajor, ROWS, 16, pto::SLayout::RowMajor, 1024>;
using Vec = pto::Tile<pto::TileType::Vec, int32_t, ROWS, 16>;
using GlobalA = pto::GlobalTensor<int8_t, pto::Shape<1, 1, 1, ROWS, 32>, pto::Stride<1, 1, 1, INNER, 1>>;
using GlobalB = pto::GlobalTensor<int8_t, pto::Shape<1, 1, 1, 32, 16>, pto::Stride<1, 1, 1, 1, 32>, pto::Layout::DN>;
using GlobalC = pto::GlobalTensor<int32_t, pto::Shape<1, 1, 1, ROWS, 16>, pto::Stride<1, 1, 1, 16, 1>>;

extern "C" __global__ AICORE void SingleLaunchEntry(__gm__ int64_t *args) {
    auto lhs = reinterpret_cast<__gm__ int8_t *>(reinterpret_cast<__gm__ Tensor *>(args[0])->buffer.addr);
    auto rhs = reinterpret_cast<__gm__ int8_t *>(reinterpret_cast<__gm__ Tensor *>(args[1])->buffer.addr);
    auto out = reinterpret_cast<__gm__ int32_t *>(reinterpret_cast<__gm__ Tensor *>(args[2])->buffer.addr);
    MatA ma;
    MatB mb;
    Left left;
    Right right;
    Acc acc;
    Vec values;
    pto::TASSIGN<0>(ma);
    pto::TASSIGN<32768>(mb);
    pto::TASSIGN<0>(left);
    pto::TASSIGN<0>(right);
    pto::TASSIGN<0>(acc);
    pto::TASSIGN<0>(values);
    for (unsigned block = 0; block < INNER / 32; ++block) {
        GlobalA a(lhs + block * 32);
        GlobalB b(rhs + block * 512);
        pto::TLOAD(ma, a);
        pto::TLOAD(mb, b);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
        pto::TMOV(left, ma);
        pto::TMOV(right, mb);
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
        if (block == 0) {
            pto::TMATMUL(acc, left, right);
        } else {
            pto::TMATMUL_ACC(acc, acc, left, right);
        }
        // Qualification kernel deliberately serializes reuse of its operand buffers.
        pipe_barrier(PIPE_ALL);
    }
    pto::TMOV<Vec, Acc, pto::AccToVecMode::SingleModeVec0>(values, acc);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    GlobalC output(out);
    pto::TSTORE(output, values);
    pipe_barrier(PIPE_ALL);
}
