/*
 * Copyright (c) PyPTO Contributors.
 * SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
 */
#include <pto/common/type.hpp>
#include <pto/common/kernel_meta.hpp>
#include <pto/common/memory.hpp>
#include <pto/common/arch_macro.hpp>
#include <pto/common/arch_capability.hpp>
#include <pto/common/pto_tile.hpp>
#include <pto/common/arch_cce_intrinsic.hpp>
#include <pto/pto-inst.hpp>
#include "tensor.h"

template <typename T>
__aicore__ inline __gm__ T* TensorData(__gm__ Tensor* tensor)
{
    return reinterpret_cast<__gm__ T*>(tensor->buffer.addr) + tensor->start_offset;
}

extern "C" __global__ AICORE void SingleLaunchEntry(__gm__ int64_t* args)
{
    if (get_block_idx() != 0) return;
    constexpr unsigned m = A1_DMA_M;
    constexpr unsigned n = A1_DMA_N;
    constexpr unsigned k = A1_DMA_K;
    constexpr unsigned fullN = A1_DMA_FULL_N;
    constexpr unsigned fullK = A1_DMA_FULL_K;
    constexpr unsigned column = A1_DMA_COLUMN;
    constexpr unsigned inner = A1_DMA_INNER;
    constexpr unsigned expert = A1_DMA_EXPERT;
    using Input = std::conditional_t<A1_DMA_INTEGER, int8_t, half>;
    using Output = std::conditional_t<A1_DMA_INTEGER, int32_t, float>;
    constexpr unsigned c0 = 32 / sizeof(Input);
    constexpr auto leftLayout = A1_DMA_ZZ ? pto::BLayout::RowMajor : pto::BLayout::ColMajor;
    static_assert(column % 16 == 0 && column + n <= fullN);
    static_assert(inner % c0 == 0 && inner + k <= fullK);
    using MatLeft = pto::Tile<pto::TileType::Mat, Input, m, k, leftLayout,
                              m, k, pto::SLayout::RowMajor, 512>;
    using MatWeight = pto::Tile<pto::TileType::Mat, Input, n, k, pto::BLayout::ColMajor,
                                n, k, pto::SLayout::RowMajor, 512>;
    using MatRight = pto::Tile<pto::TileType::Mat, Input, k, n, pto::BLayout::RowMajor,
                               k, n, pto::SLayout::ColMajor, 512>;
    using Left = pto::Tile<pto::TileType::Left, Input, m, k, pto::BLayout::RowMajor,
                           m, k, pto::SLayout::RowMajor, 512>;
    using Right = pto::Tile<pto::TileType::Right, Input, k, n, pto::BLayout::RowMajor,
                            k, n, pto::SLayout::ColMajor, 512>;
    using Acc = pto::Tile<pto::TileType::Acc, Output, m, n, pto::BLayout::ColMajor,
                          m, n, pto::SLayout::RowMajor, 1024>;
    using Fragment = pto::Tile<pto::TileType::Vec, Output, m, 16>;
    using GlobalLeft = pto::GlobalTensor<Input, pto::Shape<1, 1, 1, m, k>,
                                         pto::Stride<1, 1, 1, fullK, 1>>;
    using GlobalWeight = pto::GlobalTensor<Input, pto::Shape<1, k / c0, n / 16, 16, c0>,
                                           pto::Stride<fullN * fullK, fullN * c0, 16 * c0, c0, 1>,
                                           pto::Layout::NZ>;
    using GlobalOutput = pto::GlobalTensor<Output, pto::Shape<1, 1, 1, m, 16>,
                                           pto::Stride<1, 1, 1, n + 32, 1>>;
    MatLeft matLeft;
    MatWeight matWeight;
    MatRight matRight;
    Left left;
    Right right;
    Acc acc;
    Fragment fragment;
    pto::TASSIGN<0>(matLeft);
    pto::TASSIGN<32768>(matWeight);
    pto::TASSIGN<32768>(matRight);
    pto::TASSIGN<0>(left);
    pto::TASSIGN<0>(right);
    pto::TASSIGN<0>(acc);
    pto::TASSIGN<0>(fragment);
    auto* x = TensorData<Input>(reinterpret_cast<__gm__ Tensor*>(args[0]));
    auto* weights = TensorData<Input>(reinterpret_cast<__gm__ Tensor*>(args[1]));
    auto* output = TensorData<Output>(reinterpret_cast<__gm__ Tensor*>(args[2]));
    GlobalLeft input(x + inner);
    GlobalWeight weight(weights + expert * fullN * fullK + (inner / c0 * fullN + column) * c0);
    pto::TLOAD(matLeft, input);
    pto::TLOAD(matWeight, weight);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    pto::TMOV(left, matLeft);
    pto::TMOV(right, matRight);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    pto::TMATMUL(acc, left, right);
    if constexpr (A1_DMA_REPEATS == 2) pto::TMATMUL_ACC(acc, acc, left, right);
    pipe_barrier(PIPE_ALL);
    for (unsigned col = 0; col < n; col += 16) {
        pto::TEXTRACT(fragment, acc, 0, col);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        GlobalOutput result(output + 16 + col);
        pto::TSTORE(result, fragment);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    }
    pipe_barrier(PIPE_ALL);
}
