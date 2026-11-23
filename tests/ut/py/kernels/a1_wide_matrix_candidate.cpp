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

// The test-only header is included before the normal instruction entrypoint;
// its normal A1 guard keeps the production TMatrix definition out of this TU.
#if !A1_TEST_PRODUCTION
#include "a1_wide_matrix_candidate.h"
#endif
#include <pto/pto-inst.hpp>
#include "tensor.h"

namespace {
template <typename T>
__aicore__ inline __gm__ T* TensorData(__gm__ Tensor* tensor)
{
    return reinterpret_cast<__gm__ T*>(tensor->buffer.addr) + tensor->start_offset;
}
} // namespace

extern "C" __global__ AICORE void SingleLaunchEntry(__gm__ int64_t* args)
{
    if (get_block_idx() != 0) return;
    constexpr unsigned m = 16;
    constexpr unsigned n = A1_TEST_N;
    constexpr unsigned k = A1_TEST_K;
    constexpr unsigned repeats = A1_TEST_REPEATS;
    using Input = std::conditional_t<A1_TEST_INTEGER, int8_t, half>;
    using Output = std::conditional_t<A1_TEST_INTEGER, int32_t, float>;
    constexpr unsigned kBlock = A1_TEST_INTEGER ? 32 : 16;
    using MatLeft = pto::Tile<pto::TileType::Mat, Input, m, k,
                              pto::BLayout::ColMajor, m, k, pto::SLayout::RowMajor, 512>;
    using MatRight = pto::Tile<pto::TileType::Mat, Input, k, n,
                               pto::BLayout::RowMajor, k, n, pto::SLayout::ColMajor, 512>;
    using Left = pto::Tile<pto::TileType::Left, Input, m, k,
                           pto::BLayout::ColMajor, m, k, pto::SLayout::RowMajor, 512>;
    using Right = pto::Tile<pto::TileType::Right, Input, k, n,
                            pto::BLayout::RowMajor, k, n, pto::SLayout::ColMajor, 512>;
    using Acc = pto::Tile<pto::TileType::Acc, Output, m, n,
                          pto::BLayout::ColMajor, m, n, pto::SLayout::RowMajor, 1024>;
    using Vec = pto::Tile<pto::TileType::Vec, Output, m, 16>;
    MatLeft matLeft;
    MatRight matRight;
    Left left;
    Right right;
    Acc acc;
    Vec fragment;
    pto::TASSIGN<0>(matLeft);
    pto::TASSIGN<32768>(matRight);
    pto::TASSIGN<0>(left);
    pto::TASSIGN<0>(right);
    pto::TASSIGN<0>(acc);
    pto::TASSIGN<0>(fragment);
    auto* x = TensorData<Input>(reinterpret_cast<__gm__ Tensor*>(args[0]));
    auto* weight = TensorData<Input>(reinterpret_cast<__gm__ Tensor*>(args[1]));
    auto* output = TensorData<Output>(reinterpret_cast<__gm__ Tensor*>(args[2]));
    for (unsigned stage = 0; stage < k / kBlock; ++stage) {
        copy_gm_to_cbuf(matLeft.data() + stage * m * kBlock, x + stage * kBlock,
                        0, m, 1, (k - kBlock) * sizeof(Input) / 32, 0, (pad_t)0);
    }
    copy_gm_to_cbuf(matRight.data(), weight, 0, 1, k * n * sizeof(Input) / 32, 0, 0, (pad_t)0);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    load_cbuf_to_ca(left.data(), matLeft.data(), 0, k / kBlock, 1, 0, 0, false, addr_cal_mode_t(0));
    for (unsigned stage = 0; stage < k / kBlock; ++stage) {
        load_cbuf_to_cb(right.data() + stage * n * kBlock, matRight.data() + stage * n * kBlock,
                        0, n / 16, 1, 0, 0, false, addr_cal_mode_t(0));
    }
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    pto::TMATMUL(acc, left, right);
    for (unsigned repeat = 1; repeat < repeats; ++repeat) {
        pto::TMATMUL_ACC(acc, acc, left, right);
    }
    pipe_barrier(PIPE_ALL);
    for (unsigned column = 0; column < n; column += 16) {
#if A1_TEST_PRODUCTION
        pto::TEXTRACT(fragment, acc, 0, column);
#else
        pto::A1AccumulatorColumnToVector(fragment, acc, column);
#endif
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm(output + 16 + column, fragment.data(), 0, m,
                        16 * sizeof(Output) / 32, 0, (n + 16) * sizeof(Output) / 32);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    }
    pipe_barrier(PIPE_ALL);
}
