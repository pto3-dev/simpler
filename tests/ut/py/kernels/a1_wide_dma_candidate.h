/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_NPU_A1_TMATRIX_HPP
#define PTO_NPU_A1_TMATRIX_HPP

#include <pto/npu/a1/TVector.hpp>
#include <pto/common/buffer_limits.hpp>

namespace pto {
namespace detail {

template <typename TileData>
PTO_INTERNAL void CheckA1WideMatInput()
{
    constexpr bool integer = std::is_same<typename TileData::DType, int8_t>::value;
    constexpr unsigned c0 = integer ? 32 : 16;
    PTO_STATIC_ASSERT(
        (TileData::Loc == TileType::Mat &&
         (integer || std::is_same<typename TileData::DType, half>::value) &&
         TileData::Rows >= 16 && TileData::Rows <= 2048 && TileData::Rows % 16 == 0 &&
         TileData::Cols >= c0 && TileData::Cols <= 128 && TileData::Cols % c0 == 0 &&
         TileData::SFractal == SLayout::RowMajor && TileData::SFractalSize == 512 &&
         TileData::ValidRow == TileData::Rows && TileData::ValidCol == TileData::Cols &&
         TileData::Numel * sizeof(typename TileData::DType) <= PTO_CBUF_SIZE_BYTES),
        "A1 wide Mat loads require full FP16/INT8 ZZ/NZ MxK with aligned K up to 128.");
}

template <typename TileData, typename GlobalData>
PTO_INTERNAL void A1LoadWideMat(TileData& dst, GlobalData& src)
{
    CheckA1WideMatInput<TileData>();
    constexpr unsigned c0 = 32 / sizeof(typename TileData::DType);
    constexpr unsigned kBlocks = TileData::Cols / c0;
    PTO_STATIC_ASSERT(
        (std::is_same<typename TileData::DType, typename GlobalData::RawDType>::value &&
         GlobalData::staticShape[0] == 1 && GlobalData::staticShape[1] == 1),
        "A1 wide Mat loads require matching element types and one physical matrix.");
    if constexpr (GlobalData::layout == Layout::NZ) {
        // NZ stores an MxK matrix as [K/c0, M, c0]. Its K-stage pitch may
        // span the full resident matrix width rather than this selected tile.
        PTO_STATIC_ASSERT(
            (!TileData::isRowMajor && GlobalData::staticShape[2] == kBlocks &&
             GlobalData::staticShape[3] == TileData::Rows && GlobalData::staticShape[4] == c0 &&
             GlobalData::staticStride[2] >= TileData::Rows * c0 &&
             GlobalData::staticStride[2] % c0 == 0 && GlobalData::staticStride[3] == c0 &&
             GlobalData::staticStride[4] == 1),
            "A1 packed NZ DMA requires full aligned K-stage views with their original stage stride.");
        for (unsigned kb = 0; kb < kBlocks; ++kb) {
            copy_gm_to_cbuf(dst.data() + kb * TileData::Rows * c0,
                            src.data() + kb * GlobalData::staticStride[2],
                            0, 1, TileData::Rows, 0, 0, (pad_t)0);
        }
    } else {
        PTO_STATIC_ASSERT(
            (GlobalData::layout == Layout::ND && GlobalData::staticShape[2] == 1 &&
             GlobalData::staticShape[3] == TileData::Rows &&
             GlobalData::staticShape[4] == TileData::Cols && GlobalData::staticStride[4] == 1 &&
             GlobalData::staticStride[3] >= TileData::Cols && GlobalData::staticStride[3] % c0 == 0),
            "A1 wide ND DMA requires matching static shapes and aligned non-overlapping rows.");
        constexpr uint64_t gap = (GlobalData::staticStride[3] - c0) / c0;
        if constexpr (!TileData::isRowMajor) {
            for (unsigned kb = 0; kb < kBlocks; ++kb) {
                if constexpr (gap <= UINT16_MAX) {
                    copy_gm_to_cbuf(dst.data() + kb * TileData::Rows * c0, src.data() + kb * c0,
                                    0, TileData::Rows, 1, gap, 0, (pad_t)0);
                } else {
                    for (unsigned row = 0; row < TileData::Rows; ++row)
                        copy_gm_to_cbuf(dst.data() + (kb * TileData::Rows + row) * c0,
                                        src.data() + row * GlobalData::staticStride[3] + kb * c0,
                                        0, 1, 1, 0, 0, (pad_t)0);
                }
            }
        } else {
            for (unsigned mb = 0; mb < TileData::Rows / 16; ++mb)
                for (unsigned kb = 0; kb < kBlocks; ++kb) {
                    auto* target = dst.data() + (mb * kBlocks + kb) * 16 * c0;
                    auto* source = src.data() + mb * 16 * GlobalData::staticStride[3] + kb * c0;
                    if constexpr (gap <= UINT16_MAX) {
                        copy_gm_to_cbuf(target, source, 0, 16, 1, gap, 0, (pad_t)0);
                    } else {
                        for (unsigned row = 0; row < 16; ++row)
                            copy_gm_to_cbuf(target + row * c0, source + row * GlobalData::staticStride[3],
                                            0, 1, 1, 0, 0, (pad_t)0);
                    }
                }
        }
    }
}

template <typename DstTile, typename SrcTile>
PTO_INTERNAL void A1MoveWideOperand(DstTile& dst, SrcTile& src)
{
    constexpr bool integer = std::is_same<typename SrcTile::DType, int8_t>::value;
    constexpr unsigned c0 = integer ? 32 : 16;
    PTO_STATIC_ASSERT(
        (SrcTile::Loc == TileType::Mat &&
         (integer || std::is_same<typename SrcTile::DType, half>::value) &&
         std::is_same<typename SrcTile::DType, typename DstTile::DType>::value &&
         SrcTile::Rows == DstTile::Rows && SrcTile::Cols == DstTile::Cols &&
         SrcTile::ValidRow == SrcTile::Rows && SrcTile::ValidCol == SrcTile::Cols &&
         DstTile::ValidRow == DstTile::Rows && DstTile::ValidCol == DstTile::Cols &&
         SrcTile::SFractalSize == 512 && DstTile::SFractalSize == 512),
        "A1 wide operand moves require matching full FP16/INT8 Mat and L0 tiles.");
    if constexpr (DstTile::Loc == TileType::Left) {
        CheckA1WideMatInput<SrcTile>();
        PTO_STATIC_ASSERT(
            (DstTile::isRowMajor && DstTile::SFractal == SLayout::RowMajor &&
             DstTile::Numel * sizeof(typename DstTile::DType) <= PTO_L0A_SIZE_BYTES),
            "A1 wide Left operand must fit the target's ZZ L0A allocation.");
        constexpr unsigned kBlocks = SrcTile::Cols / c0;
        constexpr unsigned mBlocks = SrcTile::Rows / 16;
        if constexpr (SrcTile::isRowMajor || mBlocks == 1 || kBlocks == 1) {
            load_cbuf_to_ca(dst.data(), src.data(), 0, mBlocks * kBlocks, 1, 0, 0, false, addr_cal_mode_t(0));
        } else {
            for (unsigned kb = 0; kb < kBlocks; ++kb)
                for (unsigned mb = 0; mb < mBlocks; ++mb)
                    load_cbuf_to_ca(dst.data() + (mb * kBlocks + kb) * 16 * c0,
                                    src.data() + (kb * mBlocks + mb) * 16 * c0,
                                    0, 1, 1, 0, 0, false, addr_cal_mode_t(0));
        }
    } else {
        PTO_STATIC_ASSERT(
            (DstTile::Loc == TileType::Right && SrcTile::isRowMajor && DstTile::isRowMajor &&
             SrcTile::SFractal == SLayout::ColMajor && DstTile::SFractal == SLayout::ColMajor &&
             SrcTile::Rows >= c0 && SrcTile::Rows <= 128 && SrcTile::Rows % c0 == 0 &&
             SrcTile::Cols >= 16 && SrcTile::Cols <= 512 && SrcTile::Cols % 16 == 0 &&
             DstTile::Numel * sizeof(typename DstTile::DType) <= PTO_L0B_SIZE_BYTES),
            "A1 wide Right operand must fit full ZN KxN in the target's L0B allocation.");
        for (unsigned kb = 0; kb < SrcTile::Rows / c0; ++kb)
            load_cbuf_to_cb(dst.data() + kb * SrcTile::Cols * c0, src.data() + kb * SrcTile::Cols * c0,
                            0, SrcTile::Cols / 16, 1, 0, 0, false, addr_cal_mode_t(0));
    }
}
template <typename TileData>
PTO_INTERNAL void CheckA1Int8MatrixInput()
{
    constexpr bool left = TileData::Cols == 32 && TileData::Rows >= 16 && TileData::Rows <= 2048 &&
                          TileData::Rows % 16 == 0 && TileData::SFractal == SLayout::RowMajor;
    constexpr bool right =
        TileData::Rows == 32 && TileData::Cols >= 16 && TileData::Cols <= 512 &&
        TileData::Cols % 16 == 0 && TileData::isRowMajor && TileData::SFractal == SLayout::ColMajor;
    PTO_STATIC_ASSERT(
        (TileData::Loc == TileType::Mat && std::is_same<typename TileData::DType, int8_t>::value &&
         TileData::SFractalSize == 512 && TileData::ValidRow == TileData::Rows &&
         TileData::ValidCol == TileData::Cols && (left || right)),
        "A1 INT8 Mat input requires full Mx32 ZZ/NZ or prepacked 32x16 ZN fractals.");
}

template <typename TileData, typename GlobalData>
PTO_INTERNAL void A1LoadInt8Matrix(TileData& dst, GlobalData& src)
{
    CheckA1Int8MatrixInput<TileData>();
    PTO_STATIC_ASSERT(
        (std::is_same<typename GlobalData::RawDType, int8_t>::value && GlobalData::staticShape[0] == 1 &&
         GlobalData::staticShape[1] == 1 && GlobalData::staticShape[2] == 1 &&
         GlobalData::staticShape[3] == TileData::Rows && GlobalData::staticShape[4] == TileData::Cols),
        "A1 INT8 matrix DMA requires a matching static two-dimensional tensor.");
    if constexpr (TileData::SFractal == SLayout::RowMajor) {
        PTO_STATIC_ASSERT(
            GlobalData::layout == Layout::ND && GlobalData::staticStride[3] >= 32 &&
                GlobalData::staticStride[3] % 32 == 0 && GlobalData::staticStride[4] == 1,
            "A1 INT8 left matrix load requires aligned ND Mx32 rows.");
        constexpr uint64_t gap = (GlobalData::staticStride[3] - 32) / 32;
        if constexpr (gap == 0) {
            copy_gm_to_cbuf(dst.data(), src.data(), 0, 1, TileData::Rows, 0, 0, (pad_t)0);
        } else if constexpr (gap <= UINT16_MAX) {
            copy_gm_to_cbuf(dst.data(), src.data(), 0, TileData::Rows, 1, gap, 0, (pad_t)0);
        } else {
            for (unsigned row = 0; row < TileData::Rows; ++row)
                copy_gm_to_cbuf(
                    dst.data() + row * 32, src.data() + row * GlobalData::staticStride[3], 0, 1, 1, 0, 0, (pad_t)0);
        }
    } else {
        PTO_STATIC_ASSERT(
            GlobalData::layout == Layout::DN && GlobalData::staticStride[3] == 1 && GlobalData::staticStride[4] >= 32 &&
                GlobalData::staticStride[4] % 32 == 0,
            "A1 INT8 right matrix load requires aligned prepacked DN 32x16 weights.");
        constexpr uint64_t gap = (GlobalData::staticStride[4] - 32) / 32;
        if constexpr (gap == 0) {
            copy_gm_to_cbuf(dst.data(), src.data(), 0, 1, TileData::Cols, 0, 0, (pad_t)0);
        } else if constexpr (gap <= UINT16_MAX) {
            copy_gm_to_cbuf(dst.data(), src.data(), 0, TileData::Cols, 1, gap, 0, (pad_t)0);
        } else {
            for (unsigned column = 0; column < TileData::Cols; ++column)
                copy_gm_to_cbuf(
                    dst.data() + column * 32, src.data() + column * GlobalData::staticStride[4], 0, 1, 1, 0, 0,
                    (pad_t)0);
        }
    }
}

template <typename TileData>
PTO_INTERNAL void CheckA1NarrowMatrixTile()
{
    PTO_STATIC_ASSERT(
        (TileData::Rows >= 16 && TileData::Rows <= 2048 && TileData::Rows % 16 == 0 && TileData::Cols == 16 &&
         TileData::ValidRow == TileData::Rows && TileData::ValidCol == 16),
        "A1 narrow matrix instructions require full aligned rows in [16, 2048] and 16 columns.");
}

template <typename TileData>
PTO_INTERNAL void CheckA1MatrixInput()
{
    CheckA1NarrowMatrixTile<TileData>();
    PTO_STATIC_ASSERT(
        (TileData::Loc == TileType::Mat && std::is_same<typename TileData::DType, half>::value &&
         TileData::SFractal == SLayout::RowMajor && TileData::SFractalSize == 512),
        "A1 matrix input requires an FP16 ZZ or NZ Mat tile.");
}
} // namespace detail

template <typename TileData, typename GlobalData>
PTO_INTERNAL void TLOAD_IMPL(TileData& dst, GlobalData& src)
{
    if constexpr (TileData::Loc == TileType::Vec) {
        TLOAD_VEC_IMPL(dst, src);
    } else if constexpr (GlobalData::layout == Layout::NZ ||
                         (TileData::Loc == TileType::Mat && TileData::SFractal == SLayout::RowMajor &&
                          TileData::Cols > (std::is_same<typename TileData::DType, int8_t>::value ? 32 : 16))) {
        detail::A1LoadWideMat(dst, src);
    } else if constexpr (std::is_same<typename TileData::DType, int8_t>::value) {
        detail::A1LoadInt8Matrix(dst, src);
    } else {
        detail::CheckA1MatrixInput<TileData>();
        PTO_STATIC_ASSERT(
            ((std::is_same<typename GlobalData::RawDType, half>::value && GlobalData::layout == Layout::ND &&
              GlobalData::staticShape[0] == 1 && GlobalData::staticShape[1] == 1 && GlobalData::staticShape[2] == 1 &&
              GlobalData::staticShape[3] == TileData::Rows && GlobalData::staticShape[4] == 16 &&
              GlobalData::staticStride[3] >= 16 && GlobalData::staticStride[3] % 16 == 0 &&
              GlobalData::staticStride[4] == 1)),
            "A1 matrix load requires a matching static FP16 Nx16 ND tensor with aligned rows.");
        // One outer column of ZZ/NZ fractals has the same element order as ND.
        constexpr uint64_t globalGap = (GlobalData::staticStride[3] - 16) / 16;
        if constexpr (globalGap == 0) {
            copy_gm_to_cbuf(dst.data(), src.data(), 0, 1, TileData::Rows, 0, 0, (pad_t)0);
        } else if constexpr (globalGap <= UINT16_MAX) {
            // At most 2048 rows fit the 12-bit burst count; each row is one 32-byte block.
            copy_gm_to_cbuf(dst.data(), src.data(), 0, TileData::Rows, 1, globalGap, 0, (pad_t)0);
        } else {
            // Do not truncate wide GM gaps to the DMA instruction's 16-bit stride.
            for (unsigned row = 0; row < TileData::Rows; ++row)
                copy_gm_to_cbuf(
                    dst.data() + row * 16, src.data() + row * GlobalData::staticStride[3], 0, 1, 1, 0, 0, (pad_t)0);
        }
    }
}

template <typename DstTile, typename SrcTile>
PTO_INTERNAL void TMOV_IMPL(DstTile& dst, SrcTile& src)
{
    if constexpr (SrcTile::Loc == TileType::Vec && DstTile::Loc == TileType::Vec) {
        PTO_STATIC_ASSERT(
            (std::is_same<typename SrcTile::DType, float>::value &&
             std::is_same<typename DstTile::DType, float>::value && SrcTile::Rows == DstTile::Rows &&
             SrcTile::Cols == DstTile::Cols && SrcTile::ValidRow == SrcTile::Rows &&
             DstTile::ValidRow == DstTile::Rows && SrcTile::ValidCol == SrcTile::Cols &&
             DstTile::ValidCol == DstTile::Cols && SrcTile::isRowMajor == DstTile::isRowMajor &&
             SrcTile::SFractal == SLayout::NoneBox && DstTile::SFractal == SLayout::NoneBox &&
             SrcTile::Numel % 8 == 0),
            "A1 vector moves require identical full FP32 contiguous Vec layouts.");
        if (dst.data() == src.data())
            return;
        if (detail::A1BuffersOverlap(dst, src)) {
            trap();
            return;
        }
        copy_ubuf_to_ubuf(dst.data(), src.data(), 0, 1, SrcTile::Numel * sizeof(float) / 32, 0, 0);
    } else if constexpr (SrcTile::Loc == TileType::Mat &&
                         ((DstTile::Loc == TileType::Left && DstTile::isRowMajor) ||
                          (SrcTile::SFractal == SLayout::RowMajor &&
                           SrcTile::Cols > (std::is_same<typename SrcTile::DType, int8_t>::value ? 32 : 16)) ||
                          (SrcTile::SFractal == SLayout::ColMajor &&
                           SrcTile::Rows > (std::is_same<typename SrcTile::DType, int8_t>::value ? 32 : 16)))) {
        detail::A1MoveWideOperand(dst, src);
    } else if constexpr (std::is_same<typename SrcTile::DType, int8_t>::value) {
        detail::CheckA1Int8MatrixInput<SrcTile>();
        PTO_STATIC_ASSERT(
            (std::is_same<typename DstTile::DType, int8_t>::value && DstTile::Rows == SrcTile::Rows &&
             DstTile::Cols == SrcTile::Cols && DstTile::ValidRow == DstTile::Rows &&
             DstTile::ValidCol == DstTile::Cols && DstTile::SFractalSize == 512),
            "A1 INT8 operand moves require matching full 512-byte fractals.");
        if constexpr (DstTile::Loc == TileType::Left) {
            PTO_STATIC_ASSERT(
                (!DstTile::isRowMajor && DstTile::SFractal == SLayout::RowMajor && DstTile::Cols == 32 &&
                 SrcTile::SFractal == SLayout::RowMajor),
                "A1 INT8 left operand requires NZ Mx32.");
            load_cbuf_to_ca(dst.data(), src.data(), 0, SrcTile::Rows / 16, 1, 0, 0, false, addr_cal_mode_t(0));
        } else {
            PTO_STATIC_ASSERT(
                (DstTile::Loc == TileType::Right && DstTile::Rows == 32 && DstTile::Cols >= 16 && DstTile::Cols <= 512 &&
                 DstTile::Cols % 16 == 0 && DstTile::isRowMajor &&
                 DstTile::SFractal == SLayout::ColMajor && SrcTile::SFractal == SLayout::ColMajor),
                "A1 INT8 right operand requires prepacked ZN 32x16.");
            load_cbuf_to_cb(dst.data(), src.data(), 0, DstTile::Cols / 16, 1, 0, 0, false, addr_cal_mode_t(0));
        }
    } else if constexpr (SrcTile::SFractal == SLayout::ColMajor) {
        PTO_STATIC_ASSERT(
            (SrcTile::Loc == TileType::Mat && DstTile::Loc == TileType::Right &&
             std::is_same<typename SrcTile::DType, half>::value &&
             std::is_same<typename DstTile::DType, half>::value &&
             SrcTile::Rows == 16 && DstTile::Rows == 16 &&
             SrcTile::Cols == DstTile::Cols && SrcTile::Cols >= 16 && SrcTile::Cols <= 512 &&
             SrcTile::Cols % 16 == 0 && SrcTile::ValidRow == 16 &&
             SrcTile::ValidCol == SrcTile::Cols && DstTile::ValidRow == 16 &&
             DstTile::ValidCol == DstTile::Cols && SrcTile::isRowMajor && DstTile::isRowMajor &&
             SrcTile::SFractalSize == 512 && DstTile::SFractalSize == 512 &&
             DstTile::SFractal == SLayout::ColMajor),
            "A1 transposed FP16 operands require matching full ZN 16xN Mat/Right tiles.");
        load_cbuf_to_cb(dst.data(), src.data(), 0, DstTile::Cols / 16, 1, 0, 0, false, addr_cal_mode_t(0));
    } else {
        detail::CheckA1MatrixInput<SrcTile>();
        detail::CheckA1NarrowMatrixTile<DstTile>();
        PTO_STATIC_ASSERT(DstTile::Rows == SrcTile::Rows, "A1 matrix operand moves require matching shapes.");
        PTO_STATIC_ASSERT(
            (std::is_same<typename DstTile::DType, half>::value && DstTile::SFractalSize == 512),
            "A1 matrix operand moves require FP16 512-byte fractals.");
        if constexpr (DstTile::Loc == TileType::Left) {
            PTO_STATIC_ASSERT(
                (!DstTile::isRowMajor && DstTile::SFractal == SLayout::RowMajor),
                "A1 left operand requires an NZ Left tile.");
            load_cbuf_to_ca(dst.data(), src.data(), 0, SrcTile::Rows / 16, 1, 0, 0, false, addr_cal_mode_t(0));
        } else {
            PTO_STATIC_ASSERT(
                (DstTile::Loc == TileType::Right && DstTile::Rows == 16 && DstTile::isRowMajor &&
                 DstTile::SFractal == SLayout::ColMajor),
                "A1 right operand requires a ZN Right tile.");
            load_cbuf_to_cb(dst.data(), src.data(), 0, 1, 1, 0, 0, true, addr_cal_mode_t(0));
        }
    }
}


// Wider physical tiles used by the retained 310P projection/attention kernels.
// This is instruction lowering only: loaders must still establish NZ/ZN input
// storage, and the compiler must prove allocation budgets and task dependencies.
template <bool Initialize, typename AccTile, typename LeftTile, typename RightTile>
PTO_INTERNAL void A1WideMatrixMultiply(AccTile& dst, LeftTile& lhs, RightTile& rhs)
{
    constexpr bool integer = std::is_same<typename LeftTile::DType, int8_t>::value;
    constexpr unsigned m = AccTile::Rows;
    constexpr unsigned n = AccTile::Cols;
    constexpr unsigned k = LeftTile::Cols;
    constexpr unsigned kBlock = integer ? 32 : 16;
    PTO_STATIC_ASSERT(
        (AccTile::Loc == TileType::Acc && LeftTile::Loc == TileType::Left &&
         RightTile::Loc == TileType::Right),
        "A1 wide MAD requires Left/Right operands and an Acc destination.");
    PTO_STATIC_ASSERT(
        ((integer || std::is_same<typename LeftTile::DType, half>::value) &&
         std::is_same<typename LeftTile::DType, typename RightTile::DType>::value &&
         (integer ? std::is_same<typename AccTile::DType, int32_t>::value
                  : std::is_same<typename AccTile::DType, float>::value)),
        "A1 wide MAD requires INT8/INT32 or FP16/FP32 input/accumulator types.");
    PTO_STATIC_ASSERT(
        (m >= 16 && m <= 2048 && m % 16 == 0 && n >= 16 && n <= 512 && n % 16 == 0 &&
         k >= kBlock && k <= 128 && k % kBlock == 0 && LeftTile::Rows == m &&
         RightTile::Rows == k && RightTile::Cols == n),
        "A1 wide MAD requires aligned matching M, N, K within its candidate shape envelope.");
    PTO_STATIC_ASSERT(
        (LeftTile::ValidRow == m && LeftTile::ValidCol == k &&
         RightTile::ValidRow == k && RightTile::ValidCol == n &&
         AccTile::ValidRow == m && AccTile::ValidCol == n),
        "A1 wide MAD requires full physical operands; pad tail rows before dispatch.");
    PTO_STATIC_ASSERT(
        ((LeftTile::isRowMajor || m == 16 || k == kBlock) && LeftTile::SFractal == SLayout::RowMajor &&
         LeftTile::SFractalSize == 512 && RightTile::isRowMajor &&
         RightTile::SFractal == SLayout::ColMajor && RightTile::SFractalSize == 512 &&
         !AccTile::isRowMajor && AccTile::SFractal == SLayout::RowMajor &&
         AccTile::SFractalSize == 1024),
        "A1 wide MAD requires ZZ Left, ZN Right and NZ Acc physical layouts.");
    // Instruction checks share the target's allocation limits. The compiler
    // still owns simultaneous allocation and overlap validation.
    PTO_STATIC_ASSERT(
        (m * k * sizeof(typename LeftTile::DType) <= PTO_L0A_SIZE_BYTES &&
         k * n * sizeof(typename RightTile::DType) <= PTO_L0B_SIZE_BYTES &&
         m * n * sizeof(typename AccTile::DType) <= PTO_L0C_SIZE_BYTES),
        "A1 wide MAD operands exceed the candidate's per-tile storage envelope.");
    mad(dst.data(), lhs.data(), rhs.data(), m, k, n, Initialize);
}

template <bool Initialize, typename AccTile, typename LeftTile, typename RightTile>
PTO_INTERNAL void A1MatrixMultiply(AccTile& dst, LeftTile& lhs, RightTile& rhs)
{
    constexpr unsigned narrowK = std::is_same<typename LeftTile::DType, int8_t>::value ? 32 : 16;
    if constexpr (AccTile::Cols != 16 || LeftTile::Cols != narrowK || RightTile::Rows != narrowK ||
                  LeftTile::isRowMajor) {
        A1WideMatrixMultiply<Initialize>(dst, lhs, rhs);
    } else if constexpr (std::is_same<typename LeftTile::DType, int8_t>::value) {
        detail::CheckA1NarrowMatrixTile<AccTile>();
        PTO_STATIC_ASSERT(
            (AccTile::Loc == TileType::Acc && std::is_same<typename AccTile::DType, int32_t>::value &&
             !AccTile::isRowMajor && AccTile::SFractal == SLayout::RowMajor && AccTile::SFractalSize == 1024 &&
             LeftTile::Loc == TileType::Left && RightTile::Loc == TileType::Right &&
             std::is_same<typename RightTile::DType, int8_t>::value && LeftTile::Rows == AccTile::Rows &&
             LeftTile::Cols == 32 && RightTile::Rows == 32 && RightTile::Cols == 16 &&
             LeftTile::ValidRow == LeftTile::Rows && LeftTile::ValidCol == LeftTile::Cols &&
             RightTile::ValidRow == RightTile::Rows && RightTile::ValidCol == RightTile::Cols &&
             !LeftTile::isRowMajor && LeftTile::SFractal == SLayout::RowMajor && LeftTile::SFractalSize == 512 &&
             RightTile::isRowMajor && RightTile::SFractal == SLayout::ColMajor && RightTile::SFractalSize == 512),
            "A1 INT8 GEMM requires full NZ Left Mx32, ZN Right 32x16 and INT32 NZ Acc Mx16.");
        mad(dst.data(), lhs.data(), rhs.data(), AccTile::Rows, 32, 16, Initialize);
    } else {
        detail::CheckA1NarrowMatrixTile<AccTile>();
        detail::CheckA1NarrowMatrixTile<LeftTile>();
        detail::CheckA1NarrowMatrixTile<RightTile>();
        PTO_STATIC_ASSERT(
            AccTile::Rows == LeftTile::Rows && RightTile::Rows == 16,
            "A1 narrow GEMM requires matching M rows with K=N=16.");
        PTO_STATIC_ASSERT(
            (AccTile::Loc == TileType::Acc && std::is_same<typename AccTile::DType, float>::value &&
             !AccTile::isRowMajor && AccTile::SFractal == SLayout::RowMajor && AccTile::SFractalSize == 1024),
            "A1 matrix multiplication requires an FP32 NZ accumulator.");
        PTO_STATIC_ASSERT(
            (LeftTile::Loc == TileType::Left && RightTile::Loc == TileType::Right &&
             std::is_same<typename LeftTile::DType, half>::value &&
             std::is_same<typename RightTile::DType, half>::value && !LeftTile::isRowMajor &&
             LeftTile::SFractal == SLayout::RowMajor && LeftTile::SFractalSize == 512 && RightTile::isRowMajor &&
             RightTile::SFractal == SLayout::ColMajor && RightTile::SFractalSize == 512),
            "A1 matrix multiplication requires FP16 NZ Left and ZN Right operands.");
        mad(dst.data(), lhs.data(), rhs.data(), AccTile::Rows, 16, 16, Initialize);
    }
}

template <typename AccTile, typename LeftTile, typename RightTile>
PTO_INTERNAL void TMATMUL_IMPL(AccTile& dst, LeftTile& lhs, RightTile& rhs)
{
    A1MatrixMultiply<true>(dst, lhs, rhs);
}

template <typename AccTile, typename LeftTile, typename RightTile>
PTO_INTERNAL void TMATMUL_ACC_IMPL(AccTile& dst, AccTile& acc, LeftTile& lhs, RightTile& rhs)
{
    // DAV-M200 MAD accumulates in its destination; it cannot read a separate L0C buffer.
    // Keep this contract active in release builds, where PTO_ASSERT is disabled.
    if (dst.data() != acc.data()) {
        trap();
        return;
    }
    // Consecutive MADs need the previous L0C write to complete before reading it.
    pipe_barrier(PIPE_M);
    A1MatrixMultiply<false>(dst, lhs, rhs);
}

template <typename DstTile, typename SrcTile>
PTO_INTERNAL void A1AccumulatorToVector(DstTile& dst, SrcTile& src)
{
    detail::CheckA1NarrowMatrixTile<SrcTile>();
    detail::CheckA1NarrowMatrixTile<DstTile>();
    detail::CheckA1StorageTile<DstTile>();
    PTO_STATIC_ASSERT(SrcTile::Rows == DstTile::Rows, "A1 matrix writeback requires matching shapes.");
    PTO_STATIC_ASSERT(
        (SrcTile::Loc == TileType::Acc &&
         (std::is_same<typename SrcTile::DType, float>::value ||
          std::is_same<typename SrcTile::DType, int32_t>::value) &&
         !SrcTile::isRowMajor && SrcTile::SFractal == SLayout::RowMajor && SrcTile::SFractalSize == 1024 &&
         std::is_same<typename DstTile::DType, typename SrcTile::DType>::value),
        "A1 accumulator writeback requires matching FP32 or INT32 NZ Acc and ND Vec tiles.");
    // The single outer column of NZ fractals matches the Nx16 ND destination.
    copy_matrix_cc_to_ubuf(dst.data(), src.data(), 0, 1, SrcTile::Rows / 16, 0, 0, CRMODE_NONE);
}

// A complete Mx16 outer column of an NZ accumulator is physically contiguous.
// Keep the existing narrow transfer rather than treating a wide NZ accumulator
// as row-major ND. The compiler must own/validate the destination UB storage.
template <typename DstTile, typename SrcTile, typename Index>
PTO_INTERNAL void A1AccumulatorColumnToVector(DstTile& dst, SrcTile& src, Index column)
{
    detail::CheckA1NarrowMatrixTile<DstTile>();
    detail::CheckA1StorageTile<DstTile>();
    PTO_STATIC_ASSERT(
        (SrcTile::Loc == TileType::Acc && DstTile::Loc == TileType::Vec &&
         SrcTile::Rows == DstTile::Rows && SrcTile::Rows >= 16 &&
         SrcTile::Rows <= 2048 && SrcTile::Rows % 16 == 0 &&
         SrcTile::Cols >= 16 && SrcTile::Cols <= 512 && SrcTile::Cols % 16 == 0 &&
         SrcTile::ValidRow == SrcTile::Rows && SrcTile::ValidCol == SrcTile::Cols &&
         !SrcTile::isRowMajor && SrcTile::SFractal == SLayout::RowMajor &&
         SrcTile::SFractalSize == 1024 &&
         (std::is_same<typename SrcTile::DType, float>::value ||
          std::is_same<typename SrcTile::DType, int32_t>::value) &&
         std::is_same<typename DstTile::DType, typename SrcTile::DType>::value),
        "A1 column writeback requires a full NZ Acc and matching Mx16 ND Vec tile.");
    static_assert(std::is_integral<Index>::value, "A1 column offset must be an integer.");
    if constexpr (std::is_signed<Index>::value) {
        if (column < 0) {
            trap();
            return;
        }
    }
    if (column % 16 != 0 || column > SrcTile::Cols - 16) {
        trap();
        return;
    }
    copy_matrix_cc_to_ubuf(dst.data(), src.data() + column * SrcTile::Rows,
                           0, 1, SrcTile::Rows / 16, 0, 0, CRMODE_NONE);
}

template <typename DstTile, typename SrcTile>
PTO_INTERNAL void TEXTRACT_IMPL(DstTile& dst, SrcTile& src, uint16_t row, uint16_t column)
{
    if (row != 0) {
        trap();
        return;
    }
    A1AccumulatorColumnToVector(dst, src, column);
}

} // namespace pto
#endif // PTO_NPU_A1_TMATRIX_HPP
