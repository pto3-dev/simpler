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

using Bf16Tile = pto::Tile<pto::TileType::Vec, bfloat16_t, 16, 128>;
using Fp32Tile = pto::Tile<pto::TileType::Vec, float, 16, 128>;
template <typename T>
using Global = pto::GlobalTensor<T, pto::Shape<1, 1, 1, 16, 128>, pto::Stride<1, 1, 1, 128, 1>>;

extern "C" __global__ AICORE void SingleLaunchEntry(__gm__ int64_t *args) {
    auto *bf16Input = reinterpret_cast<__gm__ Tensor *>(args[0]);
    auto *fp32Input = reinterpret_cast<__gm__ Tensor *>(args[1]);
    auto *fp32Output = reinterpret_cast<__gm__ Tensor *>(args[2]);
    auto *bf16Output = reinterpret_cast<__gm__ Tensor *>(args[3]);
    Bf16Tile inputBits, rounded;
    Fp32Tile values, expanded;
    pto::TASSIGN<0>(inputBits);
    pto::TASSIGN<4096>(values);
    pto::TASSIGN<12288>(expanded);
    pto::TASSIGN<20480>(rounded);
    Global<bfloat16_t> sourceBits(reinterpret_cast<__gm__ bfloat16_t *>(bf16Input->buffer.addr));
    Global<float> sourceValues(reinterpret_cast<__gm__ float *>(fp32Input->buffer.addr));
    Global<float> destinationValues(reinterpret_cast<__gm__ float *>(fp32Output->buffer.addr));
    Global<bfloat16_t> destinationBits(reinterpret_cast<__gm__ bfloat16_t *>(bf16Output->buffer.addr));
    pto::TLOAD(inputBits, sourceBits);
    pto::Event<pto::Op::TLOAD, pto::Op::TCVT, false> loaded = pto::TLOAD(values, sourceValues);
    loaded.Wait();
    pto::TCVT(expanded, inputBits, pto::RoundMode::CAST_NONE, pto::SaturationMode::OFF);
    pto::TCVT(rounded, values, pto::RoundMode::CAST_RINT, pto::SaturationMode::OFF);
    pto::Event<pto::Op::TCVT, pto::Op::TSTORE_VEC, false> converted(pto::RecordEvent{});
    pto::TSTORE(destinationValues, expanded, converted);
    pto::TSTORE(destinationBits, rounded);
}
