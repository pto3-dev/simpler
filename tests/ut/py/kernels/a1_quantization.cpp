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

template <typename T>
using Tile = pto::Tile<pto::TileType::Vec, T, 16, 128>;
template <typename T>
using Global = pto::GlobalTensor<T, pto::Shape<1, 1, 1, 16, 128>, pto::Stride<1, 1, 1, 128, 1>>;

extern "C" __global__ AICORE void SingleLaunchEntry(__gm__ int64_t *args) {
    Tile<float> values, expanded;
    Tile<half> halves;
    Tile<int32_t> rounded;
    Tile<int8_t> quantized;
    pto::TASSIGN<0>(values);
    pto::TASSIGN<8192>(halves);
    pto::TASSIGN<12288>(rounded);
    pto::TASSIGN<20480>(quantized);
    pto::TASSIGN<22528>(expanded);
    Global<float> input(reinterpret_cast<__gm__ float *>(reinterpret_cast<__gm__ Tensor *>(args[0])->buffer.addr));
    Global<half> halfInput(reinterpret_cast<__gm__ half *>(reinterpret_cast<__gm__ Tensor *>(args[1])->buffer.addr));
    Global<int32_t> intOutput(reinterpret_cast<__gm__ int32_t *>(reinterpret_cast<__gm__ Tensor *>(args[2])->buffer.addr
    ));
    Global<int8_t> byteOutput(reinterpret_cast<__gm__ int8_t *>(reinterpret_cast<__gm__ Tensor *>(args[3])->buffer.addr)
    );
    Global<float> floatOutput(reinterpret_cast<__gm__ float *>(reinterpret_cast<__gm__ Tensor *>(args[4])->buffer.addr)
    );
    pto::TLOAD(values, input);
    pto::Event<pto::Op::TLOAD, pto::Op::TCVT, false> loaded = pto::TLOAD(halves, halfInput);
    loaded.Wait();
    pto::TCVT(rounded, values, pto::RoundMode::CAST_RINT, pto::SaturationMode::OFF);
    pipe_barrier(PIPE_V);
    pto::TCVT(expanded, rounded, pto::RoundMode::CAST_NONE, pto::SaturationMode::OFF);
    pto::TCVT(quantized, halves, pto::RoundMode::CAST_TRUNC, pto::SaturationMode::OFF);
    pto::Event<pto::Op::TCVT, pto::Op::TSTORE_VEC, false> converted(pto::RecordEvent{});
    pto::TSTORE(intOutput, rounded, converted);
    pto::TSTORE(byteOutput, quantized);
    pto::TSTORE(floatOutput, expanded);
    pipe_barrier(PIPE_ALL);
}
