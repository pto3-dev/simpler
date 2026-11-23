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

using Element = float;
constexpr unsigned ROWS = 16;
constexpr unsigned COLS = 128;
using MathTile = pto::Tile<pto::TileType::Vec, Element, ROWS, COLS>;
using Global = pto::GlobalTensor<Element, pto::Shape<1, 1, 1, ROWS, COLS>, pto::Stride<1, 1, 1, COLS, 1>>;

extern "C" __global__ AICORE void SingleLaunchEntry(__gm__ int64_t *args) {
    MathTile values, output;
    pto::TASSIGN<0>(values);
    pto::TASSIGN<8192>(output);
    Global source(reinterpret_cast<__gm__ Element *>(reinterpret_cast<__gm__ Tensor *>(args[0])->buffer.addr));
    Global target(reinterpret_cast<__gm__ Element *>(reinterpret_cast<__gm__ Tensor *>(args[1])->buffer.addr));
    pto::Event<pto::Op::TLOAD, pto::Op::TABS, false> loaded = pto::TLOAD(values, source);
    loaded.Wait();
    pto::TABS(output, values);
    pipe_barrier(PIPE_V);
    pto::TMULS(output, output, Element(0.5));
    pipe_barrier(PIPE_V);
    pto::TADDS(output, output, Element(1.0));
    pipe_barrier(PIPE_V);
    pto::TSQRT(output, output);
    pto::Event<pto::Op::TSQRT, pto::Op::TSTORE_VEC, false> ready(pto::RecordEvent{});
    pto::TSTORE(target, output, ready);
    pipe_barrier(PIPE_ALL);
}
