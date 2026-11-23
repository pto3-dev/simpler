/* Copyright (c) PyPTO Contributors.
 * SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
 */
#include <pto/pto-inst.hpp>
#include "tensor.h"

using Tile = pto::Tile<pto::TileType::Vec, float, 1, 256>;
using Global = pto::GlobalTensor<float, pto::Shape<1, 1, 1, 1, 256>, pto::Stride<1, 1, 1, 256, 1>>;

extern "C" __global__ AICORE void StaticGraphAdd(__gm__ int64_t *args) {
    auto *source = reinterpret_cast<__gm__ Tensor *>(args[0]);
    auto *other = reinterpret_cast<__gm__ Tensor *>(args[1]);
    auto *output = reinterpret_cast<__gm__ Tensor *>(args[2]);
    const uint32_t offset = get_block_idx() * 256;
    Tile a, b, c;
    pto::TASSIGN<0>(a);
    pto::TASSIGN<4096>(b);
    pto::TASSIGN<8192>(c);
    Global ga(reinterpret_cast<__gm__ float *>(source->buffer.addr) + source->start_offset + offset);
    Global gb(reinterpret_cast<__gm__ float *>(other->buffer.addr) + other->start_offset + offset);
    Global gc(reinterpret_cast<__gm__ float *>(output->buffer.addr) + output->start_offset + offset);
    pto::TLOAD(a, ga);
    pto::TLOAD(b, gb);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    pto::TADD(c, a, b);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    pto::TSTORE(gc, c);
}
