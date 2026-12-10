/* Copyright (c) PyPTO Contributors.
 * SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
 */
#include <pto/pto-inst.hpp>
#include "tensor.h"

using Element = float;
using Tile = pto::Tile<pto::TileType::Vec, Element, 1, 80>;
using Global = pto::GlobalTensor<Element, pto::Shape<1, 1, 1, 1, 80>,
                                pto::Stride<1, 1, 1, 80, 1>>;

__aicore__ inline __gm__ Element *Address(__gm__ int64_t *args, unsigned index) {
    auto *tensor = reinterpret_cast<__gm__ Tensor *>(args[index]);
    return reinterpret_cast<__gm__ Element *>(tensor->buffer.addr) + tensor->start_offset;
}

extern "C" __global__ AICORE void SingleLaunchEntry(__gm__ int64_t *args) {
    Tile src, dst;
    pto::TASSIGN<0>(src);
    pto::TASSIGN<512>(dst);
    Global x(Address(args, 0)), acc(Address(args, 1)), out(Address(args, 2) + 16);
    pto::TLOAD(src, x);
    pto::TLOAD(dst, acc);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    pto::TAXPY(dst, src, 1.00000011920928955078125f);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    pto::TSTORE(out, dst);
    pipe_barrier(PIPE_ALL);
}
