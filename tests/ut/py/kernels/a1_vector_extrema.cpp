/* Copyright (c) PyPTO Contributors.
 * SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
 */
#include <pto/pto-inst.hpp>
#include "tensor.h"

#ifdef PYPTO_TEST_FP16
using Element = half;
#else
using Element = float;
#endif

using Tile = pto::Tile<pto::TileType::Vec, Element, 1, 80>;
using Global = pto::GlobalTensor<Element, pto::Shape<1, 1, 1, 1, 80>,
                                pto::Stride<1, 1, 1, 80, 1>>;

__aicore__ inline __gm__ Element *Address(__gm__ int64_t *args, unsigned index) {
    auto *tensor = reinterpret_cast<__gm__ Tensor *>(args[index]);
    return reinterpret_cast<__gm__ Element *>(tensor->buffer.addr) + tensor->start_offset;
}

extern "C" __global__ AICORE void SingleLaunchEntry(__gm__ int64_t *args) {
    Tile lhs, rhs, maximum, minimum, lower, upper, lowBound, highBound;
    pto::TASSIGN<0>(lhs);
    pto::TASSIGN<1024>(rhs);
    pto::TASSIGN<2048>(maximum);
    pto::TASSIGN<3072>(minimum);
    pto::TASSIGN<4096>(lower);
    pto::TASSIGN<5120>(upper);
    pto::TASSIGN<6144>(lowBound);
    pto::TASSIGN<7168>(highBound);
    Global a(Address(args, 0)), b(Address(args, 1));
    Global outMax(Address(args, 2) + 16), outMin(Address(args, 3) + 16);
    Global outLower(Address(args, 4) + 16), outUpper(Address(args, 5) + 16);
    pto::TLOAD(lhs, a);
    pto::TLOAD(rhs, b);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    pto::TMAX(maximum, lhs, rhs);
    pto::TMIN(minimum, lhs, rhs);
    pto::TEXPANDS(lowBound, static_cast<Element>(-128.0f));
    pto::TEXPANDS(highBound, static_cast<Element>(127.0f));
    pipe_barrier(PIPE_V);
    pto::TMAX(lower, lhs, lowBound);
    pto::TMIN(upper, lhs, highBound);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    pto::TSTORE(outMax, maximum);
    pto::TSTORE(outMin, minimum);
    pto::TSTORE(outLower, lower);
    pto::TSTORE(outUpper, upper);
    pipe_barrier(PIPE_ALL);
}
