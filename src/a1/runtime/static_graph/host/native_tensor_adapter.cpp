/* Copyright (c) PyPTO Contributors.
 * SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
 */
#include <cstring>
#include "native_tensor_adapter.h"
#include "tensormap_and_ringbuffer/tensor.h"

namespace simpler::a1 {
size_t NativeDescriptorBytes() { return sizeof(simpler::tmr::Tensor); }

std::vector<uint8_t> EncodeNativeDescriptors(const std::vector<ChipTensor> &boundary) {
    std::vector<uint8_t> bytes(boundary.size() * NativeDescriptorBytes());
    for (size_t i = 0; i < boundary.size(); ++i) {
        const auto tensor = simpler::tmr::Tensor::from_boundary(boundary[i]);
        std::memcpy(bytes.data() + i * sizeof(tensor), &tensor, sizeof(tensor));
    }
    return bytes;
}
}  // namespace simpler::a1
