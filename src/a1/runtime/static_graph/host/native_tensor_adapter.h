/* Copyright (c) PyPTO Contributors.
 * SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
 */
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>
#include "task_interface/tensor.h"

namespace simpler::a1 {
size_t NativeDescriptorBytes();
std::vector<uint8_t> EncodeNativeDescriptors(const std::vector<ChipTensor> &boundary);
}  // namespace simpler::a1
