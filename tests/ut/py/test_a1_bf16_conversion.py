# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Bit-exact A1 software BF16 conversion, independent of model precision tolerances."""

import ctypes
import shutil
import subprocess
from pathlib import Path

import pytest
import torch

from simpler_setup import A1SingleLaunch, KernelCompiler


def test_host_bf16_conversion_bits(tmp_path):
    isa_root = Path(__file__).resolve().parents[5] / "pto-isa-a1"
    wrapper = tmp_path / "bf16_bits.cpp"
    wrapper.write_text(
        "#include <pto/npu/a1/SoftBF16.hpp>\n"
        'extern "C" void expand(const uint16_t* src, uint32_t* dst, uint32_t n) {\n'
        "  for (uint32_t i = 0; i < n; ++i) dst[i] = pto::detail::A1Bf16ToFp32Bits(src[i]);\n}\n"
        'extern "C" void narrow(const uint32_t* src, uint16_t* dst, uint32_t n) {\n'
        "  for (uint32_t i = 0; i < n; ++i) dst[i] = pto::detail::A1Fp32ToBf16Bits(src[i]);\n}\n"
    )
    output = tmp_path / "bf16_bits.so"
    subprocess.run(
        [
            shutil.which("clang++") or shutil.which("ccec") or "g++",
            "-x",
            "c++",
            "-std=c++17",
            "-shared",
            "-fPIC",
            "-D__CPU_SIM",
            f"-I{isa_root / 'include'}",
            str(wrapper),
            "-o",
            str(output),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    library = ctypes.CDLL(str(output))
    for name in ("expand", "narrow"):
        getattr(library, name).argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32]
        getattr(library, name).restype = None
    words = torch.arange(65536, dtype=torch.int32)
    storage = words.to(torch.int16)
    expanded = torch.empty_like(words)
    library.expand(storage.data_ptr(), expanded.data_ptr(), words.numel())
    assert torch.equal(expanded, words << 16)
    for low in (0, 0x7FFF, 0x8000, 0x8001, 0xFFFF):
        inputs = (words << 16) | low
        result = torch.empty_like(storage)
        library.narrow(inputs.data_ptr(), result.data_ptr(), words.numel())
        values = inputs.view(torch.float32)
        ordinary = ~torch.isnan(values)
        assert torch.equal(result[ordinary], values.to(torch.bfloat16).view(torch.int16)[ordinary])
        assert torch.equal(torch.isnan(result.view(torch.bfloat16)), torch.isnan(values))


@pytest.mark.requires_hardware("a1")
@pytest.mark.parametrize("narrowing_alias", [False, True])
def test_native_bf16_conversion_bits(tmp_path, narrowing_alias):
    library = ctypes.CDLL("libascendcl.so")
    library.aclrtGetSocName.restype = ctypes.c_char_p
    assert library.aclrtGetSocName().startswith(b"Ascend310P")
    source = Path(__file__).parent / "kernels/a1_bf16_cast.cpp"
    if narrowing_alias:
        alias_source = tmp_path / "a1_bf16_alias.cpp"
        alias_source.write_text(
            source.read_text().replace("pto::TASSIGN<20480>(rounded);", "pto::TASSIGN<4096>(rounded);")
        )
        source = alias_source
    isa_root = Path(__file__).resolve().parents[5] / "pto-isa-a1"
    assert (isa_root / "include/pto/npu/a1/SoftBF16.hpp").is_file()
    image = KernelCompiler("a1").compile_single_launch(str(source), str(isa_root))
    words = torch.arange(65536, dtype=torch.int32)
    low_words = [0, 0x7FFF, 0x8000, 0x8001, 0xFFFF]
    with A1SingleLaunch(image, device_id=0) as runner:
        for low in low_words:
            for base in range(0, words.numel(), 2048):
                upper = words[base : base + 2048]
                bf16 = upper.to(torch.int16).reshape(16, 128)
                fp32 = ((upper << 16) | low).view(torch.float32).reshape(16, 128)
                expanded = torch.empty_like(fp32)
                rounded = torch.empty_like(bf16)
                runner(bf16.view(torch.bfloat16), fp32, expanded, rounded.view(torch.bfloat16))
                assert torch.equal(expanded.view(torch.int32), (upper << 16).reshape(16, 128))
                expected = fp32.to(torch.bfloat16)
                finite_or_inf = ~torch.isnan(fp32)
                assert torch.equal(rounded[finite_or_inf], expected.view(torch.int16)[finite_or_inf])
                assert torch.equal(torch.isnan(rounded.view(torch.bfloat16)), torch.isnan(fp32))
                nan = torch.isnan(fp32)
                if nan.any():
                    assert torch.equal(
                        (rounded[nan].to(torch.int32) & 0x40),
                        torch.full_like(rounded[nan], 0x40, dtype=torch.int32),
                    )


@pytest.mark.requires_hardware("a1")
def test_native_bf16_resident_graph_views(tmp_path):
    source = Path(__file__).parent / "kernels/a1_bf16_cast.cpp"
    isa_root = Path(__file__).resolve().parents[5] / "pto-isa-a1"
    image = KernelCompiler("a1").compile_single_launch(str(source), str(isa_root))
    shape = (16, 128)
    with A1SingleLaunch(image, device_id=0) as runner:
        bf16_input = runner.upload(torch.zeros(shape, dtype=torch.bfloat16))
        fp32_input = runner.upload(torch.zeros(shape, dtype=torch.float32))
        expanded_storage = runner.upload(torch.full((2112,), -3.0, dtype=torch.float32))
        rounded_storage = runner.upload(torch.full((2112,), -3.0, dtype=torch.bfloat16))
        expanded = expanded_storage.view(shape, offset_elements=32)
        rounded = rounded_storage.view(shape, offset_elements=32)
        graph = runner.prepare_graph([(0, 1, (bf16_input, fp32_input, expanded, rounded))])
        for seed in (127, 131, 137):
            generator = torch.Generator().manual_seed(seed)
            values = torch.randn(shape, generator=generator)
            bits = values.to(torch.bfloat16)
            bf16_input.copy_from(bits)
            fp32_input.copy_from(values)
            graph()
            assert torch.equal(expanded.to_cpu().view(torch.int32), bits.float().view(torch.int32))
            assert torch.equal(rounded.to_cpu().view(torch.int16), bits.view(torch.int16))
            for storage in (expanded_storage, rounded_storage):
                actual = storage.to_cpu()
                assert torch.equal(actual[:32], torch.full_like(actual[:32], -3.0))
                assert torch.equal(actual[-32:], torch.full_like(actual[-32:], -3.0))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
