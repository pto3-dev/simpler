# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""A1 quantization conversion contracts, including ties and integer wraparound."""

import ctypes
import os
import shutil
import subprocess
from pathlib import Path

import pytest
import torch

from simpler_setup import A1SingleLaunch, KernelCompiler


@pytest.mark.parametrize("saturate", [False, True])
def test_host_half_to_int8_all_encodings(tmp_path, saturate):
    isa_root = Path(__file__).resolve().parents[5] / "pto-isa-a1"
    source = tmp_path / "quant_bits.cpp"
    source.write_text(
        "#include <pto/npu/a1/SoftQuantization.hpp>\n"
        'extern "C" void convert(const uint16_t* src, int8_t* dst, unsigned n) {\n'
        "for (unsigned i = 0; i < n; ++i) "
        f"dst[i] = pto::detail::A1Fp16ToInt8Trunc(src[i], {str(saturate).lower()});\n}}\n"
    )
    output = tmp_path / "quant_bits.so"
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
            str(source),
            "-o",
            str(output),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    library = ctypes.CDLL(str(output))
    library.convert.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32]
    library.convert.restype = None
    bits = torch.arange(65536, dtype=torch.int32).to(torch.int16)
    result = torch.empty(65536, dtype=torch.int8)
    library.convert(bits.data_ptr(), result.data_ptr(), bits.numel())
    # A2's non-saturating conversion narrows through INT32, not the ARM CPU
    # half->INT16 shortcut (which clips values above 32767).
    expected = bits.view(torch.float16).float()
    if saturate:
        expected = expected.trunc().clamp(-128, 127).nan_to_num(0)
    assert torch.equal(result, expected.to(torch.int8))


def test_a1_automatic_event_counter_is_rejected(tmp_path):
    if shutil.which("ccec") is None:
        pytest.skip("requires the CANN compiler")
    isa_root = Path(__file__).resolve().parents[5] / "pto-isa-a1"
    source = Path(__file__).parent / "kernels/a1_quantization.cpp"
    text = source.read_text()
    assert text.count(", false>") == 2
    candidate = tmp_path / "a1_unsupported_automatic_events.cpp"
    candidate.write_text(text.replace(", false>", ", true>"))
    with pytest.raises(RuntimeError, match="A1 events require explicit token IDs"):
        KernelCompiler("a1").compile_single_launch(str(candidate), str(isa_root))


@pytest.mark.requires_hardware("a1")
@pytest.mark.parametrize("graph", [False, True])
@pytest.mark.parametrize("saturate", [False, True])
@pytest.mark.parametrize("repeat", range(3))
@pytest.mark.parametrize("mirror_input", [pytest.param(False, id="roundtrip"), pytest.param(True, id="mirror_input")])
def test_native_quantization_conversions(graph, saturate, repeat, mirror_input, pytestconfig, tmp_path):
    if pytestconfig.getoption("--platform") != "a1":
        pytest.skip("requires explicit A1 hardware selection")
    isa_root = Path(__file__).resolve().parents[5] / "pto-isa-a1"
    source = Path(__file__).parent / "kernels/a1_quantization.cpp"
    text = source.read_text()
    if mirror_input:
        store = "pto::TSTORE(floatOutput, expanded);"
        assert text.count(store) == 1
        text = text.replace(store, "pto::TSTORE(floatOutput, values);")
        conversion = "pto::TCVT(expanded, rounded, pto::RoundMode::CAST_NONE, pto::SaturationMode::OFF);"
        assert text.count(conversion) == 1
        text = text.replace(conversion, "")
    if saturate:
        text = text.replace("pto::SaturationMode::OFF", "pto::SaturationMode::ON", 1).replace(
            "pto::RoundMode::CAST_TRUNC, pto::SaturationMode::OFF",
            "pto::RoundMode::CAST_TRUNC, pto::SaturationMode::ON",
        )
    candidate = tmp_path / "a1_quantization_variant.cpp"
    candidate.write_text(text)
    source = candidate
    image = KernelCompiler("a1").compile_single_launch(str(source), str(isa_root))
    # Every half encoding, plus positive/negative integer and halfway FP32 values.
    bits = torch.arange(65536, dtype=torch.int32).to(torch.int16)
    with A1SingleLaunch(image, device_id=0) as runner:
        if graph:
            resident = [
                runner.empty((16, 128), dtype)
                for dtype in (torch.float32, torch.float16, torch.int32, torch.int8, torch.float32)
            ]
            replay = runner.prepare_graph([(0, 1, tuple(resident))])
        for base in range(0, 65536, 2048):
            integers = torch.arange(base - 32768, base - 30720, dtype=torch.float32)
            values = (integers * 0.5).reshape(16, 128)
            expected_rounded = values.round().to(torch.int32)
            halves = bits[base : base + 2048].view(torch.float16).reshape(16, 128)
            if graph:
                resident[0].copy_from(values)
                resident[1].copy_from(halves)
                replay()
                rounded, quantized, expanded = [tensor.to_cpu() for tensor in resident[2:]]
            else:
                rounded = torch.empty_like(values, dtype=torch.int32)
                quantized = torch.empty_like(halves, dtype=torch.int8)
                expanded = torch.empty_like(values)
                runner(values, halves, rounded, quantized, expanded)
            input_value = resident[0].to_cpu() if graph else values
            assert torch.equal(rounded, expected_rounded), (
                f"base={base} graph={graph} saturation={saturate} "
                f"input0={input_value.flatten()[0].item()} rounded0={rounded.flatten()[0].item()} "
                f"expanded0={expanded.flatten()[0].item()} expected0={expected_rounded.flatten()[0].item()} "
                f"mismatches={(rounded != expected_rounded).nonzero().tolist()}"
            )
            expected = halves.float()
            if saturate:
                expected = expected.trunc().clamp(-128, 127).nan_to_num(0)
            assert torch.equal(quantized, expected.to(torch.int8))
            assert torch.equal(expanded, values if mirror_input else rounded.float())


@pytest.mark.parametrize("graph", [False, True])
@pytest.mark.parametrize("rows,cols", [(16, 128), (1, 32), (1, 96), (1, 160), (1, 32768)])
@pytest.mark.parametrize("alias", [False, True])
def test_a1_native_saturating_int8_all_half_encodings(tmp_path, graph, rows, cols, alias):
    """Qualify the native saturating vector conversion over every FP16 encoding."""
    isa = os.environ.get("PTO_ISA_ROOT")
    if not isa or shutil.which("ccec") is None:
        pytest.skip("requires explicitly selected A1 ISA and CANN")
    original = Path(__file__).parent / "kernels/a1_saturating_int8_native.cpp"
    source = tmp_path / "quant_shape.cpp"
    source.write_text(
        f"#define PYPTO_TEST_ROWS {rows}\n#define PYPTO_TEST_COLS {cols}\n"
        f'#define PYPTO_TEST_ALIAS {int(alias)}\n#include "{original}"\n'
    )
    image = KernelCompiler("a1").compile_single_launch(str(source), isa, build_dir=str(tmp_path))
    bits = torch.arange(65536, dtype=torch.int32).to(torch.int16)
    count = rows * cols
    bases = range(0, 65536, count) if count == 2048 else (0, 0x3C00, 0x57C0, 0x7C00, 0xBC00, 0xFC00)
    with A1SingleLaunch(image, device_id=0) as runner:
        if graph:
            source_tensor = runner.empty((rows, cols), torch.float16)
            destination = runner.empty((rows, cols), torch.int8)
            replay = runner.prepare_graph([(0, 1, (source_tensor, destination))])
        for base in bases:
            indices = (torch.arange(count) + base) % 65536
            values = bits[indices].view(torch.float16).reshape(rows, cols)
            if graph:
                source_tensor.copy_from(values)
                replay()
                actual = destination.to_cpu()
            else:
                actual = torch.empty((rows, cols), dtype=torch.int8)
                runner(values, actual)
            expected = values.float().trunc().clamp(-128, 127).nan_to_num(0).to(torch.int8)
            assert torch.equal(actual, expected), f"base={base} graph={graph} mismatches={int((actual != expected).sum())}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
