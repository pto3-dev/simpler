# Copyright (c) PyPTO Contributors.
# SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
"""Qualify candidate A1 wide MAD and NZ-column writeback before compiler promotion."""

import os
from pathlib import Path

import pytest
import torch


@pytest.mark.parametrize("production", [False, True], ids=["private", "production"])
@pytest.mark.parametrize("integer,n,k,repeats", [
    (True, 16, 32, 1),
    (True, 256, 64, 1),
    (True, 512, 64, 2),
    (False, 16, 16, 1),
    (False, 128, 128, 1),
    (False, 128, 128, 2),
])
def test_a1_wide_matrix_candidate(integer, n, k, repeats, production, tmp_path):
    torch_npu = pytest.importorskip("torch_npu")
    isa = os.environ.get("PTO_ISA_ROOT")
    if not isa:
        pytest.skip("PTO_ISA_ROOT is required for the selected 310P device")
    from simpler_setup import A1BorrowedLaunch, KernelCompiler

    kernels = Path(__file__).with_name("kernels")
    wrapper = tmp_path / "case.cpp"
    wrapper.write_text(
        f"#define A1_TEST_PRODUCTION {int(production)}\n"
        f"#define A1_TEST_INTEGER {int(integer)}\n"
        f"#define A1_TEST_N {n}\n#define A1_TEST_K {k}\n#define A1_TEST_REPEATS {repeats}\n"
        '#include "a1_wide_matrix_candidate.cpp"\n'
    )
    image = KernelCompiler("a1").compile_single_launch(
        str(wrapper), isa, extra_include_dirs=[str(kernels)], build_dir=str(tmp_path)
    )
    torch.npu.set_device(0)
    torch_npu.npu.set_compile_mode(jit_compile=False)
    input_type = torch.int8 if integer else torch.float16
    output_type = torch.int32 if integer else torch.float32
    pack = 32 if integer else 16
    x = torch.zeros((16, k), dtype=input_type, device="npu:0")
    weight = torch.zeros((k // pack * n, pack), dtype=input_type, device="npu:0")
    output = torch.full((16, n + 32), -70001, dtype=output_type, device="npu:0")
    generator = torch.Generator().manual_seed(310640 + n + k + repeats)
    with A1BorrowedLaunch(image, device_id=0) as launch:
        call = launch.prepare(x, weight, output, blocks=1)
        call()
        torch.npu.synchronize()
        actual = output.cpu()
        assert torch.equal(actual[:, 16:n + 16], torch.zeros((16, n), dtype=output_type))
        graph = torch.npu.NPUGraph()
        try:
            with torch.npu.graph(graph):
                call()
            for replay in range(3):
                lhs = torch.randint(-3, 4, (16, k), generator=generator).to(input_type)
                rhs = torch.randint(-3, 4, (k, n), generator=generator).to(input_type)
                if integer and replay == 2:
                    lhs[0, :4] = torch.tensor([-128, 127, -1, 1], dtype=input_type)
                    rhs[:4, 0] = torch.tensor([127, -128, -1, 1], dtype=input_type)
                if not integer:
                    lhs = (lhs / 8).half()
                    rhs = (rhs / 8).half()
                packed = rhs.reshape(k // pack, pack, n // 16, 16).permute(0, 2, 3, 1)
                packed = packed.contiguous().reshape(k // pack * n, pack)
                expected = (lhs.double() @ rhs.double() * repeats).to(output_type)
                x.copy_(lhs)
                weight.copy_(packed)
                output.fill_(-70001)
                graph.replay()
                actual = output.cpu()
                assert torch.equal(actual[:, 16:n + 16], expected), (integer, n, k, repeats, replay)
                assert torch.equal(actual[:, :16], torch.full((16, 16), -70001, dtype=output_type))
                assert torch.equal(actual[:, n + 16:], torch.full((16, 16), -70001, dtype=output_type))
        finally:
            graph.reset()
