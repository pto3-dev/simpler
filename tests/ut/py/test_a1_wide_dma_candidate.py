# Copyright (c) PyPTO Contributors.
# SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
"""Native wide DMA/move qualification with resident NZ strides and changing replay."""

import os
from pathlib import Path

import pytest
import torch


@pytest.mark.parametrize("integer,m,n,k,full_n,full_k,column,inner,expert,zz,repeats", [
    (True, 16, 16, 32, 64, 96, 16, 32, 1, False, 1),
    (True, 16, 256, 64, 768, 256, 256, 64, 1, False, 1),
    (True, 32, 256, 64, 512, 128, 256, 32, 1, True, 2),
    (True, 16, 512, 128, 1024, 256, 512, 64, 0, False, 2),
    (False, 16, 16, 16, 64, 96, 16, 32, 1, False, 1),
    (False, 16, 128, 128, 256, 256, 128, 64, 1, False, 1),
    (False, 32, 128, 64, 256, 128, 128, 32, 0, True, 2),
    (True, 32, 256, 64, 512, 128, 256, 32, 1, False, 2),
    (False, 32, 128, 64, 256, 128, 128, 32, 0, False, 2),
])
def test_a1_wide_dma_candidate(integer, m, n, k, full_n, full_k, column, inner, expert, zz, repeats, tmp_path):
    torch_npu = pytest.importorskip("torch_npu")
    isa = os.environ.get("PTO_ISA_ROOT")
    if not isa:
        pytest.skip("PTO_ISA_ROOT is required")
    from simpler_setup import A1BorrowedLaunch, KernelCompiler

    kernels = Path(__file__).with_name("kernels")
    definitions = {
        "INTEGER": int(integer), "M": m, "N": n, "K": k, "FULL_N": full_n,
        "FULL_K": full_k, "COLUMN": column, "INNER": inner, "EXPERT": expert,
        "ZZ": int(zz), "REPEATS": repeats,
    }
    wrapper = tmp_path / "case.cpp"
    wrapper.write_text("".join(f"#define A1_DMA_{key} {value}\n" for key, value in definitions.items())
                       + '#include "a1_wide_dma_candidate.cpp"\n')
    image = KernelCompiler("a1").compile_single_launch(
        str(wrapper), isa, extra_include_dirs=[str(kernels)], build_dir=str(tmp_path)
    )
    torch.npu.set_device(0)
    torch_npu.npu.set_compile_mode(jit_compile=False)
    dtype = torch.int8 if integer else torch.float16
    result_dtype = torch.int32 if integer else torch.float32
    c0 = 32 if integer else 16
    x = torch.zeros((m, full_k), dtype=dtype, device="npu:0")
    weights = torch.zeros((2 * full_k // c0 * full_n, c0), dtype=dtype, device="npu:0")
    output = torch.full((m, n + 32), -70001, dtype=result_dtype, device="npu:0")
    generator = torch.Generator().manual_seed(310640 + m + n + k + expert + zz)
    with A1BorrowedLaunch(image, device_id=0) as launch:
        call = launch.prepare(x, weights, output, blocks=1)
        call()
        torch.npu.synchronize()
        assert torch.equal(output[:, 16:-16].cpu(), torch.zeros((m, n), dtype=result_dtype))
        graph = torch.npu.NPUGraph()
        try:
            with torch.npu.graph(graph):
                call()
            for replay in range(4):
                lhs = torch.randint(-3, 4, (m, full_k), generator=generator).to(dtype)
                rhs = torch.randint(-3, 4, (2, full_n, full_k), generator=generator).to(dtype)
                if integer and replay == 3:
                    lhs[0, inner:inner + 4] = torch.tensor([-128, 127, -1, 1], dtype=dtype)
                    rhs[expert, column, inner:inner + 4] = torch.tensor([127, -128, -1, 1], dtype=dtype)
                if not integer:
                    lhs = (lhs / 8).half()
                    rhs = (rhs / 8).half()
                packed = rhs.reshape(2, full_n // 16, 16, full_k // c0, c0).permute(0, 3, 1, 2, 4)
                packed = packed.contiguous().reshape(2 * full_k // c0 * full_n, c0)
                expected = (lhs[:, inner:inner + k].double()
                            @ rhs[expert, column:column + n, inner:inner + k].double().T
                            * repeats).to(result_dtype)
                x.copy_(lhs)
                weights.copy_(packed)
                output.fill_(-70001)
                graph.replay()
                actual = output.cpu()
                assert torch.equal(actual[:, 16:-16], expected), definitions
                assert torch.equal(actual[:, :16], torch.full((m, 16), -70001, dtype=result_dtype))
                assert torch.equal(actual[:, -16:], torch.full((m, 16), -70001, dtype=result_dtype))
        finally:
            graph.reset()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
