# Copyright (c) PyPTO Contributors.
# SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
"""Check one-rounding semantics and tail lanes of vector AXPY across graph replays."""
import os
from pathlib import Path

import torch

from simpler_setup import A1SingleLaunch, KernelCompiler


def test_fp32_axpy_replay(tmp_path):
    source = Path(__file__).with_name("kernels") / "a1_fp32_axpy.cpp"
    image = KernelCompiler("a1").compile_single_launch(
        str(source), os.environ["PTO_ISA_ROOT"], build_dir=str(tmp_path)
    )
    alpha = 1.0 + 2.0**-23
    with A1SingleLaunch(image, device_id=0) as runner:
        inputs = [runner.empty((1, 80), torch.float32) for _ in range(2)]
        out = runner.empty((1, 112), torch.float32)
        replay = runner.prepare_graph([(0, 1, (*inputs, out))])
        for seed in (3, 17):
            gen = torch.Generator().manual_seed(seed)
            x = torch.rand((1, 80), generator=gen) + 1
            acc = -(x * alpha)
            expected = (x.double() * alpha + acc.double()).float()
            assert torch.count_nonzero(expected) > 0
            inputs[0].copy_from(x)
            inputs[1].copy_from(acc)
            guarded = torch.full((1, 112), 3.0)
            out.copy_from(guarded)
            replay()
            guarded[:, 16:96] = expected
            assert torch.equal(out.to_cpu().view(torch.int32), guarded.view(torch.int32))
