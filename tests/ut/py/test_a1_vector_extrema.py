# Copyright (c) PyPTO Contributors.
# SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
"""Native A1 extrema interfaces, tail guards, and captured replay."""

import os
from pathlib import Path

import pytest
import torch

from simpler_setup import A1SingleLaunch, KernelCompiler


@pytest.fixture(scope="module", params=[torch.float16, torch.float32])
def extrema_image(request, tmp_path_factory):
    dtype = request.param
    directory = tmp_path_factory.mktemp("a1-native-extrema")
    source = Path(__file__).with_name("kernels") / "a1_vector_extrema.cpp"
    candidate = directory / "extrema.cpp"
    prefix = "#define PYPTO_TEST_FP16 1\n" if dtype == torch.float16 else ""
    candidate.write_text(prefix + source.read_text())
    (directory / "build").mkdir()
    image = KernelCompiler("a1").compile_single_launch(
        str(candidate), os.environ["PTO_ISA_ROOT"], build_dir=str(directory / "build")
    )
    return image, dtype


@pytest.mark.parametrize("graph", [False, True], ids=["ordinary", "captured-replay"])
def test_native_a1_extrema_interfaces(extrema_image, graph):
    image, dtype = extrema_image
    with A1SingleLaunch(image, device_id=0) as runner:
        if graph:
            resident = [runner.empty((1, 80), dtype) for _ in range(2)]
            resident += [runner.empty((1, 112), dtype) for _ in range(4)]
            replay = runner.prepare_graph([(0, 1, tuple(resident))])
        for seed in (91, 97, 101):
            generator = torch.Generator().manual_seed(seed)
            lhs = (torch.randn(1, 80, generator=generator) * 200).to(dtype)
            rhs = (torch.randn(1, 80, generator=generator) * 200).to(dtype)
            boundary = torch.tensor(
                [-float("inf"), -129, -128.5, -128, -127.5, -0.0, 0.0,
                 126.5, 127, 127.5, 128, float("inf")],
                dtype=dtype,
            )
            lhs[0, :boundary.numel()] = boundary
            rhs[0, :boundary.numel()] = boundary.flip(0)
            lhs[0, -1] = rhs[0, -1] = 3
            outputs = [torch.full((1, 112), 7.0, dtype=dtype) for _ in range(4)]
            if graph:
                for target, value in zip(resident, [lhs, rhs, *outputs], strict=True):
                    target.copy_from(value)
                replay()
                outputs = [tensor.to_cpu() for tensor in resident[2:]]
            else:
                runner(lhs, rhs, *outputs)
            expected = [
                torch.maximum(lhs, rhs), torch.minimum(lhs, rhs),
                torch.clamp_min(lhs, -128.0), torch.clamp_max(lhs, 127.0),
            ]
            for actual, golden in zip(outputs, expected, strict=True):
                torch.testing.assert_close(actual[:, 16:96], golden, rtol=0, atol=0)
                assert torch.equal(actual[:, :16], torch.full_like(actual[:, :16], 7))
                assert torch.equal(actual[:, 96:], torch.full_like(actual[:, 96:], 7))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
