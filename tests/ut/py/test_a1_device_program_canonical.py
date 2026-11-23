# SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
"""Cross-core root dependencies through canonical resources and declarative plans."""

import gc
import hashlib
import os
from pathlib import Path

import pytest
import torch
from pypto.runtime.kernel_compiler import KernelCompiler
from simpler_setup import a1_single_launch
from simpler_setup.a1_device_program import A1DeviceProgram
from simpler_setup.a1_device_program_codegen import compose_leaf, compose_root
from simpler_setup.a1_kernel_plan import A1KernelPlan
from torch_npu import npu


@pytest.fixture(scope="module")
def images(tmp_path_factory):
    directory = tmp_path_factory.mktemp("a1-canonical-device-program")
    original = (
        Path(__file__)
        .with_name("kernels")
        .joinpath("a1_static_graph_add.cpp")
        .read_text()
    )
    original = original.replace(
        "source->start_offset + offset",
        "source->start_offset + ((offset + 256) % 2048)",
    )
    compiler = KernelCompiler("a1")
    binaries, bodies, includes = [], [], []
    for index, operation in enumerate(("TADD", "TSUB")):
        source = directory / f"leaf_{index}.cpp"
        source.write_text(
            original.replace("pto::TADD(c, a, b)", f"pto::{operation}(c, a, b)")
        )
        build = directory / f"leaf_{index}"
        build.mkdir()
        binaries.append(
            compiler.compile_incore(
                str(source),
                core_type="aic",
                runtime_name="host_build_graph",
                pto_isa_root=os.environ["PTO_ISA_ROOT"],
                build_dir=str(build),
            )
        )
        body, external = compose_leaf(source, [], index)
        bodies.append(body)
        includes.extend(external)
    source = directory / "root.cpp"
    source.write_text(compose_root(bodies, includes))
    build = directory / "root"
    build.mkdir()
    root = compiler.compile_incore(
        str(source),
        core_type="aic",
        runtime_name="host_build_graph",
        pto_isa_root=os.environ["PTO_ISA_ROOT"],
        build_dir=str(build),
    )
    return binaries, root


@pytest.mark.parametrize("stages", [1, 2, 7, 48, 817])
def test_cross_core_device_root_replay_and_pinned_child_lifetime(
    images, stages, monkeypatch
):
    def forbidden():
        pytest.fail(
            "The canonical device program must not create a legacy launch session"
        )

    monkeypatch.setattr(a1_single_launch, "_load_runtime", forbidden)
    npu.set_device(0)
    leaf_images, root_image = images
    source = torch.arange(2048, dtype=torch.float32, device="npu")
    other = torch.full_like(source, 3)
    buffers = [torch.empty_like(source), torch.empty_like(source)]
    factories = [A1KernelPlan(image) for image in leaf_images]
    bindings, current = [], source
    for stage in range(stages):
        output = buffers[stage % 2]
        bindings.append(factories[stage % 2].prepare(current, other, output, blocks=8))
        current = output
    for factory in factories:
        factory.close()
    program = A1DeviceProgram(
        bindings,
        root_image,
        {
            hashlib.sha256(image).hexdigest(): index
            for index, image in enumerate(leaf_images)
        },
        0,
    )
    graph = None
    stream = torch.npu.Stream()
    try:
        with pytest.raises(RuntimeError):
            program.worker.finalize_graph_run(program.children[0])
        with pytest.raises(RuntimeError):
            program.worker.unregister_callable(program.handles[-1])
        stream.wait_stream(torch.npu.current_stream())
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            program.enqueue()
        for offset in (3, 19, -7, 11):
            expected = torch.arange(2048, dtype=torch.float32) + offset
            with torch.npu.stream(stream):
                source.copy_(expected)
                graph.replay()
            stream.synchronize()
            for stage in range(stages):
                expected = torch.roll(expected, -256) + (3 if stage % 2 == 0 else -3)
            assert torch.equal(current.cpu(), expected)
            proof = program.completion()
            assert proof["captures"] == 1 and proof["stages"] == stages
            assert proof["completed"] == [stages] * 8 and proof["errors"] == [0] * 8
    finally:
        if graph is not None:
            graph.reset()
            del graph
            gc.collect()
        stream.synchronize()
        program.close()
        program.close()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
