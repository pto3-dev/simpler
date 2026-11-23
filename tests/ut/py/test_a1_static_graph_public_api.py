# Copyright (c) PyPTO Contributors.
# SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
"""CPU admission regressions for the A1 static-root public interface."""

import json
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from simpler import task_interface as api
from simpler_setup.a1_static_graph import _source_identity, get_static_graph_binaries


@pytest.mark.parametrize('generation', [None, 37])
def test_optional_platform_binaries_and_borrowed_generation(monkeypatch, generation):
    calls = []
    monkeypatch.setattr(api, '_initialize_host_log', lambda value: None)
    native = SimpleNamespace(init=lambda *args, **kwargs: calls.append((args, kwargs)))
    binaries = SimpleNamespace(host_path=Path('host.so'), aicpu_path=None, aicore_path=None)
    api._initialize_chip_runtime(native, 0, binaries, borrowed_context_generation=generation)
    args, kwargs = calls[0]
    assert args[:5] == ('host.so', '', '', '', 0)
    assert kwargs == ({} if generation is None else {'borrowed_context_generation': generation})


def test_refused_unregistration_preserves_the_public_handle():
    class Backend:
        initialized = True
        refuse = True

        def _validate_execution_context(self):
            pass

        def unregister_callable(self, slot):
            assert slot == 3
            if self.refuse:
                raise RuntimeError('graph still retains this callable')

    backend = Backend()
    worker = object.__new__(api.ChipWorker)
    worker._impl = backend
    worker._registry_lock = threading.Lock()
    state = SimpleNamespace(slot_id=3, ref_count=1, digest=b'identity')
    handle = SimpleNamespace(_handle_id=7)
    worker._resolve_handle_locked = lambda actual: state
    worker._live_handles = {7: b'identity'}
    worker._callable_registry = {3: object()}
    worker._identity_registry = {b'identity': state}
    with pytest.raises(RuntimeError, match='graph still retains'):
        worker.unregister_callable(handle)
    assert state.ref_count == 1 and worker._live_handles == {7: b'identity'}
    assert 3 in worker._callable_registry and worker._identity_registry == {b'identity': state}
    backend.refuse = False
    worker.unregister_callable(handle)
    assert state.ref_count == 0
    assert not worker._live_handles and not worker._callable_registry and not worker._identity_registry


def test_source_identity_rejects_stale_a1_host_binary(tmp_path, monkeypatch):
    root, sdk = tmp_path / 'runtime', tmp_path / 'sdk'
    (sdk / 'include/acl').mkdir(parents=True)
    (sdk / 'include/acl/acl.h').write_text('')
    for name in ('src', 'cmake', 'simpler_setup'):
        (root / name).mkdir(parents=True, exist_ok=True)
    source = root / 'src/runtime.cpp'
    source.write_text('before')
    output = root / 'build/lib/a1/onboard/static_graph'
    output.mkdir(parents=True)
    (output / 'libhost_runtime.so').write_bytes(b'fixture-never-loaded')
    (output / 'a1-source-identity.json').write_text(json.dumps(_source_identity(root, sdk)))
    monkeypatch.setenv('ASCEND_HOME_PATH', str(sdk))
    binaries = get_static_graph_binaries(root, output, build=False)
    assert binaries.aicpu_path is None and binaries.aicore_path is None
    source.write_text('after')
    with pytest.raises(RuntimeError, match='sources changed'):
        get_static_graph_binaries(root, output, build=False)


def test_dependency_root_preserves_manifest_function_ids(tmp_path, monkeypatch):
    from pypto.runtime import a1_runner, kernel_compiler
    from simpler_setup.a1_dependency_graph import build_dependency_root

    artifact = tmp_path / 'artifact'
    artifact.mkdir()
    (artifact / 'compiled_meta.json').write_text(json.dumps({'platform': 'a1', 'backend_type': 'Ascend310P'}))
    (artifact / 'z.cpp').write_text('#include "entry.h"\n')
    (artifact / 'entry.h').write_text(
        'extern "C" __global__ AICORE void Entry(__gm__ int64_t *args) {}'
    )
    (artifact / 'a.cpp').write_text(
        'extern "C" __aicore__ void kernel_entry(__gm__ int64_t *args) {}'
    )
    (artifact / 'kernel_config.py').write_text(
        'from pathlib import Path\n'
        'root = Path(__file__).parent\n'
        'RUNTIME_CONFIG = {"runtime": "host_build_graph"}\n'
        'KERNELS = [{"func_id": 19, "source": str(root / "z.cpp")}, '
        '{"func_id": 3, "source": str(root / "a.cpp")}]\n'
    )
    captured = {}

    class Compiler:
        def __init__(self, platform):
            assert platform == 'a1'

        def compile_incore(self, source, **kwargs):
            captured['source'] = Path(source).read_text()
            return b'compiled-root'

    monkeypatch.setattr(kernel_compiler, 'KernelCompiler', Compiler)
    monkeypatch.setattr(a1_runner, '_resolve_isa_source', lambda root: str(root))
    image, functions = build_dependency_root(artifact, tmp_path, tmp_path / 'root')
    assert image == b'compiled-root' and functions == [19, 3]
    assert 'case 0: leaf_0::device_entry(child_args)' in captured['source']
    assert 'case 1: leaf_1::device_entry(child_args)' in captured['source']
    config = artifact / 'kernel_config.py'
    config.write_text(config.read_text().replace('"func_id": 3', '"func_id": 19'))
    with pytest.raises(ValueError, match='multiple lanes'):
        build_dependency_root(artifact, tmp_path, tmp_path / 'rejected')
    assert not (tmp_path / 'rejected').exists()


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
