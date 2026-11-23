# Copyright (c) PyPTO Contributors.
# SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
"""Build and package first-class A1 static device roots for Simpler ChipWorker.

This backend executes a compiled device program. It does not reinterpret an
AICPU orchestration shared object or claim dynamic DAG scheduling on A1.
"""

import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from simpler.task_interface import ArgDirection, ChipCallable

    from .runtime_builder import RuntimeBinaries


STATIC_ROOT_ABI = 'a1.static_graph.v1'


def build_static_chip_callable(signature: list["ArgDirection"], func_name: str, source_path: Path,
                               pto_isa_root: Path, *, build_dir: Path | None = None,
                               extra_include_dirs: list[str] | None = None) -> "ChipCallable":
    """Compile one device root and return the canonical native ChipCallable."""
    from simpler.task_interface import ChipCallable

    from .kernel_compiler import KernelCompiler

    binary = KernelCompiler('a1').compile_single_launch(
        str(source_path), str(pto_isa_root), extra_include_dirs=extra_include_dirs,
        build_dir=None if build_dir is None else str(build_dir))
    return ChipCallable.build(signature, func_name, binary, [], STATIC_ROOT_ABI)


def _source_identity(root: Path, sdk: Path) -> dict[str, Any]:
    sources = {}
    for directory in (root / 'src', root / 'cmake', root / 'simpler_setup', root / 'python/bindings', root / 'python/simpler'):
        for path in sorted(directory.rglob('*')):
            if path.is_file() and path.suffix in {'.cpp', '.h', '.hpp', '.cmake', '.txt', '.py', '.in'}:
                sources[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return {'source_sha256': sources, 'cann_root': str(sdk.resolve()), 'backend': STATIC_ROOT_ABI}


def get_static_graph_binaries(root: Path, output_dir: Path, *, build: bool,
                             profiling_config: dict[str, str] | None = None) -> "RuntimeBinaries":
    """Build or validate the host backend in the current source checkout.

    A1 static roots carry their own linked device ELF. No AICPU binary,
    persistent AICore dispatcher, or AICPU loader is fabricated.
    """
    from .runtime_builder import RuntimeBinaries

    sdk_value = os.environ.get('ASCEND_HOME_PATH')
    if not sdk_value:
        raise RuntimeError('ASCEND_HOME_PATH must name the CANN toolkit for A1 static_graph')
    sdk = Path(sdk_value)
    if not (sdk / 'include/acl/acl.h').is_file():
        raise FileNotFoundError(f'CANN ACL headers not found under {sdk}')
    for name, value in (profiling_config or {}).items():
        expected = '1' if name == 'SIMPLER_DFX' else '0'
        if str(value) != expected:
            raise ValueError(f'A1 static_graph does not implement profiling option {name}={value}')
    library = output_dir / 'libhost_runtime.so'
    stamp = output_dir / 'a1-source-identity.json'
    identity = _source_identity(root, sdk)
    if build:
        value = os.environ.get('PYPTO_BUILD_JOBS', '2')
        if not value.isdecimal() or int(value) < 1:
            raise ValueError(f'PYPTO_BUILD_JOBS must be a positive integer, got {value!r}')
        output_dir.mkdir(parents=True, exist_ok=True)
        directory = root / 'build/cache/a1/onboard/static_graph/host'
        subprocess.run(['cmake', '-S', str(root / 'src/a1/runtime/static_graph/host'), '-B', str(directory),
                        '-DCMAKE_BUILD_TYPE=RelWithDebInfo', f'-DASCEND_HOME_PATH={sdk}',
                        f'-DCMAKE_LIBRARY_OUTPUT_DIRECTORY={output_dir.resolve()}'], check=True)
        subprocess.run(['cmake', '--build', str(directory), '--parallel', value], check=True)
        stamp.write_text(json.dumps(identity, indent=2), encoding='utf-8')
    if not library.is_file() or not stamp.is_file():
        raise FileNotFoundError('A1 static_graph is not built; call '
                                "RuntimeBuilder('a1').get_binaries('static_graph', build=True)")
    if json.loads(stamp.read_text(encoding='utf-8')) != identity:
        raise RuntimeError('A1 static_graph sources changed; rebuild from this checkout before loading')
    return RuntimeBinaries(host_path=library, aicpu_path=None, aicore_path=None)
