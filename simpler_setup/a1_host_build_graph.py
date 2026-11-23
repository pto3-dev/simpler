# Copyright (c) PyPTO Contributors.
# SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
"""Build the A1 standard host orchestration and native child-launch backend.

The parent is a host orchestration shared object using the common OrchOps API.
Preparation records coupled CANN child launches; the caller captures their
prepared list in its ACL graph. Optional device dependency dispatch uses separately compiled AICPU images.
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


ARTIFACT_ABI = 'a1.host_build_graph.v1'


def _source_identity(root: Path, sdk: Path) -> dict[str, Any]:
    sources = {}
    for directory in (root / 'src', root / 'cmake', root / 'simpler_setup', root / 'python/bindings', root / 'python/simpler'):
        for path in sorted(directory.rglob('*')):
            if path.is_file() and path.suffix in {'.cpp', '.h', '.hpp', '.cmake', '.txt', '.py', '.in'}:
                sources[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return {'source_sha256': sources, 'cann_root': str(sdk.resolve()), 'backend': ARTIFACT_ABI}


def get_host_build_graph_binaries(root: Path, output_dir: Path, *, build: bool,
                             profiling_config: dict[str, str] | None = None) -> "RuntimeBinaries":
    """Build or validate the host backend in the current source checkout.

    Parents carry host orchestration and children carry native device ELF.
    No AICPU binary, persistent dispatcher, or AICPU loader is fabricated.
    """
    from .runtime_builder import RuntimeBinaries

    sdk_value = os.environ.get('ASCEND_HOME_PATH')
    if not sdk_value:
        raise RuntimeError('ASCEND_HOME_PATH must name the CANN toolkit for A1 host_build_graph')
    sdk = Path(sdk_value)
    if not (sdk / 'include/acl/acl.h').is_file():
        raise FileNotFoundError(f'CANN ACL headers not found under {sdk}')
    for name, value in (profiling_config or {}).items():
        expected = '1' if name == 'SIMPLER_DFX' else '0'
        if str(value) != expected:
            raise ValueError(f'A1 host_build_graph does not implement profiling option {name}={value}')
    library = output_dir / 'libhost_runtime.so'
    stamp = output_dir / 'a1-source-identity.json'
    identity = _source_identity(root, sdk)
    if build:
        value = os.environ.get('PYPTO_BUILD_JOBS', '2')
        if not value.isdecimal() or int(value) < 1:
            raise ValueError(f'PYPTO_BUILD_JOBS must be a positive integer, got {value!r}')
        output_dir.mkdir(parents=True, exist_ok=True)
        directory = root / 'build/cache/a1/onboard/host_build_graph/host'
        subprocess.run(['cmake', '-S', str(root / 'src/a1/runtime/host_build_graph/host'), '-B', str(directory),
                        '-DCMAKE_BUILD_TYPE=RelWithDebInfo', f'-DASCEND_HOME_PATH={sdk}',
                        f'-DCMAKE_LIBRARY_OUTPUT_DIRECTORY={output_dir.resolve()}'], check=True)
        subprocess.run(['cmake', '--build', str(directory), '--parallel', value], check=True)
        stamp.write_text(json.dumps(identity, indent=2), encoding='utf-8')
    if not library.is_file() or not stamp.is_file():
        raise FileNotFoundError('A1 host_build_graph is not built; call '
                                "RuntimeBuilder('a1').get_binaries('host_build_graph', build=True)")
    if json.loads(stamp.read_text(encoding='utf-8')) != identity:
        raise RuntimeError('A1 host_build_graph sources changed; rebuild from this checkout before loading')
    return RuntimeBinaries(host_path=library, aicpu_path=None, aicore_path=None)


def dependency_dispatcher_images(binaries: "RuntimeBinaries") -> tuple[bytes, bytes]:
    """Read the bootstrap and AICPU images built alongside the A1 host runtime.

    Resolve/validate binaries with RuntimeBuilder in this checkout first. Reading
    these images does not load an AICPU operator or change the selected scheduler.
    """
    directory = Path(binaries.host_path).parent
    paths = [directory / 'liba1_dependency_dispatcher.so', directory / 'liba1_dependency_aicpu.so']
    if not all(path.is_file() for path in paths):
        raise FileNotFoundError('A1 dependency dispatcher is not built; rebuild host_build_graph in this checkout')
    return tuple(path.read_bytes() for path in paths)


def per_core_dispatcher_images(binaries: "RuntimeBinaries") -> tuple[bytes, bytes]:
    """Read the native per-core AICPU companion built in this checkout."""
    directory = Path(binaries.host_path).parent
    paths = [directory / "liba1_dependency_dispatcher.so", directory / "liba1_per_core_aicpu.so"]
    if not all(path.is_file() for path in paths):
        raise FileNotFoundError("A1 per-core dispatcher is not built; rebuild the runtime in this checkout")
    return tuple(path.read_bytes() for path in paths)
