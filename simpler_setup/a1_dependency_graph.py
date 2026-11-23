# Copyright (c) PyPTO Contributors.
# SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
"""Compose A1 dependency roots from standard compiler artifact manifests."""

import hashlib
import importlib
import json
import re
import runpy
from pathlib import Path
from typing import Any

from .a1_device_program_codegen import _VerifiedLeafCompletion, compose_dependency_root, compose_leaf


def _digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _completion_source_key(source: str | Path, includes: list[str]) -> tuple[str, tuple[str, ...]]:
    source = Path(source).resolve()
    return str(source), tuple(
        dict.fromkeys([str(source.parent), *(str(Path(p).resolve()) for p in includes)])
    )


def _completion_headers(compiler: Any, isa: Path, source_dir: Path, extra: list[str]) -> tuple:
    defaults = [
        isa / "include",
        *(Path(p) for p in compiler.get_incore_include_dirs()),
        compiler.platform_dir / "include",
        compiler.project_root / "src/common",
        compiler.project_root / "src/common/task_interface",
    ]
    result = []
    for name in ("tensor.h", "pto/pto-inst.hpp"):
        search = ([source_dir] if name == "tensor.h" else []) + defaults + [Path(p) for p in extra]
        owner = next(path / name for path in search if (path / name).is_file())
        result.append((name, _digest(owner.read_bytes())))
    return tuple(result)


def _completion_extra_headers(extra: list[str], pins: tuple) -> tuple | None:
    """Accept only known tensor headers in shared external include roots.

    Unrelated model headers/macros require a broader import proof and therefore
    retain full completion. Scan each unique root once, independently of cases.
    """
    expected = dict(pins)["tensor.h"]
    roots = dict.fromkeys(Path(path).resolve() for path in extra)
    witness = []
    for root in roots:
        for path in sorted(root.rglob("*")):
            if path.is_file() and path.suffix in {".h", ".hpp", ".inc"}:
                if path.relative_to(root).as_posix() != "tensor.h" or _digest(path.read_bytes()) != expected:
                    return None
                witness.append((str(path), expected))
    return tuple(witness)


class _CompletionImports:
    """Per-build, fail-closed imports; no PyPTO dependency without a binding ref.

    The first profile imports only the exact bound CANN TU beside its generated
    canonical wrapper. Shared unknown/native/external sources retain full DCCI.
    Header scans are bounded by unique subjects, not the number of model calls.
    """

    def __init__(self, isa: Path, sources: dict | None):
        self.isa = Path(isa).resolve()
        self.sources = sources or {}
        self.cache: dict[tuple[str, tuple[str, ...]], str | None] = {}
        self.tools: tuple[Any, Any, Any] | None = None
        self.header_pins: dict[str, tuple] = {}

    def _load(self, key: tuple[str, tuple[str, ...]]) -> str | None:
        subject = self.sources.get(key)
        if not isinstance(subject, dict):
            return None
        reference = subject.get("reference")
        if not isinstance(reference, dict) or set(reference) != {"path", "sha256"}:
            return None
        if not isinstance(reference["path"], str) or not isinstance(reference["sha256"], str):
            return None
        if re.fullmatch(r"[0-9a-f]{64}", reference["sha256"]) is None:
            return None
        selected = subject.get("image")
        if not isinstance(selected, bytes):
            return None
        try:
            return self._verify(key, reference, selected)
        except (
            ImportError,
            OSError,
            ValueError,
            KeyError,
            TypeError,
            AttributeError,
            RuntimeError,
            StopIteration,
        ):
            return None

    def _verify(self, key: tuple[str, tuple[str, ...]], reference: dict, selected: bytes) -> str | None:
        source, paths = Path(key[0]), list(key[1])
        binding_path = Path(reference["path"])
        suffix = ".completion-binding.json"
        if binding_path.is_symlink() or not binding_path.name.endswith(suffix):
            return None
        raw_binding = binding_path.read_bytes()
        if _digest(raw_binding) != reference["sha256"]:
            return None
        record = json.loads(raw_binding)
        if not isinstance(record, dict):
            return None
        kernel = binding_path.with_name(binding_path.name[: -len(suffix)] + ".cpp")
        if (
            source.is_symlink()
            or kernel.is_symlink()
            or source.resolve() == kernel.resolve()
            or source.parent.resolve() != kernel.parent.resolve()
            or kernel.parent.parent.name != "kernels"
        ):
            return None
        work = kernel.parent.parent.parent
        tu = source.read_text()
        if source.read_bytes() != tu.encode() or kernel.read_bytes() != kernel.read_text().encode():
            return None
        if set(re.findall(r'^\s*#include\s*[<"]([^>"]+)[>"]', tu, re.M)) != {
            "cstdint",
            "pto/pto-inst.hpp",
            "tensor.h",
        }:
            return None
        if (
            type(record.get("schema")) is not int
            or record["schema"] != 1
            or record.get("stage") != "object-bound"
            or record.get("target") != "a1"
            or record.get("entry") != "kernel_entry"
            or record.get("cann_entry") != "PyptoA1TensorEntry"
            or record.get("root_elision_authorized") is not False
            or record.get("actual_tu_sha256") != _digest(tu.encode())
        ):
            return None
        if self.tools is None:
            issuer = importlib.import_module("pypto.backend._a1_completion")
            compiler = importlib.import_module("pypto.runtime.kernel_compiler").KernelCompiler("a1")
            parser = importlib.import_module("simpler_setup.elf_parser")
            self.tools = issuer, compiler.sdk, parser
        issuer, compiler, parser = self.tools
        if (
            record.get("contract") != "a1.full-cache-return.v1"
            or issuer.CONTRACT != "a1.full-cache-return.v1"
            or issuer.PRODUCER != "ptoas.a1-return-by-construction.v1"
        ):
            return None
        adapter_raw = issuer.metadata_path(kernel).read_bytes()
        adapter = json.loads(adapter_raw)
        inner = adapter.get("inner_entry")
        if not isinstance(inner, str) or inner != kernel.stem:
            return None
        issuer_dir = Path(issuer.__file__).parent
        # Regenerate the adapter from the original native producer output. No
        # incoming attribute, source comment or model boolean establishes proof.
        regenerated = json.loads(
            issuer.adapter_metadata(
                (work / "ptoas" / f"{inner}.cpp").read_text(),
                kernel.read_text(),
                inner,
                work / "ptoas" / f"{inner}.completion.json",
                supported_adapter=True,
                preprocessor=issuer_dir / "_ptoas_preprocess.py",
                backend=issuer_dir / "pto_backend.py",
            )
        )
        if (
            regenerated != adapter
            or adapter != record.get("adapter")
            or adapter.get("adapter_policy") != "a1-direct-void-tail.v1"
        ):
            return None
        prepared = issuer.prepare_binding(work, kernel, self.isa, compiler, tu, paths)
        if prepared is None or any(record.get(name) != value for name, value in prepared.items()):
            return None
        obj = record["object"]
        if obj["file"] != kernel.with_suffix(".completion.o").name:
            return None
        object_path = kernel.with_suffix(".completion.o")
        if object_path.is_symlink():
            return None
        image = object_path.read_bytes()
        sections = parser.allocated_section_fingerprints(image)
        if (
            _digest(image) != obj["sha256"]
            or not sections
            or sections != obj["allocated_sections"]
            or sections != parser.allocated_section_fingerprints(selected)
        ):
            return None
        headers = _completion_headers(compiler, self.isa, source.parent, paths)
        identity = {
            "binding": reference["sha256"],
            "tu": _digest(tu.encode()),
            "selected_image": _digest(selected),
            "prepared": prepared,
            "effective_direct_headers": headers,
            "graph_policy": _digest(Path(__file__).read_bytes()),
            "composition_policy": _digest(
                Path(__file__).with_name("a1_device_program_codegen.py").read_bytes()
            ),
        }
        proof = _digest(json.dumps(identity, sort_keys=True).encode())
        self.header_pins[proof] = headers
        return proof

    def verify(self, source: Path, paths: list[str]) -> str | None:
        key = _completion_source_key(source, paths)
        if key not in self.cache:
            self.cache[key] = self._load(key)
        return self.cache[key]

    def recheck(self) -> None:
        for key, identity in self.cache.items():
            if identity is not None and self._load(key) != identity:
                raise ValueError("A1 completion source/object/context changed during root composition")

    def certificate(self, proof: str | None, body: str) -> _VerifiedLeafCompletion | None:
        if proof is None:
            return None
        return _VerifiedLeafCompletion(proof, _digest(body.encode()), self.header_pins[proof])


def _case_identity(
    normalized: str, external: list[str], paths: list[str], kernel: dict, completion_identity: str | None
) -> tuple:
    # Only the verified full-cache importer supplies a completion identity here.
    # Hash syntax is a sanity check, not independent certificate authority.
    ignored = {"func_id"}
    if isinstance(completion_identity, str) and re.fullmatch(r"[0-9a-f]{64}", completion_identity):
        ignored.add("name")  # Artifact-local Kx alias; never part of device execution.
    descriptor = {name: value for name, value in kernel.items() if name not in ignored}
    return (
        normalized,
        tuple(external),
        tuple(paths),
        json.dumps(descriptor, sort_keys=True, default=_descriptor_enum),
        completion_identity,
    )


def _descriptor_enum(value):
    """Keep native ABI enums distinct by type, name and numeric value."""
    name, number = getattr(value, "name", None), getattr(value, "value", None)
    if isinstance(name, str) and isinstance(number, int):
        kind = type(value)
        return {"enum_type": kind.__module__ + "." + kind.__qualname__, "name": name, "value": number}
    raise TypeError(f"Unsupported artifact descriptor type: {type(value).__qualname__}")


def _artifact_kernels(artifact: Path) -> list[dict]:
    artifact = Path(artifact).resolve()
    metadata = json.loads((artifact / "compiled_meta.json").read_text())
    if metadata.get("platform") != "a1" or metadata.get("backend_type") != "Ascend310P":
        raise ValueError("dependency roots require a standard Ascend310P artifact")
    config = runpy.run_path(str(artifact / "kernel_config.py"))
    if config["RUNTIME_CONFIG"]["runtime"] != "host_build_graph":
        raise ValueError("dependency roots require host_build_graph orchestration")
    kernels = config["KERNELS"]
    functions = [kernel["func_id"] for kernel in kernels]
    if not kernels or any(not isinstance(value, int) or value < 0 for value in functions):
        raise ValueError("dependency root requires nonnegative artifact function IDs")
    if len(set(functions)) != len(functions):
        raise ValueError("dependency root does not support multiple lanes for one function ID")
    return kernels


def _compile_root(
    bodies: list[str],
    includes: list[str],
    extra: list[str],
    isa_source_root: Path,
    directory: Path,
    *,
    _completion_certificates: list[_VerifiedLeafCompletion | None] | None = None,
) -> bytes:
    from pypto.runtime.a1_runner import _resolve_isa_source
    from pypto.runtime.kernel_compiler import KernelCompiler

    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    external_extra = list(dict.fromkeys(extra))
    runtime_root = Path(__file__).resolve().parents[1]
    extra = [
        *extra,
        str(runtime_root / "src/a1/platform/include"),
        str(runtime_root / "src/a1/runtime/host_build_graph/runtime"),
    ]
    compiler = KernelCompiler("a1")
    certificates = _completion_certificates
    header_witness = None
    if certificates:
        # Root-wide hoisted includes must not introduce an unverified macro/header
        # environment. Unknown external includes disable elision, not execution.
        allowed = {"#include <cstdint>", "#include <pto/pto-inst.hpp>", '#include "tensor.h"'}
        try:
            pins = _completion_headers(compiler.sdk, Path(isa_source_root), directory, extra)
            certificates = [
                item if item is not None and item.headers == pins else None for item in certificates
            ]
            header_witness = _completion_extra_headers(external_extra, pins)
            if not set(includes) <= allowed or header_witness is None:
                certificates = None
        except (OSError, StopIteration):
            certificates = None
    source = directory / "dependency_root.cpp"
    source.write_text(compose_dependency_root(bodies, includes, _completion_certificates=certificates))
    image = compiler.compile_incore(
        str(source),
        core_type="aic",
        runtime_name="host_build_graph",
        pto_isa_root=_resolve_isa_source(isa_source_root),
        extra_include_dirs=list(dict.fromkeys(extra)),
        build_dir=str(directory),
    )
    if certificates and any(certificates):
        if (
            _completion_headers(compiler.sdk, Path(isa_source_root), directory, extra) != pins
            or _completion_extra_headers(external_extra, pins) != header_witness
        ):
            raise ValueError("A1 completion include context changed during root compilation")
    return image


def build_dependency_root(
    artifact: Path,
    isa_source_root: Path,
    directory: Path,
    *,
    _completion_sources: dict | None = None,
) -> tuple[bytes, list[int]]:
    """Compile one artifact, mapping root cases to manifest function IDs."""
    kernels = _artifact_kernels(artifact)
    bodies, includes, extra, certificates = [], [], [], []
    imports = _CompletionImports(isa_source_root, _completion_sources)
    for index, kernel in enumerate(kernels):
        source = Path(kernel["source"])
        paths = [str(source.parent), *(kernel.get("extra_include_dirs") or [])]
        proof = imports.verify(source, paths)
        body, external = compose_leaf(source, paths, index, tensor_entry=True)
        certificates.append(imports.certificate(proof, body))
        bodies.append(body)
        includes.extend(external)
        extra.extend(paths)
    imports.recheck()
    options = {"_completion_certificates": certificates} if any(certificates) else {}
    image = _compile_root(bodies, includes, extra, isa_source_root, directory, **options)
    imports.recheck()
    return image, [kernel["func_id"] for kernel in kernels]


def build_dependency_root_group(
    artifacts: list[Path],
    isa_source_root: Path,
    directory: Path,
    *,
    _completion_sources: dict | None = None,
) -> tuple[bytes, list[dict[int, int]]]:
    """Link prepared artifacts without combining their entry-tensor signatures.

    Each returned mapping translates one artifact's function IDs to root cases.
    Argument slots, task dependencies and child-run ownership remain runtime
    responsibilities. Verified full-cache imports may ignore artifact-local
    names; include paths, proof identity and all other non-ID fields must match.
    Unknown imports retain the original descriptor identity including names.
    """
    if not artifacts:
        raise ValueError("dependency root group requires at least one artifact")
    kernels_by_artifact = [_artifact_kernels(artifact) for artifact in artifacts]
    bodies, includes, extra, mappings, certificates = [], [], [], [], []
    imports = _CompletionImports(isa_source_root, _completion_sources)
    identities = {}
    for kernels in kernels_by_artifact:
        mapping = {}
        for kernel in kernels:
            source = Path(kernel["source"])
            paths = [str(source.parent), *(kernel.get("extra_include_dirs") or [])]
            proof = imports.verify(source, paths)
            normalized, external = compose_leaf(source, paths, 0, tensor_entry=True, inline_entry=True)
            identity = _case_identity(normalized, external, paths, kernel, proof)
            case = identities.get(identity)
            if case is None:
                case = len(bodies)
                body, linked_external = compose_leaf(
                    source, paths, case, tensor_entry=True, inline_entry=True
                )
                identities[identity] = case
                bodies.append(body)
                certificates.append(imports.certificate(proof, body))
                includes.extend(linked_external)
                extra.extend(paths)
            mapping[kernel["func_id"]] = case
        mappings.append(mapping)
    imports.recheck()
    options = {"_completion_certificates": certificates} if any(certificates) else {}
    image = _compile_root(bodies, includes, extra, isa_source_root, directory, **options)
    imports.recheck()
    return image, mappings
