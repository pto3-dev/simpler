"""Build one device root from the current exact-qualified external source set."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from pypto.runtime.kernel_compiler import KernelCompiler
from simpler_setup.a1_device_program_codegen import compose_leaf, compose_root

parser = argparse.ArgumentParser()
parser.add_argument('--catalogue', type=Path, required=True)
parser.add_argument('--output-dir', type=Path, required=True)
args = parser.parse_args()
catalogue_path = args.catalogue.resolve()
catalogue = json.loads(catalogue_path.read_text())
target = args.output_dir.resolve()
target.mkdir(exist_ok=False)
sources = sorted({item["source"] for item in catalogue["sources"].values()})
function_ids = {path: index for index, path in enumerate(sources)}
descriptions = {item["source"]: item for item in catalogue["sources"].values()}
bodies, includes, include_dirs = [], [], set()
for index, path in enumerate(sources):
    item = descriptions[path]
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == item["source_sha256"]
    body, external = compose_leaf(Path(path), item["include_dirs"], index)
    bodies.append(body)
    includes.extend(external)
    include_dirs.update(item["include_dirs"])
source = target / "device_root.cpp"
source.write_text(compose_root(bodies, includes))
(target / "compile").mkdir()
image = KernelCompiler("a1").compile_incore(
    str(source),
    core_type="aic",
    pto_isa_root="/workspace/pto-isa",
    runtime_name="host_build_graph",
    extra_include_dirs=sorted(include_dirs),
    build_dir=str(target / "compile"),
)
torch.save(
    {
        "schema": 1,
        "image": image,
        "function_ids": {
            digest: function_ids[item["source"]]
            for digest, item in catalogue["sources"].items()
        },
        "catalogue_sha256": hashlib.sha256(catalogue_path.read_bytes()).hexdigest(),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "source_hashes": catalogue["source_hashes"],
    },
    target / "root.pt",
)
print(
    "STANDARD_DEVICE_ROOT_COMPILED",
    len(sources),
    len(image),
    str(target / "root.pt"),
    flush=True,
)
