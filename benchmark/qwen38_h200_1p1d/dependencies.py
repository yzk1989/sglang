"""Print runtime requirements with the H200 experiment's package overrides."""

import tomllib
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

project = Path(__file__).resolve().parents[2] / "python/pyproject.toml"
skip = {"sgl-deep-gemm", "sglang-kernel", "flashinfer-python"}
for dep in tomllib.loads(project.read_text())["project"]["dependencies"]:
    if canonicalize_name(Requirement(dep).name) not in skip:
        print(dep)
for dep in (
    "flashinfer-python[cu13]==0.7.4",
    "sglang-kernel==0.4.11",
    "triton==3.8.0",
    "nixl==1.5.0",
    "sglang-router==0.3.2",
):
    print(dep)
