"""Create a separate Prefill tree. The repository Python tree serves Decode."""

import shutil
import subprocess
import tarfile
from pathlib import Path

here = Path(__file__).resolve().parent
repo = here.parents[1]
base = "e4d4a9a7de5454cd8b854b21af723c2155a55a3d"
runtime = here / "build"
runtime.mkdir(exist_ok=False)
with subprocess.Popen(
    ["git", "archive", base, "python/sglang"], cwd=repo, stdout=subprocess.PIPE
) as process:
    with tarfile.open(fileobj=process.stdout, mode="r|") as archive:
        for item in archive:
            if item.isfile():
                archive.extract(item, runtime, filter="data")
    if process.wait():
        raise RuntimeError("Use a full checkout with the base commit available")
(runtime / "rust").symlink_to(repo / "rust", target_is_directory=True)
for rel in (here / "shared_paths.txt").read_text().splitlines():
    if not rel.startswith("python/sglang/") or ".." in Path(rel).parts:
        raise ValueError(rel)
    dst = runtime / rel
    dst.parent.mkdir(exist_ok=True, parents=True)
    shutil.copyfile(repo / rel, dst)
subprocess.run(
    [
        "git",
        "apply",
        "--unidiff-zero",
        "--directory=" + str(runtime.relative_to(repo)),
        str(here / "prefill.patch"),
    ],
    cwd=repo,
    check=True,
)
print("Prepared prefill at", runtime)
