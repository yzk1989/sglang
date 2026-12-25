"""Build the tested v0.3.0 wheel in a new directory; never edit the input tree."""

from pathlib import Path
import shutil, sys, subprocess

here = Path(__file__).resolve().parent
src = Path(sys.argv[1]).resolve()
revision = "9e63a8d8dca9e320836a635119a34c232eec3788"


def check_rev(path, rev):
    if (
        subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
        ).strip()
        != rev
    ):
        raise ValueError(f"Expected {rev} in {path}")


check_rev(src, revision)
d = here / "outputs" / "deepgemm"
d.mkdir(parents=True, exist_ok=False)
t = d / "release"
b = d / "stage"
p = b / "deep_gemm"
p.mkdir(parents=True)
v = src / "third-party"
check_rev(v / "cutlass", "2c85f497547eb441f0fe80bfb0fb2e6f9add1719")
check_rev(v / "deep_jit", "6e4bba88ee9e73a0986714f7f6bb45590ebeb04d")
for name in ["deep_gemm", "csrc", "sgl_deep_gemm"]:
    shutil.copytree(src / name, t / name)
(t / "third-party").symlink_to(v, target_is_directory=True)
subprocess.run(
    [
        "git",
        "apply",
        "--unidiff-zero",
        "--directory=" + str(t.relative_to(here.parents[1])),
        str(here / "native640.patch"),
    ],
    cwd=here.parents[1],
    check=True,
)


def run(args, cwd=d):
    subprocess.run([sys.executable, "-B", *args], cwd=cwd, check=True, shell=False)


run([str(t / "sgl_deep_gemm/build_ext.py"), str(t), str(p / "_C.so")])
for f in ["LICENSE", "README.md", "pyproject.toml"]:
    shutil.copy2(t / "sgl_deep_gemm" / f, b / f)
for f in ["VERSION", "__init__.py", "build_ext.py", "cuda_helpers.py"]:
    shutil.copy2(t / "sgl_deep_gemm" / f, p / f)
for f in ["epilogue.py", "locality_domain.py"]:
    shutil.copy2(t / "deep_gemm" / f, p / f)
for f in ["utils", "testing", "legacy", "mega", "include/deep_gemm"]:
    shutil.copytree(t / "deep_gemm" / f, p / f)
for f in ["cute", "cutlass", "deep_jit"]:
    shutil.copytree(
        v / ("deep_jit" if f == "deep_jit" else "cutlass") / "include" / f,
        p / "include" / f,
    )
run(
    [
        "-m",
        "pip",
        "wheel",
        "--no-index",
        "--no-build-isolation",
        "--no-deps",
        "--wheel-dir",
        str(d),
        ".",
    ],
    b,
)
(wheel,) = d.glob("sgl_deep_gemm-0.3.0-*.whl")
print(
    "Install with:", sys.executable, "-m pip install --no-deps --force-reinstall", wheel
)
