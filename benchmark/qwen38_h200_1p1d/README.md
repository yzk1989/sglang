# Qwen3.8-Flash-Next-FP8 on four H200 GPUs

This branch packages a historical 1P1D experiment for a single Linux host.
Decode uses the Python source in this branch. Prefill uses an isolated tree
prepared from `e4d4a9a7de5454cd8b854b21af723c2155a55a3d`, the files in
`shared_paths.txt` and `prefill.patch`. Its scheduler installs the QSA, GDN
and shared-expert code in `prefill/`. Use a full checkout including history.

## Install

Use Python 3.12, CUDA 13 with nvcc, a C++ toolchain, Rust/Cargo and Git.
Run these commands once from the repository root in a fresh checkout.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip setuptools wheel ninja packaging pybind11
H=benchmark/qwen38_h200_1p1d
python "$H/dependencies.py" > .venv/qwen38-requirements.txt
python -m pip install -r .venv/qwen38-requirements.txt
python -m pip install --no-deps -e ./python
git clone --recursive --branch v0.3.0 https://github.com/sgl-project/DeepGEMM.git ../DeepGEMM-qwen38
python "$H/build_deepgemm.py" ../DeepGEMM-qwen38
python -m pip install --no-deps --force-reinstall "$H"/outputs/deepgemm/*.whl
python "$H/prepare.py"
```

The dependency list overrides the default SGLang package pins for this
experiment. Running a normal editable install again can undo the overrides.
The builder checks the DeepGEMM release and both submodule revisions, then
patches a separate copy. The SM90 changes allow a 640-wide expert without
padding to 768 and retain the even tile count check for paired CTAs.
See [DeepGEMM #212](https://github.com/sgl-project/DeepGEMM/pull/212).
The release patch also exports `SM90_NATIVE_INTERMEDIATE` for the historical
SGLang integration. Do not apply the PR on top of this patch.

## Launch

Use a separate terminal per role. Activate the environment and set `MODEL_PATH`
to a local Qwen/Qwen3.8-Flash-Next-FP8 checkpoint in each worker terminal.
Omit `--run` to preview each command without starting services.

```bash
python benchmark/qwen38_h200_1p1d/run.py prefill --model "$MODEL_PATH" --run
python benchmark/qwen38_h200_1p1d/run.py decode --model "$MODEL_PATH" --run
# Start after both workers are ready.
python benchmark/qwen38_h200_1p1d/run.py router --run
```

Prefill uses GPUs 0–1 with Zigzag CP2. Decode uses GPUs 2–3 with attention
DP2 and NEXTN. Both use MegaMoE and NIXL. See `roles.json` for the loopback
endpoints and role-specific settings. Generated trees, wheels, model weights
and experiment logs are excluded. The packaged launchers have been checked
in preview mode only. Revalidate model outputs and throughput on your host.
