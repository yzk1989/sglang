"""Launch a single H200 role on loopback. Default to a command preview."""

import argparse
import os
import json
from pathlib import Path
import shlex
import subprocess
import sys

here = Path(__file__).resolve().parent
repo = here.parents[1]
roles = json.loads((here / "roles.json").read_text())
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("role", choices=roles)
parser.add_argument("--model", type=Path)
parser.add_argument("--run", action="store_true")
args = parser.parse_args()
if args.run and args.role != "router" and (not args.model or not args.model.is_dir()):
    parser.error("provide the local model directory")
src = (here / "build" if args.role == "prefill" else repo) / "python"
if args.run and not (src / "sglang/launch_server.py").is_file():
    parser.error("run prepare.py before launching")
config = roles[args.role]
replacements = {
    "MODEL": str(args.model.resolve()) if args.model else "MODEL_PATH",
    "WORKER": str(here / "prefill/worker.py"),
}
cmd = [sys.executable, *[replacements.get(x, x) for x in config["args"]]]
env = {**os.environ, **config["env"], "PYTHONPATH": str(src)}
print(shlex.join(cmd), flush=True)
if args.run:
    if args.role != "router":
        subprocess.run(
            [
                sys.executable,
                "-c",
                "import deep_gemm as dg; assert dg.__version__=='0.3.0' and dg.SM90_NATIVE_INTERMEDIATE",
            ],
            cwd=here,
            env=env,
            check=True,
            shell=False,
        )
    os.execve(sys.executable, cmd, env)
