"""Install the H200 prefill paths only inside scheduler processes."""

import runpy
from pathlib import Path
from sglang.srt.entrypoints import http_server


def scheduler(server_args, port_args, gpu_id, *args, **kwargs):
    import torch

    torch.cuda.set_device(gpu_id)
    import deep_gemm
    import sglang

    if not getattr(deep_gemm, "SM90_NATIVE_INTERMEDIATE", False):
        raise RuntimeError("Install the native640 build of DeepGEMM first")
    if (
        not Path(sglang.__file__)
        .resolve()
        .is_relative_to(Path(__file__).resolve().parents[1] / "build" / "python")
    ):
        raise RuntimeError("Wrong prefill source. Use run.py.")
    import attention
    import cp_transport
    import gdn_projection
    import output_reduction
    import scale
    import shared
    from sglang.srt.layers.attention.qsa import mqa
    from sglang.srt.managers.scheduler import run_scheduler_process

    output_reduction.install()
    attention.install_controls()
    gdn_projection.install()
    cp_transport.install()
    shared.install()
    mqa.tilelang_qsa_mqa_prefill = scale.tilelang_qsa_mqa_prefill
    mqa.tilelang_qsa_mqa_prefill_relative = scale.tilelang_qsa_mqa_prefill_relative
    return run_scheduler_process(server_args, port_args, gpu_id, *args, **kwargs)


if __name__ == "__main__":
    original = http_server.launch_server

    def launch(server_args, **kwargs):
        kwargs["run_scheduler_process_func"] = scheduler
        return original(server_args, **kwargs)

    http_server.launch_server = launch
    runpy.run_module("sglang.launch_server", run_name="__main__")
