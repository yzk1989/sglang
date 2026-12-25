"""Bounded opt-in capture of numerical attention fixtures; no prompt text."""

from pathlib import Path
import os
import torch

_CAPTURED = set()


def capture_fixture(
    root, q, k, v, table, req, indices, lengths, scale, output, layer_id
):
    if torch.cuda.is_current_stream_capturing() or layer_id not in (3, 23, 47):
        return
    long_context = bool(lengths.max() >= 32768)
    key = (layer_id, q.device.index, long_context)
    if key in _CAPTURED:
        return
    # Skip graph initialization placeholders and empty/dummy inputs.
    if not bool(q.isfinite().all()) or not bool(q.abs().max() > 0):
        return
    rows = torch.linspace(
        0, q.shape[0] - 1, min(16, q.shape[0]), device=q.device
    ).long()
    ix = indices[rows]
    lens = lengths[rows]
    rr = req[rows]
    valid = (ix >= 0) & (ix < lens[:, None]) & (ix < table.shape[1])
    physical = table[rr[:, None], ix.clamp(0, table.shape[1] - 1).long()].long()
    unique = torch.unique(physical[valid])
    if not unique.numel():
        return
    packed = torch.searchsorted(unique, physical)
    packed = torch.where(valid, packed, -1).int()
    fixture = dict(
        q=q[rows].cpu(),
        k_bytes=k.view(torch.uint8)[unique].cpu(),
        v_bytes=v.view(torch.uint8)[unique].cpu(),
        indices=packed.cpu(),
        output=output[rows].cpu(),
        scale=float(scale),
        layer_id=int(layer_id),
        long_context=long_context,
        original_rows=int(q.shape[0]),
        kv_heads=int(k.shape[1]),
    )
    dest = Path(root)
    dest.mkdir(parents=True, exist_ok=True)
    torch.save(
        fixture, dest / f"layer{layer_id}_long{int(long_context)}_pid{os.getpid()}.pt"
    )
    _CAPTURED.add(key)
