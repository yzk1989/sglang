"""Score groups of four or eight verify queries while reusing matching compressed-key pages.

Every query retains its own page table, context length, and score vector.
Tiles whose page mappings differ use independent loads and GEMMs.
"""
import math

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _verify_shared_keys(
    Q, K, TABLE, LENGTHS, OUT,
    H: tl.constexpr, D: tl.constexpr, PAGE: tl.constexpr, GROUP: tl.constexpr,
    TABLE_STRIDE: tl.constexpr, WIDTH: tl.constexpr,
    SCALE: tl.constexpr, MIN_LEN: tl.constexpr,
    CTAS: tl.constexpr, BN: tl.constexpr, BD: tl.constexpr,
):
    group = tl.program_id(0)
    cta = tl.program_id(1)
    rows = group * GROUP + tl.arange(0, GROUP)
    lengths = tl.load(LENGTHS + rows)
    max_len = tl.max(lengths, 0)
    flat_head = tl.arange(0, GROUP * H)
    ds = tl.arange(0, BD)
    cols = tl.arange(0, BN)
    q = tl.load(Q + (group * GROUP * H + flat_head[:, None]) * D + ds[None, :],
                mask=ds[None, :] < D, other=0.)
    for tile in range(cta, tl.cdiv(max_len, BN), CTAS):
        pos = tile * BN + cols
        valid = (pos[None, :] < lengths[:, None]) & (lengths[:, None] > MIN_LEN)
        pages = tl.load(TABLE + rows[:, None] * TABLE_STRIDE + pos[None, :] // PAGE,
                        mask=valid, other=0)
        base_pages = tl.sum(tl.where(tl.arange(0, GROUP)[:, None] == 0, pages, 0), 0)
        shared = tl.sum(tl.sum((valid & (pages != base_pages[None, :])).to(tl.int32), 1), 0) == 0
        if shared:
            any_valid = tl.sum(valid.to(tl.int32), 0) > 0
            slots = base_pages.to(tl.int64) * PAGE + pos % PAGE
            keys = tl.load(K + slots[None, :] * D + ds[:, None],
                           mask=any_valid[None, :] & (ds[:, None] < D), other=0.)
            scores = tl.dot(q, keys, max_num_imprecise_acc=0)
            scores = tl.maximum(scores, 0.).reshape(GROUP, H, BN)
            logits = tl.sum(scores, 1) / SCALE
            tl.store(OUT + rows[:, None] * WIDTH + pos[None, :], logits, mask=valid)
        else:
            for query in tl.static_range(GROUP):
                row = group * GROUP + query
                length = tl.load(LENGTHS + row)
                if length > MIN_LEN:
                    hs = tl.arange(0, max(16, H))
                    qi = tl.load(Q + (row * H + hs[:, None]) * D + ds[None, :],
                                 mask=(hs[:, None] < H) & (ds[None, :] < D), other=0.)
                    pg = tl.load(TABLE + row * TABLE_STRIDE + pos // PAGE,
                                 mask=pos < length, other=0)
                    slots = pg.to(tl.int64) * PAGE + pos % PAGE
                    keys = tl.load(K + slots[None, :] * D + ds[:, None],
                                   mask=(pos[None, :] < length) & (ds[:, None] < D), other=0.)
                    scores = tl.maximum(tl.dot(qi, keys, max_num_imprecise_acc=0), 0.)
                    logits = tl.sum(scores, 0) / SCALE
                    tl.store(OUT + row * WIDTH + pos, logits, mask=pos < length)


def qsa_verify_shared_keys(q, k_cache, page_table, context_lens, max_model_len,
                           score_scale=None, *, min_scored_len=0, ctas=4, query_group_size=4):
    rows, heads, dim = q.shape
    assert query_group_size in (4, 8)
    assert rows % query_group_size == 0 and rows > 0
    padded_heads = max(8, triton.next_power_of_2(heads))
    assert padded_heads <= 32 and dim in (64, 128, 256)
    assert q.dtype == k_cache.dtype == torch.float8_e4m3fn
    assert k_cache.is_contiguous() and k_cache.shape[2] == 1
    q = F.pad(q, (0, 0, 0, padded_heads - heads)).contiguous() if heads != padded_heads else q.contiguous()
    logits = torch.empty((rows, max_model_len), dtype=torch.float32, device=q.device)
    if min_scored_len == 0:
        logits.fill_(-float('inf'))
    _verify_shared_keys[(rows // query_group_size, ctas)](
        q, k_cache, page_table, context_lens, logits,
        padded_heads, dim, k_cache.shape[1], query_group_size, page_table.stride(0), max_model_len,
        float(score_scale or math.sqrt(dim)), min_scored_len, ctas, 64,
        triton.next_power_of_2(dim), num_warps=4, num_stages=2,
    )
    return logits
