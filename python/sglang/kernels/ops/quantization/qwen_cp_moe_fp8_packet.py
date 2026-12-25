"""Fused, bit-preserving CP packet conversion for Qwen's gated shared MoE.

Wire rows: FP8 activations, FP32 group scales, FP32 TopK weights, global
int32 expert IDs, and an FP32 shared gate; the row is padded to 16 bytes.
The shared gate is evaluated from original BF16 input inside the pack kernel.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _pack(Q, S, W, I, X, GW, A, P, H: tl.constexpr, K: tl.constexpr,
          SI: tl.constexpr, SS0, SS1, WIDTH: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, B)
    q = tl.load(Q + row * H + col, col < H, 0).to(tl.uint32)
    sg = (col - H) // 4
    s = tl.load(S + row * SS0 + sg * SS1,
                (col >= H) & (col < H + H // 128 * 4), 0).to(tl.uint32, bitcast=True)
    wp = col - H - H // 128 * 4
    w = tl.load(W + row * K + wp // 4, (wp >= 0) & (wp < K * 4), 0).to(tl.uint32, bitcast=True)
    ip = wp - K * 4
    ids = tl.load(I + row * K + ip // 4, (ip >= 0) & (ip < K * 4), 0).to(tl.uint32)
    # Same FP32 reduction/sigmoid as fused_gate_sigmoid_mul_add, with no
    # intermediate BF16 rounding and no routing on dequantized activations.
    h = tl.load(X + row * H + col, col < H, 0).to(tl.float32)
    gw = tl.load(GW + col, col < H, 0).to(tl.float32)
    gate = tl.sigmoid(tl.sum(h * gw, 0)).to(tl.uint32, bitcast=True)
    gp = ip - K * 4
    ap = gp - 4
    av = tl.load(A + row * SI + ap // 2, (ap >= 0) & (ap < SI * 2), 0).to(tl.uint16, bitcast=True).to(tl.uint32)
    value = tl.where(col < H, q,
        tl.where(col < H + H // 128 * 4, (s >> ((col % 4) * 8)) & 255,
        tl.where(wp < K * 4, (w >> ((wp % 4) * 8)) & 255,
        tl.where(ip < K * 4, (ids >> ((ip % 4) * 8)) & 255,
        tl.where(gp < 4, (gate >> ((gp % 4) * 8)) & 255,
        tl.where(ap < SI * 2, (av >> ((ap % 2) * 8)) & 255, 0))))))
    tl.store(P + row * WIDTH + col, value.to(tl.uint8), col < WIDTH)


@triton.jit
def _load_u32(P, offset, mask):
    b = tl.load(P + offset, mask, 0).to(tl.uint32)
    b |= tl.load(P + offset + 1, mask, 0).to(tl.uint32) << 8
    b |= tl.load(P + offset + 2, mask, 0).to(tl.uint32) << 16
    b |= tl.load(P + offset + 3, mask, 0).to(tl.uint32) << 24
    return b


@triton.jit
def _unpack(P, Q, SR, W, I, G, A, M, H: tl.constexpr, K: tl.constexpr,
            WIDTH: tl.constexpr, R: tl.constexpr, C: tl.constexpr,
            GS: tl.constexpr, KS: tl.constexpr, SI: tl.constexpr,
            LOCAL_I: tl.constexpr, RANK: tl.constexpr, AI: tl.constexpr):
    rows = tl.program_id(0) * R + tl.arange(0, R)
    cols = tl.program_id(1) * C + tl.arange(0, C)
    mask = (rows[:, None] < M) & (cols[None, :] < H)
    q = tl.load(P + rows[:, None] * WIDTH + cols[None, :], mask, 0)
    tl.store(Q + rows[:, None] * H + cols[None, :], q, mask)
    if tl.program_id(1) == 0:
        gs = tl.arange(0, GS)
        smask = (rows[:, None] < M) & (gs[None, :] < H // 128)
        soff = rows[:, None] * WIDTH + H + gs[None, :] * 4
        scale = _load_u32(P, soff, smask).to(tl.float32, bitcast=True)
        tl.store(SR + rows[:, None] * (H // 128) + gs[None, :], scale, smask)
        ks = tl.arange(0, KS)
        kmask = (rows[:, None] < M) & (ks[None, :] < K)
        koff = rows[:, None] * WIDTH + H + H // 128 * 4 + ks[None, :] * 4
        wb = _load_u32(P, koff, kmask).to(tl.float32, bitcast=True)
        ib = _load_u32(P, koff + K * 4, kmask).to(tl.int32, bitcast=True)
        tl.store(W + rows[:, None] * K + ks[None, :], wb, kmask)
        tl.store(I + rows[:, None] * K + ks[None, :], ib, kmask)
        gate_off = rows * WIDTH + H + H // 128 * 4 + K * 8
        gate = _load_u32(P, gate_off, rows < M).to(tl.float32, bitcast=True)
        tl.store(G + rows, gate, rows < M)
        ai = tl.arange(0, AI)
        amask = (rows[:, None] < M) & (ai[None, :] < LOCAL_I)
        aoff = rows[:, None] * WIDTH + H + H // 128 * 4 + K * 8 + 4 + (RANK * LOCAL_I + ai[None, :]) * 2
        ab = tl.load(P + aoff, amask, 0).to(tl.uint16)
        ab |= tl.load(P + aoff + 1, amask, 0).to(tl.uint16) << 8
        tl.store(A + rows[:, None] * LOCAL_I + ai[None, :], ab.to(tl.bfloat16, bitcast=True), amask)


@triton.jit
def _shared_add(R, S, G, M, H: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, B)
    mask = col < H
    r = tl.load(R + row * H + col, mask, 0).to(tl.float32)
    s = tl.load(S + row * H + col, mask, 0).to(tl.float32)
    g = tl.load(G + row)
    tl.store(R + row * H + col, g * s + r, mask)


def packet_width(hidden, topk, shared_intermediate):
    return triton.cdiv(hidden + hidden // 128 * 4 + topk * 8 + 4 + shared_intermediate * 2, 16) * 16


def pack_qwen_cp_moe_fp8(q, scale, weights, ids, hidden, gate_weight, shared_act, cp_size=2):
    m, h = q.shape
    k = weights.shape[1]
    if (q.dtype != torch.float8_e4m3fn or not q.is_cuda or not q.is_contiguous()
        or h % 128 or hidden.dtype != torch.bfloat16 or hidden.shape != q.shape
        or not hidden.is_contiguous() or scale.dtype != torch.float32
        or scale.shape != (m, h // 128) or weights.dtype != torch.float32
        or ids.dtype != torch.int32 or ids.shape != weights.shape
        or weights.shape[0] != m or not weights.is_contiguous()
        or not ids.is_contiguous() or gate_weight.numel() != h
        or shared_act.dtype != torch.bfloat16 or not shared_act.is_contiguous()
        or shared_act.shape[0] != m or shared_act.shape[1] % cp_size
        or any(t.device != q.device for t in (scale, weights, ids, hidden, gate_weight, shared_act))):
        raise ValueError('Unsupported Qwen CP FP8 packet input')
    si = shared_act.shape[1]
    width = packet_width(h, k, si)
    payload = torch.empty((m, width), device=q.device, dtype=torch.uint8)
    if m:
        _pack[(m,)](q.view(torch.uint8), scale, weights, ids, hidden, gate_weight, shared_act,
                    payload, h, k, si, *scale.stride(), width,
                    triton.next_power_of_2(width),
                    num_warps=min(max(triton.next_power_of_2(triton.cdiv(h, 256)), 4),
                                  8 if m * cp_size >= 1024 else 32))
    return payload


def unpack_qwen_cp_moe_fp8(payload, hidden, topk, shared_intermediate, rank, cp_size=2):
    m, width = payload.shape
    if (payload.dtype != torch.uint8 or not payload.is_cuda or not payload.is_contiguous()
        or hidden % 128 or topk <= 0 or shared_intermediate % cp_size
        or not 0 <= rank < cp_size or width != packet_width(hidden, topk, shared_intermediate)):
        raise ValueError('Unsupported Qwen CP FP8 packet')
    q = torch.empty((m, hidden), device=payload.device, dtype=torch.float8_e4m3fn)
    sr = torch.empty((m, hidden // 128), device=payload.device, dtype=torch.float32)
    weights = torch.empty((m, topk), device=payload.device, dtype=torch.float32)
    ids = torch.empty_like(weights, dtype=torch.int32)
    gate = torch.empty((m,), device=payload.device, dtype=torch.float32)
    local_i = shared_intermediate // cp_size
    shared_act = torch.empty((m, local_i), device=payload.device, dtype=torch.bfloat16)
    if m:
        _unpack[(triton.cdiv(m, 4), triton.cdiv(hidden, 1024))](
            payload, q.view(torch.uint8), sr, weights, ids, gate, shared_act,
            m, hidden, topk, width, 4, 1024,
            triton.next_power_of_2(hidden // 128), triton.next_power_of_2(topk),
            shared_intermediate, local_i, rank, triton.next_power_of_2(local_i), num_warps=4)
    return q, sr, weights, ids, gate, shared_act


def add_gated_shared(routed, shared, gate):
    m, h = routed.shape
    if m:
        _shared_add[(m,)](routed, shared, gate, m, h, triton.next_power_of_2(h))
    return routed
