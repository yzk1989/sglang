"""CP2 BF16 reduction on rank-local Zigzag rows. Isolated experiment."""

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as sm
import triton
import triton.language as tl


@triton.jit
def _take_sum(local, peer, index, result, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    tile = tl.program_id(0)
    row = tile // (WIDTH // BLOCK)
    col = tile % (WIDTH // BLOCK) * BLOCK + tl.arange(0, BLOCK)
    src = tl.load(index + row)
    off = tl.maximum(src, 0) * WIDTH + col
    x = tl.load(local + off)
    y = tl.load(peer + off)
    s = x.to(tl.float32) + y.to(tl.float32)
    tl.store(result + row * WIDTH + col, tl.where(src >= 0, s, 0.0))


@triton.jit
def _map(segments, out, BLOCK: tl.constexpr):
    i = tl.program_id(0)
    start = tl.load(segments + i * 3)
    dest = tl.load(segments + i * 3 + 1)
    size = tl.load(segments + i * 3 + 2)
    for j in range(0, size, BLOCK):
        off = j + tl.arange(0, BLOCK)
        tl.store(
            out + dest + off, tl.where(start >= 0, start + off, -1), mask=off < size
        )


def mapping(split, order, physical, device):
    starts = []
    offset = 0
    for n in split:
        starts.append(offset)
        offset += n
    pieces = []
    dst = 0
    for i in order:
        pieces.append((starts[i], dst, split[i]))
        dst += split[i]
    assert dst <= physical
    if dst < physical:
        pieces.append((-1, dst, physical - dst))
    specs = torch.tensor(pieces, dtype=torch.int32, pin_memory=True).to(
        device, non_blocking=True
    )
    index = torch.empty(physical, dtype=torch.int32, device=device)
    _map[(len(pieces),)](specs, index, 256)
    return index


class Peer:
    def __init__(self, group, capacity=32768, width=2560):
        rank = dist.get_rank(group)
        assert dist.get_world_size(group) == 2 and rank in (0, 1) and width % 512 == 0
        self.width = width
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.group = group
        self.store = sm.empty(
            (capacity, width), device=self.device, dtype=torch.bfloat16
        )
        self.handle = sm.rendezvous(self.store, group)
        assert self.handle.rank == rank
        self.remote = self.handle.get_buffer(
            1 - rank, self.store.shape, self.store.dtype
        )
        self.stream = torch.cuda.current_stream()

    def reduce(self, partial, index):
        assert torch.cuda.current_stream() == self.stream
        assert (
            partial.shape[0] <= self.store.shape[0] and partial.shape[1] == self.width
        )
        assert partial.dtype == torch.bfloat16 and partial.is_contiguous()
        if partial.data_ptr() != self.store.data_ptr():
            self.store[: len(partial)].copy_(partial)
        out = partial.new_empty((index.numel(), self.width))
        # Publish completed local writes before any peer loads. All peer reads
        # must retire before either producer can reuse its buffer.
        self.handle.barrier()
        _take_sum[(index.numel() * (self.width // 512),)](
            self.store, self.remote, index, out, self.width, 512
        )
        self.handle.barrier()
        return out
