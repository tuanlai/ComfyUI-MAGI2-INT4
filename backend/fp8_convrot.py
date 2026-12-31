"""Optional FP8 tensor-core ConvRot kernels (MoE experts + dense projections).

Adapted from the ConvRot FP8 kernels in WF-MAGI2 (https://github.com/Work-Fisher/WF-MAGI2,
`backend/ada_fp8.py` and `grouped.py`, Work-Fisher / mesmerlord lineage; full credit in README's Credits section),
self-contained for ComfyUI-MAGI2-INT4-Local:
- consumes the raw packed INT4 (`[N, K/2]` int8) and `weight_scale` (`[N]` fp32) already resident in our caches;
- fuses Hadamard rotation + FP8 row quantization on activations and SwiGLU + rotation + per-256-block FP8 quantization;
- MoE down projection accumulates route-weighted results directly into an FP32 accumulator via atomics;
- dense projections pre-expand INT4 codes into FP8 once per layer load, quantize activations per row to FP8 and run
  `torch._scaled_mm` (cuBLASLt FP8 tensor cores), then rescale by row & channel scales.

Lossy relative to exact BF16 (activation FP8 rounding, TF32 Hadamard rotation), enabled only when the user selects
speed_mode="FP8 Fast". Falls back cleanly (returning False) on recoverable operator errors.
"""
from __future__ import annotations

from functools import lru_cache
import torch
from torch import Tensor

try:
    import triton
    import triton.language as tl
except Exception:
    triton = None
    tl = None


if triton is not None:
    @triton.jit
    def _qk_kernel(Raw, WQ, WK, Rope, Positions, Q, K, V, row_stride, start,
                   EPS: tl.constexpr, H: tl.constexpr, G: tl.constexpr, D: tl.constexpr,
                   R: tl.constexpr, BLOCK: tl.constexpr, PERM: tl.constexpr):
        row = tl.program_id(0)
        group = tl.program_id(1)
        if PERM:
            pos = tl.load(Positions + start + row).to(tl.int64)
        else:
            pos = (start + row).to(tl.int64)
        cols = tl.arange(0, D // 2)
        spin = cols < R // 2
        c0 = tl.where(spin, cols, cols + R // 2)
        c1 = tl.where(spin, cols + R // 2, cols + D // 2)
        head = group * BLOCK + tl.arange(0, BLOCK)
        offset = row * row_stride + head[:, None] * D
        a = tl.load(Raw + offset + c0[None, :]).to(tl.float32)
        b = tl.load(Raw + offset + c1[None, :]).to(tl.float32)
        norm = tl.rsqrt(tl.sum(a * a + b * b, axis=1) * (1.0 / D) + EPS)
        sn = tl.load(Rope + pos * R + cols, spin, 0.).to(tl.float32)
        cs = tl.load(Rope + pos * R + R // 2 + cols, spin, 1.).to(tl.float32)
        if group < H // BLOCK:
            u = a * norm[:, None] * tl.load(WQ + c0)[None, :]
            v = b * norm[:, None] * tl.load(WQ + c1)[None, :]
            dst = (pos * H + head[:, None]) * D
            tl.store(Q + dst + c0[None, :], u * cs[None, :] - v * sn[None, :])
            tl.store(Q + dst + c1[None, :], v * cs[None, :] + u * sn[None, :])
        else:
            u = a * norm[:, None] * tl.load(WK + c0)[None, :]
            v = b * norm[:, None] * tl.load(WK + c1)[None, :]
            dst = (pos * G + head[:, None] - H) * D
            tl.store(K + dst + c0[None, :], u * cs[None, :] - v * sn[None, :])
            tl.store(K + dst + c1[None, :], v * cs[None, :] + u * sn[None, :])
            tl.store(V + dst + cols[None, :], tl.load(Raw + offset + G * D + cols[None, :]))
            tl.store(V + dst + D // 2 + cols[None, :],
                     tl.load(Raw + offset + G * D + D // 2 + cols[None, :]))

    @triton.jit
    def _expand_four(q):
        return tl.inline_asm_elementwise(
            asm="""{
                .reg .b32 p, n, inv;
                prmt.b32 p, 0x44403800, 0x4e4c4a48, $1;
                xor.b32 inv, $1, 0x8888;
                prmt.b32 n, 0x65666768, 0x5c606264, inv;
                mad.lo.u32 $0, n, 2, p;
            }""",
            constraints="=r,r", args=[q.to(tl.uint32)], dtype=tl.uint32, is_pure=True, pack=1)

    @triton.jit
    def _int4_codes(q):
        w = _expand_four(q)
        even = tl.interleave(w.to(tl.uint8), (w >> 16).to(tl.uint8))
        odd = tl.interleave((w >> 8).to(tl.uint8), (w >> 24).to(tl.uint8))
        return tl.interleave(even, odd).to(tl.float8e4nv, bitcast=True)

    @triton.jit
    def _expand_kernel(Q, Out, BLOCK: tl.constexpr):
        offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        tl.store(Out + offsets, _expand_four(tl.load(Q + offsets)))

    @triton.jit
    def _e4m3(x):
        return tl.inline_asm_elementwise(
            asm="""{
                .reg .b16 lo, hi;
                cvt.rn.satfinite.e4m3x2.f32 lo, $2, $1;
                cvt.rn.satfinite.e4m3x2.f32 hi, $4, $3;
                mov.b32 $0, {lo, hi};
            }""",
            constraints="=r,f,f,f,f", args=[x], dtype=tl.uint8,
            is_pure=True, pack=4).to(tl.float8e4nv, bitcast=True)

    @triton.jit
    def _quant_kernel(X, Out, S, M, K: tl.constexpr, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        j = tl.arange(0, BLOCK)
        x = tl.load(X + row * K + j, mask=(row < M) & (j < K), other=0.).to(tl.float32)
        step = tl.maximum(tl.max(tl.abs(x), axis=0), 1.e-12) * (1.0 / 448.0)
        tl.store(Out + row * K + j, _e4m3(x / step), mask=j < K)
        tl.store(S + row, tl.where(row < M, step, 0.))

    @triton.jit
    def _rescale_kernel(Y, SX, SW, Out, N: tl.constexpr, ADD: tl.constexpr, BLOCK: tl.constexpr):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        w = tl.load(SW + (i % N))
        x = tl.load(SX + (i // N))
        value = tl.load(Y + i).to(tl.float32) * (w * x)
        if ADD:
            value = value.to(tl.bfloat16).to(tl.float32) + tl.load(Out + i).to(tl.float32)
        tl.store(Out + i, value)

    @triton.jit
    def _rotate_kernel(X, H16, Out, S, stride, WIDTH: tl.constexpr, SWIGLU: tl.constexpr):
        pid = tl.program_id(0)
        row = pid // (WIDTH // 256) if SWIGLU else pid
        size: tl.constexpr = 256 if SWIGLU else 512
        height: tl.constexpr = size // 16
        local = tl.arange(0, height)[:, None] * 16 + tl.arange(0, 16)[None, :]
        h = tl.load(H16 + tl.arange(0, 16)[:, None] * 16 + tl.arange(0, 16)[None, :])
        if SWIGLU:
            offset = row * stride + (pid % (WIDTH // 256)) * 256 + local
            gate = tl.minimum(tl.load(X + offset).to(tl.float32), 7.0)
            up = tl.clamp(tl.load(X + offset + WIDTH).to(tl.float32), -7., 7.)
            x = (gate * tl.sigmoid(1.702 * gate) * (up + 1.)).to(tl.bfloat16).to(tl.float32)
        else:
            x = tl.load(X + row * stride + local).to(tl.float32)
        mid = tl.dot(x, h, input_precision="tf32")
        mid = tl.permute(tl.reshape(mid, (size // 256, 16, 16)), (0, 2, 1))
        rot = tl.dot(tl.reshape(mid, (height, 16)), h, input_precision="tf32")
        rot = tl.permute(tl.reshape(rot, (size // 256, 16, 16)), (0, 2, 1))
        values = tl.reshape(rot, (size,))
        scale = tl.maximum(tl.max(tl.abs(values), axis=0), 1.e-12) * (1.0 / 448.0)
        tl.store(Out + pid * size + tl.arange(0, size), _e4m3(values / scale))
        tl.store(S + pid, scale)

    @triton.jit
    def _grouped_fp8_kernel(X, SX, Q, SW, Tiles, Ids, Routes, Out,
                            N: tl.constexpr, K: tl.constexpr, DOWN: tl.constexpr,
                            BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        pid = tl.program_id(0)
        tile = pid // (N // BN)
        col = pid % (N // BN) * BN + tl.arange(0, BN)
        start = tl.load(Tiles + tile * 3)
        end = tl.load(Tiles + tile * 3 + 1)
        expert = tl.load(Tiles + tile * 3 + 2)
        row = start + tl.arange(0, BM)
        valid = row < end
        token = tl.load(Ids + row, valid, 0).to(tl.int32)
        weight = Q + (expert * N + col[:, None]) * (K // 4)
        kk = tl.arange(0, BK)
        pk = tl.arange(0, BK // 4)
        acc = tl.zeros((BM, BN), tl.float32)
        if DOWN:
            for block in range(0, K // 256):
                partial = tl.zeros((BM, BN), tl.float32)
                for k in tl.static_range(0, 256, BK):
                    j = block * 256 + k
                    a = tl.load(X + row[:, None] * K + j + kk[None, :], valid[:, None], 0.)
                    b = tl.load(weight + j // 4 + pk[None, :])
                    partial = tl.dot(a, tl.trans(_int4_codes(b)), partial)
                sx = tl.load(SX + row * (K // 256) + block, valid, 0.)
                acc += partial * sx[:, None]
            route = tl.load(Routes + row, valid, 0.)
            sw = tl.load(SW + expert * N + col)
            projected = (acc * sw[None, :]).to(tl.bfloat16)
            weighted = projected.to(tl.float32) * route[:, None]
            tl.atomic_add(Out + token[:, None] * N + col[None, :], weighted, valid[:, None], sem="relaxed")
        else:
            for k in range(0, K, BK):
                a = tl.load(X + token[:, None] * K + k + kk[None, :])
                b = tl.load(weight + k // 4 + pk[None, :])
                acc = tl.dot(a, tl.trans(_int4_codes(b)), acc)
            sx = tl.load(SX + token)
            sw = tl.load(SW + expert * N + col)
            tl.store(Out + row[:, None] * N + col[None, :], acc * sx[:, None] * sw[None, :], valid[:, None])


@lru_cache(maxsize=8)
def _h16(device) -> Tensor:
    h4 = 1 - 2 * torch.eye(4, device="cpu", dtype=torch.float32).flip(1)
    return (torch.kron(h4, h4) / 4.0).to(device=torch.device(device), dtype=torch.float32).contiguous()


@lru_cache(maxsize=8)
def _unit(device_str: str) -> Tensor:
    return torch.ones(1, device=torch.device(device_str), dtype=torch.float32)


def supported(device: torch.device) -> bool:
    return (
        triton is not None
        and device.type == "cuda"
        and hasattr(torch, "float8_e4m3fn")
        and hasattr(tl, "float8e4nv")
        and hasattr(torch, "_scaled_mm")
    )


class DenseFP8:
    """Transient FP8 weight codes for one 2D slice [N, K/2] int8 + [N] float32 weight scale."""

    def __init__(self, codes: Tensor, scale: Tensor):
        self.codes = codes
        self.scale = scale

    @classmethod
    def from_packed(cls, packed: Tensor, scale: Tensor) -> "DenseFP8 | None":
        if (
            not supported(packed.device)
            or packed.dtype != torch.int8
            or scale.dtype != torch.float32
            or packed.ndim != 2
            or packed.shape[0] % 512 != 0
            or packed.shape[1] % 128 != 0
            or scale.numel() != packed.shape[0]
            or not packed.is_contiguous()
        ):
            return None
        try:
            device = packed.device
            n, half = packed.shape
            codes = torch.empty((n, 2 * half), dtype=torch.float8_e4m3fn, device=device)
            step = max(1, (32 * 1024**2) // (128 * half)) * 128
            step = min(step, n)
            with torch.cuda.device(device):
                for i in range(0, n, step):
                    tile = packed[i:i + step].contiguous().to(device)
                    # Ensure multiple of 1024 input bytes for vectorized expansion grid
                    n_elems = tile.numel()
                    if n_elems % 1024 == 0:
                        _expand_kernel[(n_elems // 1024,)](tile.view(torch.int16), codes[i:i + step].view(torch.int32), 512)
                    else:
                        # Fallback exact expansion via reference per-expert nibble table for odd shapes
                        codes[i:i + step] = _expand_nibbles_exact(tile, n, 2 * half)
                    del tile
            return cls(codes, scale.contiguous().view(-1).to(device))
        except Exception:
            return None

    def linear(self, x: Tensor, out: Tensor | None = None, add: bool = False) -> Tensor:
        if (
            x.dtype != torch.bfloat16
            or not x.is_contiguous()
            or x.shape[1] != self.codes.shape[1]
            or not len(x)
        ):
            raise ValueError(f"DenseFP8.linear expects contiguous BF16 [M, {self.codes.shape[1]}], got {tuple(x.shape)} {x.dtype}")
        m, k = x.shape
        n = self.codes.shape[0]
        padded = (m + 15) // 16 * 16
        a = torch.empty((padded, k), dtype=self.codes.dtype, device=x.device)
        sx = torch.empty(padded, dtype=torch.float32, device=x.device)
        blk = triton.next_power_of_2(k)
        with torch.cuda.device(x.device):
            _quant_kernel[(padded,)](x, a, sx, m, k, blk, num_warps=8)
            one = _unit(str(x.device))
            y = torch._scaled_mm(a, self.codes.T, scale_a=one, scale_b=one, out_dtype=torch.bfloat16, use_fast_accum=False)
            if out is None:
                out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
            _rescale_kernel[(m * n // 512,)](y, sx, self.scale, out, n, add, 512, num_warps=4)
        return out


def _expand_nibbles_exact(tile: Tensor, n_rows_hint: int, out_cols: int) -> Tensor:
    """Exact nibble-to-FP8 expansion fallback for non-aligned tiles (rare)."""
    codes = torch.tensor([float(i if i < 8 else i - 16) for i in range(16)], device=tile.device, dtype=torch.float32)
    u = tile.to(torch.uint8)
    lo = codes[(u & 15).long()]
    hi = codes[(u >> 4).long()]
    # interleave lo, hi along last dim
    out = torch.stack([lo, hi], dim=-1).reshape(tile.shape[0], -1)
    return out[:, :out_cols].to(torch.float8_e4m3fn)


def rotate_fp8_rows(head: Tensor):
    """Apply H256 ConvRot rotation to raw BF16 head rows [S, 512] and quantize per row to FP8.

    Returns tuple (values_fp8 [S, 512], scales_fp32 [S], raw_bf16 [S, 512]) or None on failure.
    """
    if triton is None or head.shape[-1] != 512 or head.dtype != torch.bfloat16:
        return None
    try:
        head_c = head.contiguous()
        with torch.cuda.device(head.device):
            data = torch.empty(head_c.shape, dtype=torch.float8_e4m3fn, device=head.device)
            sx = torch.empty((len(head_c),), dtype=torch.float32, device=head.device)
            _rotate_kernel[(len(head_c),)](head_c, _h16(head.device), data, sx, head_c.stride(0), 512, False, num_warps=1)
        return (data, sx, head_c)
    except Exception:
        return None


def swiglu7_rotate_fp8(pair: Tensor):
    width = pair.shape[1] // 2
    data = torch.empty((len(pair), width), dtype=torch.float8_e4m3fn, device=pair.device)
    sx = torch.empty((len(pair), width // 256), dtype=torch.float32, device=pair.device)
    _rotate_kernel[(sx.numel(),)](pair, _h16(pair.device), data, sx, pair.stride(0), width, True, num_warps=1)
    return data, sx


def expert_chunk(head_fp8, gate, down, tab: Tensor, bm: int, take: Tensor, route: Tensor, acc: Tensor) -> bool:
    """Run fused gate/up -> SwiGLU/rotate/FP8 -> down + route-weighted atomic scatter into acc.

    head_fp8: tuple (values [S,512] fp8, scales [S] fp32, raw)
    gate / down: tuples (packed int8 [E_sub, N, K_half], scale float32 [E_sub, N])
    tab / bm: tile table rows (start, group_end, local_expert) and BM
    take: int32 token indices [n_rows_chunk] for gate gather and acc scatter
    route: float32 route weights [n_rows_chunk]
    acc: float32 [S, d_head] output accumulator (zeroed beforehand for the head)
    """
    try:
        device = acc.device
        qg, swg = gate
        qd, swd = down
        with torch.cuda.device(device):
            pair = torch.empty((len(take), qg.shape[1]), dtype=torch.bfloat16, device=device)
            n_g, half_g = qg.shape[1], qg.shape[2]
            bn_g, bk = 128, 128
            _grouped_fp8_kernel[(tab.shape[0] * (n_g // bn_g),)](
                head_fp8[0], head_fp8[1], qg.view(torch.int16), swg.contiguous(), tab, take, route, pair,
                n_g, half_g * 2, False, bm, bn_g, bk, num_warps=4, num_stages=2,
            )
            data, sx = swiglu7_rotate_fp8(pair)
            del pair
            n_d, half_d = qd.shape[1], qd.shape[2]
            bn_d = 64
            _grouped_fp8_kernel[(tab.shape[0] * (n_d // bn_d),)](
                data, sx, qd.view(torch.int16), swd.contiguous(), tab, take, route, acc,
                n_d, half_d * 2, True, bm, bn_d, bk, num_warps=4, num_stages=2,
            )
            del data, sx
        return True
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception:
        return False


def run_moe_head(
    head_raw_bf16: Tensor,
    probs_h: Tensor,
    ids_h: Tensor,
    gu_q_h: Tensor,
    gu_sc_h: Tensor,
    dn_q_h: Tensor,
    dn_sc_h: Tensor,
    top_k: int,
    batch_experts: int = 32,
    limit: int = 16384,
) -> Tensor:
    """Run FP8 fused MoE for a single head whose ``E`` expert weights are already on GPU.

    head_raw_bf16: [S, 512] bf16 raw (unrotated) activations for this head
    probs_h, ids_h: [S, top_k] routing weights and local expert ids (0..E-1)
    gu_q_h: [E, 2F, K/2] int8, gu_sc_h: [E, 2F] float32 (gate rows first, up rows second)
    dn_q_h: [E, d_head, F/2] int8, dn_sc_h: [E, d_head] float32
    Returns [S, 512] float32 output for this head.
    """
    S, d = head_raw_bf16.shape
    dev = head_raw_bf16.device
    E = gu_q_h.shape[0]
    head_fp8 = rotate_fp8_rows(head_raw_bf16)
    if head_fp8 is None:
        raise RuntimeError("rotate_fp8_rows failed on head input")

    flat = ids_h.flatten()
    order = torch.argsort(flat, stable=True)
    tokens = (order // top_k).to(torch.int32).contiguous()
    wts = probs_h.flatten()[order].float().contiguous()
    counts = torch.bincount(flat, minlength=E).tolist()
    prefix = [0]
    for cn in counts:
        prefix.append(prefix[-1] + cn)
    total = prefix[E]
    acc = torch.zeros(S, d, dtype=torch.float32, device=dev)
    if total == 0:
        return acc

    epb = max(1, int(batch_experts))
    lim = max(1024, int(limit))
    for lo in range(0, E, epb):
        hi = min(E, lo + epb)
        r0, r1 = prefix[lo], prefix[hi]
        if r0 == r1:
            continue
        for w0 in range(r0, r1, lim):
            w1 = min(r1, w0 + lim)
            e0 = lo
            while e0 < hi and prefix[e0 + 1] <= w0:
                e0 += 1
            e1 = e0
            while e1 < hi and prefix[e1] < w1:
                e1 += 1
            if e1 <= e0 or w1 <= w0:
                continue
            n_win = w1 - w0
            bm = 32 if n_win <= (e1 - e0) * 32 else 64
            tab_list: list[tuple[int, int, int]] = []
            for i in range(e0, e1):
                a = max(prefix[i], w0) - w0
                b = min(prefix[i + 1], w1) - w0
                le = i - e0
                for st in range(a, b, bm):
                    tab_list.append((st, b, le))
            tab = torch.tensor(tab_list, dtype=torch.int32, device="cpu").to(dev)
            take = tokens[w0:w1]
            route = wts[w0:w1]
            ok = expert_chunk(
                head_fp8,
                (gu_q_h[e0:e1], gu_sc_h[e0:e1].view(e1 - e0, -1)),
                (dn_q_h[e0:e1], dn_sc_h[e0:e1].view(e1 - e0, -1)),
                tab, bm, take, route, acc,
            )
            if not ok:
                raise RuntimeError(f"expert_chunk failed for experts [{e0}, {e1}) rows {n_win}")
    return acc
