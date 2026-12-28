# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging

import torch
import triton
import triton.experimental.tle.language as tle
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

try:
    from triton.experimental.tle.language.gpu.mthreads import (
        MTHREADS_GEMM_COMPILER_OPTIONS_VERSION,
        MTHREADS_TLE_CONSUMER_SYNC_VERSION,
        TMECachePolicy,
    )
except ImportError:
    MTHREADS_GEMM_COMPILER_OPTIONS_VERSION = 0
    MTHREADS_TLE_CONSUMER_SYNC_VERSION = 0
    TMECachePolicy = None

try:
    from triton.experimental.tle.language.gpu.mthreads import (
        MTHREADS_TLE_16_WARP_PERSISTENT_VERSION,
        MTHREADS_TLE_PERSISTENT_ORDERED_SQMMA_VERSION,
        MusaSqmmaEncoding,
    )
except ImportError:
    MTHREADS_TLE_16_WARP_PERSISTENT_VERSION = 0
    MTHREADS_TLE_PERSISTENT_ORDERED_SQMMA_VERSION = 0
    MusaSqmmaEncoding = None

# Named readers need CTA-wide initialization and per-epoch consumer rendezvous.
MULTICAST_ON = (
    MTHREADS_GEMM_COMPILER_OPTIONS_VERSION >= 2
    and MTHREADS_TLE_CONSUMER_SYNC_VERSION >= 1
)
LARGE_M_256_ON = (
    MULTICAST_ON
    and MTHREADS_TLE_16_WARP_PERSISTENT_VERSION >= 1
    and MTHREADS_TLE_PERSISTENT_ORDERED_SQMMA_VERSION >= 1
    and MusaSqmmaEncoding is not None
    and {"SlicedEncoding", "set_layout"} <= vars(tle.gpu).keys()
)
# Resolve optional TME hints at import time; older SDKs do not export this type.
A_CACHE_POLICY = tl.constexpr(
    TMECachePolicy(inner="normal", outer="persist") if MULTICAST_ON else None
)
B_CACHE_POLICY = tl.constexpr(
    TMECachePolicy(inner="normal", outer="normal") if MULTICAST_ON else None
)
NO_CACHE_POLICY = tl.constexpr(
    TMECachePolicy(inner="normal", outer="none") if MULTICAST_ON else None
)
logger = logging.getLogger(__name__)
CONSUMER_WARPS = 8
PRODUCER_WARPS = 4
LARGE_M_LLC_OPTIONS = (
    "-mtgpu-opt-level=1 -mtgpu-tiny-offset-hint=1 -mtgpu-enable-const-calc=1"
)


@libentry()
@triton.jit
def grouped_fp8_gemv(
    A,
    B,
    C,
    SA,
    SB,
    Groups,
    N: tl.constexpr,
    K: tl.constexpr,
    SAM: tl.constexpr,
    SAK: tl.constexpr,
    SBE: tl.constexpr,
    SBN: tl.constexpr,
    SBK: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    if N * K >= 2**31:
        cols = cols.to(tl.int64)
    group = tl.load(Groups + row)
    kk = tl.arange(0, BK)
    scale_k = tl.arange(0, BK // 128)
    acc = tl.zeros((BN,), tl.float32)
    for base in range(tl.cdiv(K, BK)):
        offsets = base * BK + kk
        a = tl.load(A + row * K + offsets, offsets < K, 0.0).to(tl.float32)
        b = tl.load(
            B + group.to(tl.int64) * N * K + cols[:, None] * K + offsets[None, :],
            (cols[:, None] < N) & (offsets[None, :] < K),
            0.0,
        ).to(tl.float32)
        partial = tl.sum((b * a[None, :]).reshape((BN, BK // 128, 128)), 2)
        sk = base * (BK // 128) + scale_k
        sa = tl.load(SA + row * SAM + sk * SAK, sk < K // 128, 0.0)
        sb = tl.load(
            SB + group * SBE + (cols[:, None] // 128) * SBN + sk[None, :] * SBK,
            (cols[:, None] < N) & (sk[None, :] < K // 128),
            0.0,
        )
        acc += tl.sum(partial * sa[None, :] * sb, 1)
    tl.store(C + row * N + cols, acc, cols < N)


@libentry()
@triton.jit
def grouped_fp8_single_k_kernel(
    A,
    B,
    C,
    SA,
    SB,
    Groups,
    Tasks,
    TILES: tl.constexpr,
    M,
    N: tl.constexpr,
    SAM: tl.constexpr,
    SBE: tl.constexpr,
    SBN: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    pm, pn = tl.program_id(0), tl.program_id(1)
    active = pm < tl.load(Tasks + TILES)
    first = tl.load(Tasks + pm, active, 0)
    group = tl.load(Groups + first)
    aa = tle.gpu.alloc(
        (BM, 128), A.dtype, scope=tle.gpu.smem, nv_mma_shared_layout=True
    )
    bb = tle.gpu.alloc(
        (BN, 128), B.dtype, scope=tle.gpu.smem, nv_mma_shared_layout=True
    )
    full_a = tle.gpu.alloc_barriers(
        1, arrive_count=1, init=tle.gpu.PENDING, expect_bytes=BM * 128
    )
    full_b = tle.gpu.alloc_barriers(
        1, arrive_count=1, init=tle.gpu.PENDING, expect_bytes=BN * 128
    )
    if active:
        tle.gpu.copy(A, aa, (BM, 128), (first, 0), barrier=full_a[0])
        tle.gpu.copy(B, bb, (BN, 128), (group * N + pn * BN, 0), barrier=full_b[0])
        tle.gpu.barrier_wait(full_a[0], phaseIdx=0)
        tle.gpu.barrier_wait(full_b[0], phaseIdx=0)
        acc = tle.gpu.wgmma(aa, bb, tl.zeros((BM, BN), tl.float32), trans_b=True)
        acc = tle.gpu.wgmma_wait(0, acc)
        rows = first + tl.arange(0, BM)
        cols = pn * BN + tl.arange(0, BN)
        sa = tl.load(SA + rows * SAM, rows < M, 0)
        sb = tl.load(SB + group * SBE + (cols // 128) * SBN, cols < N, 0)
        valid = tl.load(Groups + rows, rows < M, -1) == group
        tl.store(
            C + rows.to(tl.int64)[:, None] * N + cols[None, :],
            acc * sa[:, None] * sb[None, :],
            (rows[:, None] < M) & valid[:, None] & (cols[None, :] < N),
        )


@libentry()
@triton.jit
def grouped_fp8_tasks(
    Counts,
    Tasks,
    E: tl.constexpr,
    TILES: tl.constexpr,
    BM: tl.constexpr,
    BLOCK_E: tl.constexpr,
    PACK: tl.constexpr,
):
    # Store one word per M tile. A, scales, routing and C stay compact.
    expert = tl.program_id(0)
    ids = tl.arange(0, BLOCK_E)
    counts = tl.load(Counts + ids, ids < expert, 0)
    first = tl.sum(counts, 0)
    length = tl.load(Counts + expert)
    tile = tl.sum(tl.cdiv(counts, BM), 0)
    nt = tl.cdiv(length, BM)
    for chunk in range(tl.cdiv(nt, 64)):
        i = chunk * 64 + tl.arange(0, 64)
        pos = first + i * BM
        if PACK:
            # M <= 65536 and E <= 32767, so row start and expert fit one int32.
            pos = pos | (expert << 16)
        tl.store(Tasks + tile + i, pos, i < nt)
    if expert == E - 1:
        tl.store(Tasks + TILES, tile + nt)


@triton.jit
def grouped_fp8_task(
    Tasks,
    Groups,
    task,
    total,
    N: tl.constexpr,
    BN: tl.constexpr,
    GROUP_M: tl.constexpr = 1,
):
    columns: tl.constexpr = tl.cdiv(N, BN)
    is_valid = task < total
    if GROUP_M == 2:
        # Visit two adjacent row tiles per column. If only one row tile
        # remains, give it the full set of columns in their original order.
        first = task // (2 * columns) * 2
        tail = first + 1 >= total // columns
        tile = first + tl.where(tail, 0, task % 2)
        pn = tl.where(tail, task % columns, task // 2 % columns)
    elif GROUP_M == 1:
        tile = task // columns
        pn = task % columns
    else:
        # Adjacent M tiles reuse the same B partition before advancing in N.
        span: tl.constexpr = GROUP_M * columns
        first = task // span * GROUP_M
        width = tl.maximum(1, tl.minimum(GROUP_M, total // columns - first))
        tile = first + task % span % width
        pn = tl.where(is_valid, task % span // width, 0)
    pm = tl.load(Tasks + tile, is_valid, 0)
    expert = tl.load(Groups + pm)
    return pm, pn, expert, is_valid


@triton.jit
def _grouped_fp8_sqmma_decode(
    Tasks,
    task,
    num_m,
    N: tl.constexpr,
    BN: tl.constexpr,
    M_GRP: tl.constexpr,
    N_GRP: tl.constexpr,
    M_FAST: tl.constexpr,
):
    # Walk macro-blocks of M_GRP row-tiles across N-strips of N_GRP columns.
    columns: tl.constexpr = tl.cdiv(N, BN)
    macro: tl.constexpr = M_GRP * columns
    mg = task // macro
    in_mg = task % macro
    m_first = mg * M_GRP
    m_cnt = tl.maximum(1, tl.minimum(M_GRP, num_m - m_first))
    ng_span = m_cnt * N_GRP
    ng = in_mg // ng_span
    in_ng = in_mg % ng_span
    if columns % N_GRP != 0:
        n_cnt = tl.minimum(N_GRP, columns - ng * N_GRP)
    else:
        n_cnt = N_GRP
    if M_FAST:
        n_loc = in_ng // m_cnt
        m_loc = in_ng % m_cnt
        n_loc = tl.where((mg & 1) == 1, n_cnt - 1 - n_loc, n_loc)
    else:
        m_loc = in_ng // n_cnt
        n_loc = in_ng % n_cnt
        m_loc = tl.where((ng & 1) == 1, m_cnt - 1 - m_loc, m_loc)
    word = tl.load(Tasks + m_first + m_loc)
    expert = word >> 20
    pm = word & 0xFFFFF
    return pm, ng * N_GRP + n_loc, expert


@triton.jit
def _grouped_fp8_sqmma_producer(
    writer,
    A,
    B,
    B2,
    Tasks,
    M,
    TILES,
    PROGRAMS: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    M_GRP: tl.constexpr,
    N_GRP: tl.constexpr,
    M_FAST: tl.constexpr,
    A_CP: tl.constexpr,
    B_CP: tl.constexpr,
):
    pid = tl.program_id(0)
    num_m = tl.load(Tasks + TILES)
    columns: tl.constexpr = tl.cdiv(N, BN)
    total = num_m * columns
    steps: tl.constexpr = K // 128
    k_idx = 0
    for task in tl.range(pid, total, PROGRAMS, num_stages=1):
        pm, pn, expert = _grouped_fp8_sqmma_decode(
            Tasks, task, num_m, N, BN, M_GRP, N_GRP, M_FAST
        )
        tme_pm = tl.minimum(pm, M - BM)
        b_row = expert * N + pn * BN
        for kb in tl.range(0, steps, num_stages=1):
            seq = (k_idx + kb) & 0x7FFFFFFF
            slot = writer.acquire(seq)
            if BN == 192:
                tle.gpu.copy(
                    B, slot.b01, (128, 128), (b_row, kb << 7), cache_policy=B_CP
                )
                tle.gpu.copy(
                    B2, slot.b2, (64, 128), (b_row + 128, kb << 7), cache_policy=B_CP
                )
            else:
                tle.gpu.copy(B, slot.b, (BN, 128), (b_row, kb << 7), cache_policy=B_CP)
            tle.gpu.copy(A, slot.a, (BM, 128), (tme_pm, kb << 7), cache_policy=A_CP)
            writer.commit(seq)
        k_idx += steps


@libentry()
@triton.jit(do_not_specialize=["M", "TILES", "SA_CTAS"])
def _grouped_fp8_sqmma_prep(
    Counts,
    Tasks,
    SA,
    SA_T,
    M,
    TILES,
    SA_CTAS,
    E: tl.constexpr,
    BM_TASK: tl.constexpr,
    BLOCK_E: tl.constexpr,
    STEPS: tl.constexpr,
    SAM: tl.constexpr,
    SAK: tl.constexpr,
    BM_PREP: tl.constexpr,
    BK_CHUNK: tl.constexpr,
    NEED_SA_T: tl.constexpr,
):
    # Pack per-tile (row_start, expert) metadata and optionally transpose SA
    # into [STEPS, M] for coalesced K-loop scale loads (no scale-ratio math).
    pid = tl.program_id(0)
    if NEED_SA_T:
        if pid < SA_CTAS:
            rows = pid * BM_PREP + tl.arange(0, BM_PREP)
            rmask = rows < M
            ks = tl.arange(0, BK_CHUNK)
            for k0 in tl.range(0, STEPS, BK_CHUNK, num_stages=1):
                k_cur = k0 + ks
                c_mask = rmask[:, None] & (k_cur[None, :] < STEPS)
                vals = tl.load(
                    SA + rows[:, None] * SAM + k_cur[None, :] * SAK, c_mask, 0.0
                )
                tl.store(
                    SA_T + k_cur[:, None] * M + rows[None, :],
                    tl.trans(vals),
                    (k_cur[:, None] < STEPS) & rmask[None, :],
                )
    if (not NEED_SA_T) or (pid >= SA_CTAS):
        expert = pid - SA_CTAS
        ids = tl.arange(0, BLOCK_E)
        counts = tl.load(Counts + ids, ids < expert, 0)
        first = tl.sum(counts, 0)
        length = tl.load(Counts + expert)
        tile = tl.sum(tl.cdiv(counts, BM_TASK), 0)
        nt = tl.cdiv(length, BM_TASK)
        # Pack row start (< 2^20) and expert ID (< 2048) into nonnegative int32.
        for chunk in range(tl.cdiv(nt, 64)):
            i = chunk * 64 + tl.arange(0, 64)
            pos = first + i * BM_TASK
            tl.store(Tasks + tile + i, pos | (expert << 20), i < nt)
        if expert == E - 1:
            tl.store(Tasks + TILES, tile + nt)


@triton.jit
def _grouped_fp8_sqmma_consumer(
    reader,
    sync_bars,
    C,
    SA_T,
    SB,
    Groups,
    Tasks,
    M,
    TILES,
    SAK_T,
    PROGRAMS: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    NB: tl.constexpr,
    SBE: tl.constexpr,
    SBN: tl.constexpr,
    SBK: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    M_GRP: tl.constexpr,
    N_GRP: tl.constexpr,
    M_FAST: tl.constexpr,
    N_SQUADS: tl.constexpr,
    N_TAIL: tl.constexpr,
    INT64_C: tl.constexpr,
    USE_2X128: tl.constexpr,
    MMA_LAYOUT: tl.constexpr,
    ROW_LAYOUT: tl.constexpr,
):
    # Independently scale every K=128 SQMMA partial dot in FP32 (tl.fma).
    # When N_SQUADS > 1, a 4-barrier lag-2 ring (wait on (seq+2)&3, arrive on
    # seq&3) bounds inter-squad skew < 2 < STAGES without overlapping barrier
    # epochs or stalling the K-loop.
    pid = tl.program_id(0)
    num_m = tl.load(Tasks + TILES)
    columns: tl.constexpr = tl.cdiv(N, BN)
    total = num_m * columns
    steps: tl.constexpr = K // 128
    k_idx = 0

    for task in tl.range(pid, total, PROGRAMS, num_stages=1):
        pm, pn, expert = _grouped_fp8_sqmma_decode(
            Tasks, task, num_m, N, BN, M_GRP, N_GRP, M_FAST
        )
        tme_pm0 = tl.minimum(pm, M - BM)
        sa_rows = tme_pm0 + tle.gpu.set_layout(tl.arange(0, BM), ROW_LAYOUT)
        sb_e = expert * SBE

        if BN == 128:
            sb_base = sb_e + pn * SBN
            z = tle.gpu.set_layout(tl.zeros((BM, 64), dtype=tl.float32), MMA_LAYOUT)
            acc0, acc1, prev_p1 = z, z, z
            prev_s = tle.gpu.set_layout(tl.zeros((BM,), dtype=tl.float32), ROW_LAYOUT)
            for kb in tl.range(0, steps, num_stages=1):
                seq = (k_idx + kb) & 0x7FFFFFFF
                if N_SQUADS > 1:
                    tle.gpu.barrier_wait(
                        sync_bars[(seq + 2) & 3], phaseIdx=((seq + 2) >> 2) & 1
                    )
                ready = reader.wait(seq)
                p0 = tle.gpu.wgmma(
                    ready.slot.a, ready.slot.b.subslice(0, 64, dim=0), z, trans_b=True
                )
                sa_v = tl.load(SA_T + kb * SAK_T + sa_rows)
                sb_v = tl.load(SB + sb_base + kb * SBK)
                acc1 = tl.fma(prev_p1, prev_s[:, None], acc1)
                p0 = tle.gpu.wgmma_wait(0, p0)
                prev_p1 = tle.gpu.wgmma(
                    ready.slot.a, ready.slot.b.subslice(64, 64, dim=0), z, trans_b=True
                )
                sc = sa_v * sb_v
                acc0 = tl.fma(p0, sc[:, None], acc0)
                prev_p1 = tle.gpu.wgmma_wait(0, prev_p1)
                if N_SQUADS > 1:
                    tle.gpu.barrier_arrive(sync_bars[seq & 3], phaseIdx=0)
                reader.release(seq)
                prev_s = sc
            acc1 = tl.fma(prev_p1, prev_s[:, None], acc1)
        elif BN == 192:
            n0 = pn * BN
            nb0, nb1, nb2 = n0 >> 7, (n0 + 64) >> 7, (n0 + 128) >> 7
            z = tle.gpu.set_layout(tl.zeros((BM, 64), dtype=tl.float32), MMA_LAYOUT)
            acc0, acc1, acc2 = z, z, z
            for kb in tl.range(0, steps, num_stages=1):
                seq = (k_idx + kb) & 0x7FFFFFFF
                if N_SQUADS > 1:
                    tle.gpu.barrier_wait(
                        sync_bars[(seq + 2) & 3], phaseIdx=((seq + 2) >> 2) & 1
                    )
                ready = reader.wait(seq)
                p0 = tle.gpu.wgmma(
                    ready.slot.a, ready.slot.b01.subslice(0, 64, dim=0), z, trans_b=True
                )
                sa_v = tl.load(SA_T + kb * SAK_T + sa_rows)
                sb0_v = tl.load(SB + sb_e + nb0 * SBN + kb * SBK)
                sb1_v = tl.load(SB + sb_e + nb1 * SBN + kb * SBK)
                sb2_v = tl.load(SB + sb_e + nb2 * SBN + kb * SBK)
                p0 = tle.gpu.wgmma_wait(0, p0)
                p1 = tle.gpu.wgmma(
                    ready.slot.a,
                    ready.slot.b01.subslice(64, 64, dim=0),
                    z,
                    trans_b=True,
                )
                acc0 = tl.fma(p0, (sa_v * sb0_v)[:, None], acc0)
                p1 = tle.gpu.wgmma_wait(0, p1)
                p2 = tle.gpu.wgmma(ready.slot.a, ready.slot.b2, z, trans_b=True)
                acc1 = tl.fma(p1, (sa_v * sb1_v)[:, None], acc1)
                p2 = tle.gpu.wgmma_wait(0, p2)
                if N_SQUADS > 1:
                    tle.gpu.barrier_arrive(sync_bars[seq & 3], phaseIdx=0)
                reader.release(seq)
                acc2 = tl.fma(p2, (sa_v * sb2_v)[:, None], acc2)
        elif USE_2X128:
            nb0 = pn * 2
            z = tle.gpu.set_layout(tl.zeros((BM, 128), dtype=tl.float32), MMA_LAYOUT)
            acc0, acc1 = z, z
            for kb in tl.range(0, steps, num_stages=1):
                seq = (k_idx + kb) & 0x7FFFFFFF
                if N_SQUADS > 1:
                    tle.gpu.barrier_wait(
                        sync_bars[(seq + 2) & 3], phaseIdx=((seq + 2) >> 2) & 1
                    )
                ready = reader.wait(seq)
                p0 = tle.gpu.wgmma(
                    ready.slot.a, ready.slot.b.subslice(0, 128, dim=0), z, trans_b=True
                )
                sa_v = tl.load(SA_T + kb * SAK_T + sa_rows)
                s0 = (sa_v * tl.load(SB + sb_e + nb0 * SBN + kb * SBK))[:, None]
                p0 = tle.gpu.wgmma_wait(0, p0)
                acc0 = tl.fma(p0, s0, acc0)
                p1 = tle.gpu.wgmma(
                    ready.slot.a,
                    ready.slot.b.subslice(128, 128, dim=0),
                    z,
                    trans_b=True,
                )
                if N_TAIL:
                    sb1_v = tl.load(
                        SB + sb_e + (nb0 + 1) * SBN + kb * SBK,
                        mask=(nb0 + 1) < NB,
                        other=0.0,
                    )
                else:
                    sb1_v = tl.load(SB + sb_e + (nb0 + 1) * SBN + kb * SBK)
                s1 = (sa_v * sb1_v)[:, None]
                p1 = tle.gpu.wgmma_wait(0, p1)
                if N_SQUADS > 1:
                    tle.gpu.barrier_arrive(sync_bars[seq & 3], phaseIdx=0)
                reader.release(seq)
                acc1 = tl.fma(p1, s1, acc1)
        else:
            nb0 = pn * 2
            z = tle.gpu.set_layout(tl.zeros((BM, 64), dtype=tl.float32), MMA_LAYOUT)
            acc0, acc1, acc2, acc3 = z, z, z, z
            for kb in tl.range(0, steps, num_stages=1):
                seq = (k_idx + kb) & 0x7FFFFFFF
                if N_SQUADS > 1:
                    tle.gpu.barrier_wait(
                        sync_bars[(seq + 2) & 3], phaseIdx=((seq + 2) >> 2) & 1
                    )
                ready = reader.wait(seq)
                p = tle.gpu.wgmma(
                    ready.slot.a, ready.slot.b.subslice(0, 64, dim=0), z, trans_b=True
                )
                sa_v = tl.load(SA_T + kb * SAK_T + sa_rows)
                s0 = (sa_v * tl.load(SB + sb_e + nb0 * SBN + kb * SBK))[:, None]
                p = tle.gpu.wgmma_wait(0, p)
                acc0 = tl.fma(p, s0, acc0)
                p = tle.gpu.wgmma(
                    ready.slot.a, ready.slot.b.subslice(64, 64, dim=0), z, trans_b=True
                )
                p = tle.gpu.wgmma_wait(0, p)
                acc1 = tl.fma(p, s0, acc1)
                p = tle.gpu.wgmma(
                    ready.slot.a, ready.slot.b.subslice(128, 64, dim=0), z, trans_b=True
                )
                if N_TAIL:
                    sb1_v = tl.load(
                        SB + sb_e + (nb0 + 1) * SBN + kb * SBK,
                        mask=(nb0 + 1) < NB,
                        other=0.0,
                    )
                else:
                    sb1_v = tl.load(SB + sb_e + (nb0 + 1) * SBN + kb * SBK)
                s1 = (sa_v * sb1_v)[:, None]
                p = tle.gpu.wgmma_wait(0, p)
                acc2 = tl.fma(p, s1, acc2)
                p = tle.gpu.wgmma(
                    ready.slot.a, ready.slot.b.subslice(192, 64, dim=0), z, trans_b=True
                )
                p = tle.gpu.wgmma_wait(0, p)
                if N_SQUADS > 1:
                    tle.gpu.barrier_arrive(sync_bars[seq & 3], phaseIdx=0)
                reader.release(seq)
                acc3 = tl.fma(p, s1, acc3)
        k_idx += steps

        # Re-decode task metadata here to keep live registers minimal across K.
        pm_e, pn_e, exp_e = _grouped_fp8_sqmma_decode(
            Tasks, task, num_m, N, BN, M_GRP, N_GRP, M_FAST
        )
        tme_pm_e = tl.minimum(pm_e, M - BM)
        rows_out = tme_pm_e + tle.gpu.set_layout(tl.arange(0, BM), ROW_LAYOUT)
        valid = (tl.load(Groups + rows_out) == exp_e) & (rows_out >= pm_e)
        n0_e = pn_e * BN
        sub_n: tl.constexpr = 128 if USE_2X128 else 64
        tile_rows = tle.gpu.set_layout(
            tl.broadcast_to(tl.arange(0, BM)[:, None], (BM, sub_n)), MMA_LAYOUT
        )
        tile_cols = tle.gpu.set_layout(
            tl.broadcast_to(tl.arange(0, sub_n)[None, :], (BM, sub_n)), MMA_LAYOUT
        )
        if INT64_C:
            base_c = C + (tme_pm_e + tile_rows).to(tl.int64) * N + (n0_e + tile_cols)
        else:
            base_c = C + (tme_pm_e + tile_rows) * N + (n0_e + tile_cols)
        if BN == 128:
            tl.store(
                base_c,
                acc0.to(tl.bfloat16),
                valid[:, None],
                eviction_policy="evict_first",
            )
            tl.store(
                base_c + 64,
                acc1.to(tl.bfloat16),
                valid[:, None],
                eviction_policy="evict_first",
            )
        elif BN == 192:
            tl.store(
                base_c,
                acc0.to(tl.bfloat16),
                valid[:, None],
                eviction_policy="evict_first",
            )
            tl.store(
                base_c + 64,
                acc1.to(tl.bfloat16),
                valid[:, None],
                eviction_policy="evict_first",
            )
            tl.store(
                base_c + 128,
                acc2.to(tl.bfloat16),
                valid[:, None],
                eviction_policy="evict_first",
            )
        elif USE_2X128:
            tl.store(
                base_c,
                acc0.to(tl.bfloat16),
                valid[:, None],
                eviction_policy="evict_first",
            )
            if N_TAIL:
                tl.store(
                    base_c + 128,
                    acc1.to(tl.bfloat16),
                    valid[:, None] & (n0_e + 128 < N),
                    eviction_policy="evict_first",
                )
            else:
                tl.store(
                    base_c + 128,
                    acc1.to(tl.bfloat16),
                    valid[:, None],
                    eviction_policy="evict_first",
                )
        else:
            tl.store(
                base_c,
                acc0.to(tl.bfloat16),
                valid[:, None],
                eviction_policy="evict_first",
            )
            tl.store(
                base_c + 64,
                acc1.to(tl.bfloat16),
                valid[:, None],
                eviction_policy="evict_first",
            )
            if N_TAIL:
                tl.store(
                    base_c + 128,
                    acc2.to(tl.bfloat16),
                    valid[:, None] & (n0_e + 128 < N),
                    eviction_policy="evict_first",
                )
                tl.store(
                    base_c + 192,
                    acc3.to(tl.bfloat16),
                    valid[:, None] & (n0_e + 192 < N),
                    eviction_policy="evict_first",
                )
            else:
                tl.store(
                    base_c + 128,
                    acc2.to(tl.bfloat16),
                    valid[:, None],
                    eviction_policy="evict_first",
                )
                tl.store(
                    base_c + 192,
                    acc3.to(tl.bfloat16),
                    valid[:, None],
                    eviction_policy="evict_first",
                )


@libentry()
@triton.jit(do_not_specialize=["M", "TILES", "SAK_T"])
def grouped_fp8_sqmma_kernel(
    A,
    B,
    B2,
    C,
    SA_T,
    SB,
    Groups,
    Tasks,
    M,
    TILES,
    SAK_T,
    PROGRAMS: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    NB: tl.constexpr,
    SBE: tl.constexpr,
    SBN: tl.constexpr,
    SBK: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    M_GRP: tl.constexpr,
    N_GRP: tl.constexpr,
    M_FAST: tl.constexpr,
    STAGES: tl.constexpr,
    CW: tl.constexpr,
    N_SQUADS: tl.constexpr,
    N_TAIL: tl.constexpr,
    INT64_C: tl.constexpr,
    USE_2X128: tl.constexpr,
    A_CP: tl.constexpr,
    B_CP: tl.constexpr,
    MMA_LAYOUT: tl.constexpr,
    ROW_LAYOUT: tl.constexpr,
    PW: tl.constexpr,
    W_REGS: tl.constexpr,
):
    aa = tle.gpu.alloc(
        (STAGES, BM, 128), A.dtype, scope=tle.gpu.smem, nv_mma_shared_layout=True
    )
    if BN == 192:
        b01 = tle.gpu.alloc(
            (STAGES, 128, 128), B.dtype, scope=tle.gpu.smem, nv_mma_shared_layout=True
        )
        b2 = tle.gpu.alloc(
            (STAGES, 64, 128), B2.dtype, scope=tle.gpu.smem, nv_mma_shared_layout=True
        )
        pipe = tle.pipe(capacity=STAGES, scope="cta", name="ab", a=aa, b01=b01, b2=b2)
    else:
        bb = tle.gpu.alloc(
            (STAGES, BN, 128), B.dtype, scope=tle.gpu.smem, nv_mma_shared_layout=True
        )
        pipe = tle.pipe(capacity=STAGES, scope="cta", name="ab", a=aa, b=bb)
    sync_bars = tle.gpu.alloc_barriers(
        4 if N_SQUADS > 1 else 1, arrive_count=CW, init=tle.gpu.READY
    )
    tle.gpu.warp_specialize(
        [
            (
                _grouped_fp8_sqmma_consumer,
                (
                    pipe.reader(),
                    sync_bars,
                    C,
                    SA_T,
                    SB,
                    Groups,
                    Tasks,
                    M,
                    TILES,
                    SAK_T,
                    PROGRAMS,
                    N,
                    K,
                    NB,
                    SBE,
                    SBN,
                    SBK,
                    BM,
                    BN,
                    M_GRP,
                    N_GRP,
                    M_FAST,
                    N_SQUADS,
                    N_TAIL,
                    INT64_C,
                    USE_2X128,
                    MMA_LAYOUT,
                    ROW_LAYOUT,
                ),
            ),
            (
                _grouped_fp8_sqmma_producer,
                (
                    pipe.writer(),
                    A,
                    B,
                    B2,
                    Tasks,
                    M,
                    TILES,
                    PROGRAMS,
                    N,
                    K,
                    BM,
                    BN,
                    M_GRP,
                    N_GRP,
                    M_FAST,
                    A_CP,
                    B_CP,
                ),
            ),
        ],
        worker_num_warps=[PW],
        worker_num_regs=[W_REGS],
    )


@triton.jit
def grouped_fp8_producer(
    writer,
    finish,
    A,
    B,
    Groups,
    Tasks,
    M,
    TILES,
    PROGRAMS: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    K_BLOCKS: tl.constexpr,
    GROUP_M: tl.constexpr,
    STAGES: tl.constexpr,
):
    total = tl.load(Tasks + TILES) * tl.cdiv(N, BN)
    sequence = 0
    for task in tl.range(
        tl.program_id(0), tl.maximum(total, PROGRAMS), PROGRAMS, num_stages=1
    ):
        pm, pn, expert, _ = grouped_fp8_task(Tasks, Groups, task, total, N, BN, GROUP_M)
        if K_BLOCKS == 2:
            pm = tl.minimum(pm, M - BM)
        for block in tl.range(0, K // (128 * K_BLOCKS), num_stages=1):
            slot = writer.acquire(sequence)
            if K_BLOCKS == 2:
                # Each pair shares one TME transaction per operand. Cache A for the adjacent N tile.
                tle.gpu.copy(
                    A,
                    slot.a,
                    (BM, 256),
                    (pm, block * 256),
                    cache_policy=A_CACHE_POLICY,
                )
                tle.gpu.copy(
                    B,
                    slot.b,
                    (BN, 256),
                    (expert * N + pn * BN, block * 256),
                    cache_policy=B_CACHE_POLICY,
                )
            else:
                tle.gpu.copy(A, slot.a, (BM, 128), (pm, block * 128))
                tle.gpu.copy(B, slot.b, (BN, 128), (expert * N + pn * BN, block * 128))
            writer.commit(sequence)
            sequence += 1
    if K_BLOCKS == 2:
        writer.acquire(sequence + STAGES - 1)
    tle.gpu.barrier_arrive(finish[0], phaseIdx=0)
    tle.gpu.barrier_wait(finish[0], phaseIdx=0)


@triton.jit
def grouped_fp8_consumer(
    reader,
    finish,
    reader_sync,
    C,
    SA,
    SB,
    Groups,
    Tasks,
    M,
    TILES,
    PROGRAMS: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    SAM: tl.constexpr,
    SAK: tl.constexpr,
    SBE: tl.constexpr,
    SBN: tl.constexpr,
    SBK: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    K_BLOCKS: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    total = tl.load(Tasks + TILES) * tl.cdiv(N, BN)
    sequence = 0
    for task in tl.range(
        tl.program_id(0), tl.maximum(total, PROGRAMS), PROGRAMS, num_stages=1
    ):
        pm, pn, expert, is_valid = grouped_fp8_task(
            Tasks, Groups, task, total, N, BN, GROUP_M
        )
        if K_BLOCKS == 2:
            # Keep the whole TME read inside A, including the last expert tail.
            first = tl.minimum(pm, M - BM)
        else:
            first = pm
        rows = first + tl.arange(0, BM)
        cols = pn * BN + tl.arange(0, BN)
        acc = tl.zeros((BM, BN), tl.float32)
        for block in tl.range(0, K // (128 * K_BLOCKS), num_stages=1):
            ready = reader.wait(sequence)
            if K_BLOCKS == 2:
                # Scaling is still independent for each K=128 SQMMA, with one B scale per N tile.
                for u in tl.static_range(2):
                    sub = block * 2 + u
                    partial = tle.gpu.wgmma(
                        ready.slot.a.subslice(u * 128, 128, dim=1),
                        ready.slot.b.subslice(u * 128, 128, dim=1),
                        tl.zeros((BM, BN), tl.float32),
                        trans_b=True,
                    )
                    if GROUP_M == 2:
                        # first is clamped to M - BM above. Every row of
                        # this tile has a valid scale, even at expert tails.
                        sa = tl.load(SA + rows * SAM + sub * SAK)
                    else:
                        sa = tl.load(SA + rows * SAM + sub * SAK, rows < M, 0.0)
                    sb = tl.load(SB + expert * SBE + (pn * BN // 128) * SBN + sub * SBK)
                    partial = tle.gpu.wgmma_wait(0, partial)
                    acc = tl.fma(partial, (sa * sb)[:, None], acc)
            else:
                partial = tle.gpu.wgmma(
                    ready.slot.a,
                    ready.slot.b,
                    tl.zeros((BM, BN), tl.float32),
                    trans_b=True,
                )
                partial = tle.gpu.wgmma_wait(0, partial)
                sa = tl.load(SA + rows * SAM + block * SAK, rows < M, 0)
                sb = tl.load(
                    SB + expert * SBE + (cols // 128) * SBN + block * SBK, cols < N, 0
                )
                acc += partial * sa[:, None] * sb[None, :]
            if K_BLOCKS == 2:
                # The pipe tracks every slot release. Rendezvous once per two turns
                # of the three-slot ring to limit skew without stalling each dot pair.
                if (sequence + 1) % 6 == 0:
                    tle.gpu.barrier_arrive(reader_sync[0], phaseIdx=(sequence // 6) % 2)
                    tle.gpu.barrier_wait(reader_sync[0], phaseIdx=(sequence // 6) % 2)
            reader.release(sequence)
            sequence += 1
        valid = (rows >= pm) & (tl.load(Groups + rows, rows < M, -1) == expert)
        tl.store(
            C + rows.to(tl.int64)[:, None] * N + cols[None, :],
            acc,
            (rows[:, None] < M) & valid[:, None] & (cols[None, :] < N) & is_valid,
        )
    tle.gpu.barrier_arrive(finish[0], phaseIdx=0)
    tle.gpu.barrier_wait(finish[0], phaseIdx=0)


@libentry()
@triton.jit(do_not_specialize=["M", "TILES"])
def grouped_fp8_ws_kernel(
    A,
    B,
    C,
    SA,
    SB,
    Groups,
    Tasks,
    M,
    TILES,
    PROGRAMS: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    SAM: tl.constexpr,
    SAK: tl.constexpr,
    SBE: tl.constexpr,
    SBN: tl.constexpr,
    SBK: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    K_BLOCKS: tl.constexpr,
    GROUP_M: tl.constexpr,
    STAGES: tl.constexpr,
    CW: tl.constexpr,
    PW: tl.constexpr,
):
    aa = tle.gpu.alloc(
        (STAGES, BM, 128 * K_BLOCKS),
        A.dtype,
        scope=tle.gpu.smem,
        nv_mma_shared_layout=True,
    )
    bb = tle.gpu.alloc(
        (STAGES, BN, 128 * K_BLOCKS),
        B.dtype,
        scope=tle.gpu.smem,
        nv_mma_shared_layout=True,
    )
    pipe = tle.pipe(capacity=STAGES, scope="cta", name="ab", readers=("r",), a=aa, b=bb)
    finish = tle.gpu.alloc_barriers(1, arrive_count=CW + PW, init=tle.gpu.PENDING)
    if K_BLOCKS == 2:
        reader_sync = tle.gpu.alloc_barriers(1, arrive_count=CW, init=tle.gpu.PENDING)
    else:
        reader_sync = finish
    tle.gpu.warp_specialize(
        [
            (
                grouped_fp8_consumer,
                (
                    pipe.reader("r", fields=("a", "b")),
                    finish,
                    reader_sync,
                    C,
                    SA,
                    SB,
                    Groups,
                    Tasks,
                    M,
                    TILES,
                    PROGRAMS,
                    N,
                    K,
                    SAM,
                    SAK,
                    SBE,
                    SBN,
                    SBK,
                    BM,
                    BN,
                    K_BLOCKS,
                    GROUP_M,
                ),
            ),
            (
                grouped_fp8_producer,
                (
                    pipe.writer(),
                    finish,
                    A,
                    B,
                    Groups,
                    Tasks,
                    M,
                    TILES,
                    PROGRAMS,
                    N,
                    K,
                    BM,
                    BN,
                    K_BLOCKS,
                    GROUP_M,
                    STAGES,
                ),
            ),
        ],
        worker_num_warps=[PW],
        worker_num_regs=[24],
    )


@triton.jit
def grouped_fp8_multicast_producer(
    writer,
    A,
    B,
    Groups,
    Tasks,
    Total,
    Start,
    ITERATIONS,
    PROGRAMS: tl.constexpr,
    GROUP_M: tl.constexpr,
    N: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    STAGES: tl.constexpr,
):
    total = Total
    sequence = 0
    for iteration in tl.range(0, ITERATIONS, num_stages=1):
        task = Start + iteration * PROGRAMS
        pm, pn, expert, _ = grouped_fp8_task(
            Tasks, Groups, task, total, N, 4 * BN, GROUP_M
        )
        slot = writer.acquire(sequence)
        tle.gpu.copy(A, slot.a, (BM, 128), (pm, 0))
        tle.gpu.copy(B, slot.b0, (BN, 128), (expert * N + pn * 4 * BN, 0))
        tle.gpu.copy(B, slot.b1, (BN, 128), (expert * N + pn * 4 * BN + BN, 0))
        tle.gpu.copy(
            B,
            slot.b2,
            (BN, 128),
            (expert * N + pn * 4 * BN + 2 * BN, 0),
        )
        tle.gpu.copy(
            B,
            slot.b3,
            (BN, 128),
            (expert * N + pn * 4 * BN + 3 * BN, 0),
        )
        writer.commit(sequence)
        sequence += 1
    # Keep the producer alive until every reader releases the final shared slot.
    writer.acquire(sequence + STAGES - 1)


@triton.jit
def grouped_fp8_multicast_consumer(
    reader,
    C,
    SA,
    SB,
    Groups,
    Tasks,
    M,
    Total,
    Start,
    ITERATIONS,
    PROGRAMS: tl.constexpr,
    GROUP_M: tl.constexpr,
    N: tl.constexpr,
    SAM: tl.constexpr,
    SBE: tl.constexpr,
    SBN: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    ROLE: tl.constexpr,
):
    total = Total
    sequence = 0
    for iteration in tl.range(0, ITERATIONS, num_stages=1):
        task = Start + iteration * PROGRAMS
        pm, pn, expert, is_valid = grouped_fp8_task(
            Tasks, Groups, task, total, N, 4 * BN, GROUP_M
        )
        rows = pm + tl.arange(0, BM)
        cols = pn * 4 * BN + ROLE * BN + tl.arange(0, BN)
        ready = reader.wait(sequence)
        if ROLE == 0:
            operand_b = ready.slot.b0
        elif ROLE == 1:
            operand_b = ready.slot.b1
        elif ROLE == 2:
            operand_b = ready.slot.b2
        else:
            operand_b = ready.slot.b3
        partial = tle.gpu.wgmma(
            ready.slot.a, operand_b, tl.zeros((BM, BN), tl.float32), trans_b=True
        )
        sa = tl.load(SA + rows * SAM, rows < M, 0)
        if GROUP_M != 1:
            col = (pn * 4 + ROLE) * BN
            sb = tl.load(SB + expert * SBE + (col // 128) * SBN, col < N, 0)
        else:
            sb = tl.load(SB + expert * SBE + (cols // 128) * SBN, cols < N, 0)
        partial = tle.gpu.wgmma_wait(0, partial)
        if GROUP_M != 1:
            acc = partial * (sa * sb)[:, None]
        else:
            acc = partial * sa[:, None] * sb[None, :]
        reader.release(sequence)
        sequence += 1
        valid = tl.load(Groups + rows, rows < M, -1) == expert
        tl.store(
            C + rows.to(tl.int64)[:, None] * N + cols[None, :],
            acc,
            (rows[:, None] < M) & valid[:, None] & (cols[None, :] < N) & is_valid,
        )


@libentry()
@triton.jit
def grouped_fp8_multicast_kernel(
    A,
    B,
    C,
    SA,
    SB,
    Groups,
    Tasks,
    M,
    TILES: tl.constexpr,
    PROGRAMS: tl.constexpr,
    GROUP_M: tl.constexpr,
    N: tl.constexpr,
    SAM: tl.constexpr,
    SBE: tl.constexpr,
    SBN: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    STAGES: tl.constexpr,
    CW: tl.constexpr,
    PW: tl.constexpr,
):
    aa = tle.gpu.alloc(
        (STAGES, BM, 128), A.dtype, scope=tle.gpu.smem, nv_mma_shared_layout=True
    )
    b0 = tle.gpu.alloc(
        (STAGES, BN, 128), B.dtype, scope=tle.gpu.smem, nv_mma_shared_layout=True
    )
    b1 = tle.gpu.alloc(
        (STAGES, BN, 128), B.dtype, scope=tle.gpu.smem, nv_mma_shared_layout=True
    )
    b2 = tle.gpu.alloc(
        (STAGES, BN, 128), B.dtype, scope=tle.gpu.smem, nv_mma_shared_layout=True
    )
    b3 = tle.gpu.alloc(
        (STAGES, BN, 128), B.dtype, scope=tle.gpu.smem, nv_mma_shared_layout=True
    )
    pipe = tle.pipe(
        capacity=STAGES,
        scope="cta",
        name="ab",
        readers=("r0", "r1", "r2", "r3"),
        a=aa,
        b0=b0,
        b1=b1,
        b2=b2,
        b3=b3,
    )
    # All reader partitions must use the same loop bound, including the last CTA wave.
    total = tl.load(Tasks + TILES) * tl.cdiv(N, 4 * BN)
    start = tl.program_id(0)
    iterations = tl.cdiv(total, PROGRAMS)
    consumer_args: tl.constexpr = (
        C,
        SA,
        SB,
        Groups,
        Tasks,
        M,
        total,
        start,
        iterations,
        PROGRAMS,
        GROUP_M,
        N,
        SAM,
        SBE,
        SBN,
        BM,
        BN,
    )
    producer_args: tl.constexpr = (
        A,
        B,
        Groups,
        Tasks,
        total,
        start,
        iterations,
        PROGRAMS,
        GROUP_M,
        N,
        BM,
        BN,
        STAGES,
    )
    tle.gpu.warp_specialize(
        [
            (
                grouped_fp8_multicast_consumer,
                (pipe.reader("r0", fields=("a", "b0")),) + consumer_args + (0,),
            ),
            (
                grouped_fp8_multicast_consumer,
                (pipe.reader("r1", fields=("a", "b1")),) + consumer_args + (1,),
            ),
            (
                grouped_fp8_multicast_consumer,
                (pipe.reader("r2", fields=("a", "b2")),) + consumer_args + (2,),
            ),
            (
                grouped_fp8_multicast_consumer,
                (pipe.reader("r3", fields=("a", "b3")),) + consumer_args + (3,),
            ),
            (grouped_fp8_multicast_producer, (pipe.writer(),) + producer_args),
        ],
        worker_num_warps=[CW, CW, CW, PW],
        worker_num_regs=[160, 160, 160, 24],
    )


def grouped_gemm_w8a8_fp8(
    a: torch.Tensor,
    sa: torch.Tensor,
    b: torch.Tensor,
    sb: torch.Tensor,
    out: torch.Tensor,
    m_indices: torch.Tensor,
    m_rows: torch.Tensor,
) -> None:
    """Compute block-scaled FP8 NT GEMM on exactly M packed rows.

    Rows are grouped in ascending expert order. m_rows contains E nonnegative
    counts summing to M, and m_indices gives the matching expert for each row.
    These device metadata values are caller preconditions (no host readback).
    """
    logger.debug("GEMS_MTHREADS GROUPED_GEMM_W8A8_FP8")
    if a.ndim != 2 or b.ndim != 3 or out.ndim != 2:
        raise ValueError("expected A[M,K], B[E,N,K] and out[M,N]")
    m, k = a.shape
    experts, n, bk = b.shape
    if bk != k or out.shape != (m, n) or m_indices.shape != (m,):
        raise ValueError("incompatible GEMM or routing dimensions")
    if (
        m_rows.shape != (experts,)
        or k == 0
        or k % 128
        or n == 0
        or n % 64
        or experts == 0
    ):
        raise ValueError(
            "requires m_rows[E], positive E, K divisible by 128 and N divisible by 64"
        )
    if a.dtype != torch.float8_e4m3fn or b.dtype != a.dtype:
        raise TypeError("A and B must use FP8 E4M3")
    if (
        out.dtype != torch.bfloat16
        or sa.dtype != torch.float32
        or sb.dtype != torch.float32
    ):
        raise TypeError("requires BF16 output and FP32 scales")
    if m_indices.dtype != torch.int32 or m_rows.dtype != torch.int32:
        raise TypeError("routing indices and counts must use INT32")
    if sa.shape != (m, k // 128) or sb.shape != (
        experts,
        triton.cdiv(n, 128),
        k // 128,
    ):
        raise ValueError("incompatible FP8 block-scale shapes")
    tensors = (a, b, sa, sb, out, m_indices, m_rows)
    if a.device.type != "musa" or any(t.device != a.device for t in tensors):
        raise ValueError("all tensors must be on the same MUSA device")
    if not all(t.is_contiguous() for t in (a, b, out, m_indices, m_rows)):
        raise ValueError("A, B, out and both routing tensors must be contiguous")
    if m == 0:
        return
    # Use shared A tiles when enough rows amortize warp-specialization overhead.
    is_dense = m >= experts * 64 and n % 256 == 0
    is_multicast = MULTICAST_ON and is_dense and k == 128
    if is_multicast:
        # Shorten the M tile when the last tile has few useful rows on average.
        mean_rows = triton.cdiv(m, experts)
        if 0 < mean_rows % 128 <= 32 and mean_rows >= 384:
            bm, bn, group_m = 64, 128, 16
        else:
            bm, bn, group_m = 128, 64, 1
        consumer_warps = 4
    elif is_dense and k > 128:
        bm, bn = 128, 128
    else:
        bm, bn = (64, 64) if k == 128 else (64, 256)
    k_blocks = 2 if MULTICAST_ON and is_dense and m >= bm and k % 256 == 0 else 1
    with torch_device_fn.device(a.device):
        if (
            m <= min(experts, 128 if k > 128 else 256)
            or a.data_ptr() % 16
            or b.data_ptr() % 16
        ):
            grouped_fp8_gemv[(m, triton.cdiv(n, 8 if k > 128 else 32))](
                a,
                b,
                out,
                sa,
                sb,
                m_indices,
                n,
                k,
                *sa.stride(),
                *sb.stride(),
                BN=8 if k > 128 else 32,
                BK=min(triton.next_power_of_2(k), 512),
                num_warps=4,
                num_stages=1,
            )
            return
        steps = k // 128
        nb = n // 128
        sa_span = sa.stride(0) * m + sa.stride(1) * steps
        sb_span = sb.stride(0) * experts + sb.stride(1) * nb + sb.stride(2) * steps
        sqmma_eligible = (
            LARGE_M_256_ON
            and k >= 256
            and n >= 256
            and n % 128 == 0
            and m <= 0xFFFFF
            and experts <= 2048
            and min(sa.stride()) >= 0
            and min(sb.stride()) >= 0
            and m * steps * 4 < 2**31
            and experts * n < 2**31
            and sa_span * 4 < 2**31
            and sb_span * 4 < 2**31
        )
        sqmma_bm = 0
        sqmma_bn = 256
        if sqmma_eligible:
            mean_rows = triton.cdiv(m, experts)
            if mean_rows < 64 and m >= 64:
                sqmma_bm = 64
            elif mean_rows < 200 and m >= 128:
                sqmma_bm = 128
            elif m >= 256:
                if n == 256 and k % 256 == 0 and mean_rows <= 512:
                    sqmma_bm = 0
                elif k == 256 and 0 < mean_rows % 256 <= 144 and mean_rows < 512:
                    sqmma_bm = 128
                else:
                    sqmma_bm = 256
            if sqmma_bm == 256:
                if k <= 1152 and m >= experts * 512:
                    sqmma_bn = 128
                elif n % 256 == 0:
                    sqmma_bn = 256
                elif n <= 896:
                    sqmma_bn = 128
                elif n % 192 == 0:
                    sqmma_bn = 192
                else:
                    sqmma_bn = 256
            elif sqmma_bm > 0 and n % 256 != 0:
                sqmma_bn = 128
        use_sqmma = sqmma_bm > 0
        pair_m = (
            not use_sqmma
            and k_blocks == 2
            and m >= experts * 1024
            and n == 4096
            and k == 6144
            and sa.is_contiguous()
            and sb.is_contiguous()
        )
        if use_sqmma:
            bm, bn, k_blocks = sqmma_bm, sqmma_bn, 1
        a_desc = TensorDescriptor(
            a, list(a.shape), list(a.stride()), [bm, 128 * k_blocks]
        )
        flat_b = b.view(experts * n, k)
        b_desc = TensorDescriptor(
            flat_b,
            list(flat_b.shape),
            list(flat_b.stride()),
            [128 if (use_sqmma and bn == 192) else bn, 128 * k_blocks],
        )
        tiles = min(m, triton.cdiv(m, bm) + experts - 1)
        tasks = torch.empty((tiles + 1,), dtype=torch.int32, device=a.device)
        if use_sqmma:
            need_sa_t = sa.stride(0) != 1
            if need_sa_t:
                sa_t = torch.empty((steps, m), dtype=torch.float32, device=a.device)
                bm_prep = 128
                sa_ctas = triton.cdiv(m, bm_prep)
                sak_t = m
            else:
                sa_t = sa
                bm_prep = 128
                sa_ctas = 0
                sak_t = sa.stride(1)
            _grouped_fp8_sqmma_prep[(sa_ctas + experts,)](
                m_rows,
                tasks,
                sa,
                sa_t,
                m,
                tiles,
                sa_ctas,
                E=experts,
                BM_TASK=bm,
                BLOCK_E=triton.next_power_of_2(experts),
                STEPS=steps,
                SAM=sa.stride(0),
                SAK=sa.stride(1),
                BM_PREP=bm_prep,
                BK_CHUNK=16,
                NEED_SA_T=need_sa_t,
                num_warps=4,
            )
            num_sms = torch_device_fn.get_device_properties(
                a.device
            ).multi_processor_count
            columns = triton.cdiv(n, bn)
            programs = min(num_sms, tiles * columns)
            cw = bm // 16
            n_squads = cw // 4
            stages = 4 if (bm <= 128 or bn == 128) else 3
            tiles_per_e = max(1, triton.cdiv(m, experts * bm))
            if tiles_per_e == 1:
                m_grp, n_grp, m_fast = 1, 1, True
                a_cp, b_cp = A_CACHE_POLICY, NO_CACHE_POLICY
            elif tiles_per_e <= 2 and columns <= 4:
                m_grp, n_grp, m_fast = tiles_per_e, 1, True
                a_cp, b_cp = A_CACHE_POLICY, A_CACHE_POLICY
            else:
                if tiles_per_e >= 16 and m >= 131072 and bn == 256:
                    m_grp = 16
                elif tiles_per_e >= 8:
                    m_grp = 8
                else:
                    m_grp = tiles_per_e
                n_grp = 2 if columns >= 2 else 1
                m_fast = False
                a_cp, b_cp = B_CACHE_POLICY, A_CACHE_POLICY
            use_2x128 = bm <= 128 and bn == 256
            mma_layout = MusaSqmmaEncoding(
                [3, 1], [cw, 1], [64, 128 if use_2x128 else 64, 128]
            )
            row_layout = tle.gpu.SlicedEncoding(1, mma_layout)
            b2_desc = (
                TensorDescriptor(
                    flat_b, list(flat_b.shape), list(flat_b.stride()), [64, 128]
                )
                if bn == 192
                else b_desc
            )
            grouped_fp8_sqmma_kernel[(programs,)](
                a_desc,
                b_desc,
                b2_desc,
                out,
                sa_t,
                sb,
                m_indices,
                tasks,
                m,
                tiles,
                sak_t,
                PROGRAMS=programs,
                N=n,
                K=k,
                NB=nb,
                SBE=sb.stride(0),
                SBN=sb.stride(1),
                SBK=sb.stride(2),
                BM=bm,
                BN=bn,
                M_GRP=m_grp,
                N_GRP=n_grp,
                M_FAST=m_fast,
                STAGES=stages,
                CW=cw,
                N_SQUADS=n_squads,
                N_TAIL=(n % bn != 0),
                INT64_C=(m * n * 2 >= 2**31),
                USE_2X128=use_2x128,
                A_CP=a_cp,
                B_CP=b_cp,
                MMA_LAYOUT=mma_layout,
                ROW_LAYOUT=row_layout,
                PW=PRODUCER_WARPS,
                W_REGS=24 if bm == 64 else 96,
                num_warps=cw,
                num_stages=1,
                enable_backend_opt=True,
                sqmma_descriptor_abi="native_mp31_sg16",
                tme_issue_warp=True,
                llc_options=LARGE_M_LLC_OPTIONS,
            )
            return
        grouped_fp8_tasks[(experts,)](
            m_rows,
            tasks,
            experts,
            tiles,
            bm,
            triton.next_power_of_2(experts),
            False,
            num_warps=4,
        )
        if k == 128 and not is_multicast:
            grouped_fp8_single_k_kernel[(tiles, triton.cdiv(n, bn))](
                a_desc,
                b_desc,
                out,
                sa,
                sb,
                m_indices,
                tasks,
                tiles,
                m,
                n,
                sa.stride(0),
                sb.stride(0),
                sb.stride(1),
                BM=bm,
                BN=bn,
                num_warps=4,
                num_stages=1,
            )
        else:
            num_sms = torch_device_fn.get_device_properties(
                a.device
            ).multi_processor_count
            programs = min(num_sms, tiles * triton.cdiv(n, bn))
            if is_multicast:
                grouped_fp8_multicast_kernel[(programs,)](
                    a_desc,
                    b_desc,
                    out,
                    sa,
                    sb,
                    m_indices,
                    tasks,
                    m,
                    tiles,
                    programs,
                    group_m,
                    n,
                    sa.stride(0),
                    sb.stride(0),
                    sb.stride(1),
                    BM=bm,
                    BN=bn,
                    STAGES=2,
                    CW=consumer_warps,
                    PW=PRODUCER_WARPS,
                    num_warps=consumer_warps,
                    num_stages=1,
                    enable_backend_opt=True,
                    disable_max_ilp_scheduler=True,
                    llc_options="-mtgpu-alloc-shared-memory-from-zero=1",
                )
                return
            opts = (
                dict(
                    enable_backend_opt=True,
                    llc_options="-mtgpu-alloc-shared-memory-from-zero=1",
                )
                if k_blocks == 2
                else {}
            )
            grouped_fp8_ws_kernel[(programs,)](
                a_desc,
                b_desc,
                out,
                sa,
                sb,
                m_indices,
                tasks,
                m,
                tiles,
                programs,
                n,
                k,
                *sa.stride(),
                *sb.stride(),
                BM=bm,
                BN=bn,
                STAGES=3 if k_blocks == 2 else 2,
                K_BLOCKS=k_blocks,
                GROUP_M=2 if pair_m else 1,
                CW=CONSUMER_WARPS,
                PW=PRODUCER_WARPS,
                num_warps=CONSUMER_WARPS,
                num_stages=1,
                **opts,
            )
