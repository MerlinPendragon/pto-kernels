"""Heuristic PTO ISA cost estimator for the staged flash_attention_score kernel.

This module is intentionally lightweight: it does not import PTODSL or the
benchmark harness. Instead it mirrors the current staged pipeline shape and
uses cycle constants from `pto-isa`'s cost model plus a small amount of
empirical calibration from the published costmodel testcases.

The goal is not exact runtime prediction. The goal is to rank candidate tile
configurations before spending remote benchmark cycles on them.
"""

from __future__ import annotations

from dataclasses import dataclass
import itertools
import math


FP16_BYTES = 2
FP32_BYTES = 4

# A2/A3 vector startup / throughput constants from:
# include/pto/costmodel/pto_isa_costmodel.hpp
VEC_BINARY_STARTUP = 14.0
VEC_BINARY_RPT = 2.0
VEC_SCALAR_RPT = 1.0
VEC_REDUCE_STARTUP = 13.0
VEC_EXP_RPT = 4.0

# Data transfer bandwidths (bytes/cycle) from the same header.
BW_GM_VEC = 128.0
BW_GM_MAT = 256.0
BW_MAT_LEFT = 256.0
BW_MAT_RIGHT = 128.0
BW_ACC_MAT = 128.0

# Cube-side model used by CubeInstPredictCycle for fp16 matmul:
# startup once + repeats * per_repeat, where baskK = 32 / sizeof(fp16) = 16.
CUBE_STARTUP = 14.0
CUBE_RPT = 1.0
CUBE_K_REPEAT = 16


def ceil_div(num: int, den: int) -> int:
    return (num + den - 1) // den


def fp16_vec_repeats(elements: int) -> int:
    # The published costmodel tests imply fp16 vector repeat granularity of 128 elements.
    return ceil_div(elements, 128)


def vector_binary_cycles(elements: int) -> float:
    return VEC_BINARY_STARTUP + fp16_vec_repeats(elements) * VEC_BINARY_RPT


def vector_scalar_cycles(elements: int) -> float:
    return VEC_BINARY_STARTUP + fp16_vec_repeats(elements) * VEC_SCALAR_RPT


def vector_exp_cycles(elements: int) -> float:
    return VEC_REDUCE_STARTUP + fp16_vec_repeats(elements) * VEC_EXP_RPT


def row_reduce_cycles(rows: int, cols: int) -> float:
    """Empirical fit for fp16 TROWMAX/TROWSUM.

    The published tests give:
    - fp16 64x128 -> 13 cycles
    - fp16 16x256 -> 32 cycles

    That suggests row-reduce stays cheap until rows are small and columns span
    more than one 128-element repeat. This heuristic intentionally keeps the
    op inexpensive relative to row-expand and exp while preserving that shape trend.
    """

    repeats_per_row = fp16_vec_repeats(cols)
    return VEC_REDUCE_STARTUP + max(0, repeats_per_row - 1) * rows * 1.2


def row_expand_cycles(rows: int, cols: int) -> float:
    """Empirical fit for fp16 TROWEXPAND.

    The published tests give:
    - fp16 64x64 -> 526 cycles
    - fp16 16x256 -> 142 cycles

    A simple per-row fit of `rows * (7 + repeats_per_row)` tracks both closely
    enough for ranking candidate attention configs.
    """

    repeats_per_row = fp16_vec_repeats(cols)
    return rows * (7.0 + repeats_per_row)


def gm_to_vec_cycles(bytes_moved: int) -> float:
    return bytes_moved / BW_GM_VEC


def gm_to_mat_cycles(bytes_moved: int) -> float:
    return bytes_moved / BW_GM_MAT


def mat_to_left_cycles(bytes_moved: int) -> float:
    return bytes_moved / BW_MAT_LEFT


def mat_to_right_cycles(bytes_moved: int) -> float:
    return bytes_moved / BW_MAT_RIGHT


def acc_store_cycles(bytes_moved: int) -> float:
    return bytes_moved / BW_ACC_MAT


def launch_block_dim(total_tiles: int, requested: int) -> int:
    if total_tiles >= 20:
        return max(1, min(total_tiles, max(requested, 20)))
    return max(1, min(total_tiles, requested))


def launch_qk_block_dim(total_tiles: int, requested: int, seq_len: int) -> int:
    if seq_len >= 8192 and total_tiles >= 16:
        return max(1, min(total_tiles, 16))
    return launch_block_dim(total_tiles, requested)


def launch_row_block_dim(total_rows: int, requested: int) -> int:
    if total_rows >= 20:
        return max(1, min(total_rows, max(requested, 20)))
    return max(1, min(total_rows, requested))


def cube_matmul_cycles(m: int, n: int, k: int) -> float:
    repeats = ceil_div(m, 16) * ceil_div(n, 16) * ceil_div(k, CUBE_K_REPEAT)
    return CUBE_STARTUP + repeats * CUBE_RPT


@dataclass(frozen=True)
class AttentionCostConfig:
    seq_len: int
    head_dim: int
    qk_base_m: int
    qk_base_n: int
    qk_base_k: int
    qk_block_dim: int
    pv_base_m: int
    pv_base_n: int
    pv_base_k: int
    pv_block_dim: int
    softmax_block_dim: int
    row_batch: int = 2

    @property
    def qk_tiles(self) -> int:
        return (self.seq_len // self.qk_base_m) * (self.seq_len // self.qk_base_n)

    @property
    def qk_iters(self) -> int:
        return self.head_dim // self.qk_base_k

    @property
    def pv_tiles(self) -> int:
        return (self.seq_len // self.pv_base_m) * (self.head_dim // self.pv_base_n)

    @property
    def pv_iters(self) -> int:
        return self.seq_len // self.pv_base_k

    @property
    def softmax_chunks(self) -> int:
        return self.seq_len // self.row_batch

    @property
    def effective_qk_blocks(self) -> int:
        return launch_qk_block_dim(self.qk_tiles, self.qk_block_dim, self.seq_len)

    @property
    def effective_pv_blocks(self) -> int:
        return launch_block_dim(self.pv_tiles, self.pv_block_dim)

    @property
    def effective_softmax_blocks(self) -> int:
        return launch_row_block_dim(self.seq_len, self.softmax_block_dim)


@dataclass(frozen=True)
class AttentionCostBreakdown:
    qk_cycles: float
    softmax_cycles: float
    pv_cycles: float

    @property
    def total_cycles(self) -> float:
        return self.qk_cycles + self.softmax_cycles + self.pv_cycles


@dataclass(frozen=True)
class RankedCandidate:
    config: AttentionCostConfig
    breakdown: AttentionCostBreakdown


def estimate_qk_cycles(config: AttentionCostConfig) -> float:
    q_bytes = config.qk_base_m * config.qk_base_k * FP16_BYTES
    kt_bytes = config.qk_base_k * config.qk_base_n * FP16_BYTES
    out_bytes = config.qk_base_m * config.qk_base_n * FP16_BYTES

    per_iter_transfer = (
        gm_to_mat_cycles(q_bytes)
        + gm_to_mat_cycles(kt_bytes)
        + mat_to_left_cycles(q_bytes)
        + mat_to_right_cycles(kt_bytes)
    )
    per_iter_cube = cube_matmul_cycles(config.qk_base_m, config.qk_base_n, config.qk_base_k)
    per_tile = config.qk_iters * (per_iter_transfer + per_iter_cube) + acc_store_cycles(out_bytes)
    return (config.qk_tiles * per_tile) / config.effective_qk_blocks


def estimate_softmax_cycles(config: AttentionCostConfig) -> float:
    elements = config.row_batch * config.seq_len
    row_bytes = elements * FP16_BYTES

    per_chunk = (
        gm_to_vec_cycles(row_bytes)
        + row_reduce_cycles(config.row_batch, config.seq_len)
        + row_expand_cycles(config.row_batch, config.seq_len)
        + vector_binary_cycles(elements)   # sub
        + vector_exp_cycles(elements)      # exp
        + row_reduce_cycles(config.row_batch, config.seq_len)
        + row_expand_cycles(config.row_batch, config.seq_len)
        + vector_binary_cycles(elements)   # div
        + gm_to_vec_cycles(row_bytes)
    )
    return (config.softmax_chunks * per_chunk) / config.effective_softmax_blocks


def estimate_pv_cycles(config: AttentionCostConfig) -> float:
    p_bytes = config.pv_base_m * config.pv_base_k * FP16_BYTES
    v_bytes = config.pv_base_k * config.pv_base_n * FP16_BYTES
    out_bytes = config.pv_base_m * config.pv_base_n * FP16_BYTES

    per_iter_transfer = (
        gm_to_mat_cycles(p_bytes)
        + gm_to_mat_cycles(v_bytes)
        + mat_to_left_cycles(p_bytes)
        + mat_to_right_cycles(v_bytes)
    )
    per_iter_cube = cube_matmul_cycles(config.pv_base_m, config.pv_base_n, config.pv_base_k)
    per_tile = config.pv_iters * (per_iter_transfer + per_iter_cube) + acc_store_cycles(out_bytes)
    return (config.pv_tiles * per_tile) / config.effective_pv_blocks


def estimate_attention_cycles(config: AttentionCostConfig) -> AttentionCostBreakdown:
    return AttentionCostBreakdown(
        qk_cycles=estimate_qk_cycles(config),
        softmax_cycles=estimate_softmax_cycles(config),
        pv_cycles=estimate_pv_cycles(config),
    )


def current_large_config() -> AttentionCostConfig:
    return AttentionCostConfig(
        seq_len=8192,
        head_dim=512,
        qk_base_m=64,
        qk_base_n=64,
        qk_base_k=64,
        qk_block_dim=8,
        pv_base_m=64,
        pv_base_n=128,
        pv_base_k=64,
        pv_block_dim=8,
        softmax_block_dim=8,
        row_batch=2,
    )


def candidate_configs(seq_len: int = 8192, head_dim: int = 512) -> list[AttentionCostConfig]:
    qk_base_ms = (32, 64)
    qk_base_ns = (32, 64)
    qk_base_ks = (32, 64)
    qk_block_dims = (8, 16, 20)
    pv_base_ms = (32, 64)
    pv_base_ns = (64, 128)
    pv_base_ks = (32, 64)
    pv_block_dims = (8, 16, 20)
    softmax_block_dims = (8, 16, 20)
    row_batches = (1, 2)

    configs: list[AttentionCostConfig] = []
    for values in itertools.product(
        qk_base_ms,
        qk_base_ns,
        qk_base_ks,
        qk_block_dims,
        pv_base_ms,
        pv_base_ns,
        pv_base_ks,
        pv_block_dims,
        softmax_block_dims,
        row_batches,
    ):
        config = AttentionCostConfig(
            seq_len=seq_len,
            head_dim=head_dim,
            qk_base_m=values[0],
            qk_base_n=values[1],
            qk_base_k=values[2],
            qk_block_dim=values[3],
            pv_base_m=values[4],
            pv_base_n=values[5],
            pv_base_k=values[6],
            pv_block_dim=values[7],
            softmax_block_dim=values[8],
            row_batch=values[9],
        )
        if not is_valid_config(config):
            continue
        configs.append(config)
    return configs


def is_valid_config(config: AttentionCostConfig) -> bool:
    return (
        config.seq_len % config.qk_base_m == 0
        and config.seq_len % config.qk_base_n == 0
        and config.head_dim % config.qk_base_k == 0
        and config.seq_len % config.pv_base_m == 0
        and config.head_dim % config.pv_base_n == 0
        and config.seq_len % config.pv_base_k == 0
        and config.seq_len % config.row_batch == 0
    )


def rank_candidates(seq_len: int = 8192, head_dim: int = 512) -> list[RankedCandidate]:
    deduped: dict[tuple[int, ...], RankedCandidate] = {}
    for config in candidate_configs(seq_len=seq_len, head_dim=head_dim):
        key = (
            config.qk_base_m,
            config.qk_base_n,
            config.qk_base_k,
            config.effective_qk_blocks,
            config.pv_base_m,
            config.pv_base_n,
            config.pv_base_k,
            config.effective_pv_blocks,
            config.row_batch,
            config.effective_softmax_blocks,
        )
        deduped.setdefault(key, RankedCandidate(config=config, breakdown=estimate_attention_cycles(config)))
    ranked = list(deduped.values())
    ranked.sort(key=lambda item: item.breakdown.total_cycles)
    return ranked


def summarize_candidate(candidate: RankedCandidate) -> str:
    config = candidate.config
    breakdown = candidate.breakdown
    return (
        f"total={breakdown.total_cycles:,.0f} "
        f"qk={breakdown.qk_cycles:,.0f} "
        f"softmax={breakdown.softmax_cycles:,.0f} "
        f"pv={breakdown.pv_cycles:,.0f} "
        f"| qk=({config.qk_base_m}x{config.qk_base_n}x{config.qk_base_k},b{config.qk_block_dim}->e{config.effective_qk_blocks}) "
        f"pv=({config.pv_base_m}x{config.pv_base_n}x{config.pv_base_k},b{config.pv_block_dim}->e{config.effective_pv_blocks}) "
        f"softmax=(rows={config.row_batch},b{config.softmax_block_dim}->e{config.effective_softmax_blocks})"
    )


def main() -> None:
    current = RankedCandidate(
        config=current_large_config(),
        breakdown=estimate_attention_cycles(current_large_config()),
    )
    ranked = rank_candidates()
    print("Current large-shape config:")
    print(summarize_candidate(current))
    print()
    print("Top cost-model candidates:")
    for candidate in ranked[:10]:
        print(summarize_candidate(candidate))


if __name__ == "__main__":
    main()
