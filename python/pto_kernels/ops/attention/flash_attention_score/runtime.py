"""Runtime helpers for the first flash_attention_score migration slice."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401


@dataclass(frozen=True)
class DenseBnsdVariant:
    batch: int = 1
    heads: int = 1
    seq_len: int = 32
    head_dim: int = 64
    seed: int = 0
    input_scale: float = 0.125
    dtype: str = "float16"
    input_layout: str = "BNSD"
    sparse_mode: int = 0
    keep_prob: float = 1.0

    def as_dict(self) -> dict[str, int | str | float]:
        return asdict(self)

    @property
    def label(self) -> str:
        return f"b{self.batch}_n{self.heads}_s{self.seq_len}_d{self.head_dim}"

    @property
    def shape_summary(self) -> dict[str, object]:
        shape = [self.batch, self.heads, self.seq_len, self.head_dim]
        return {
            "query": shape,
            "key": shape,
            "value": shape,
            "scores": [self.batch, self.heads, self.seq_len, self.seq_len],
            "output": shape,
        }


VARIANT = DenseBnsdVariant()
# VARIANTS = (
#     DenseBnsdVariant(batch=1, heads=1, seq_len=32, head_dim=64, seed=0),
#     DenseBnsdVariant(batch=1, heads=1, seq_len=64, head_dim=64, seed=1),
#     DenseBnsdVariant(batch=1, heads=1, seq_len=32, head_dim=128, seed=2),
# )
VARIANTS = (
    DenseBnsdVariant(batch=1, heads=16, seq_len=8192, head_dim=512, seed=0),
)


def _device_for(device_index: int) -> str:
    return f"npu:{device_index}"


def _scale(variant: DenseBnsdVariant) -> float:
    return 1.0 / math.sqrt(variant.head_dim)


def _reference_cpu(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    variant: DenseBnsdVariant,
) -> torch.Tensor:
    return F.scaled_dot_product_attention(
        query.float(),
        key.float(),
        value.float(),
        dropout_p=0.0,
        is_causal=False,
        scale=_scale(variant),
    ).to(torch.float16).float()


def _use_npu_reference(variant: DenseBnsdVariant) -> bool:
    # Large attention problems make the eager CPU SDPA reference path
    # impractically expensive in memory/time for benchmark bring-up.
    score_elements = variant.batch * variant.heads * variant.seq_len * variant.seq_len
    return score_elements > 4_194_304


def _pto_stream_count(variant: DenseBnsdVariant) -> int:
    if variant.heads >= 4 and variant.seq_len >= 8192:
        return 4
    return 1


def make_dense_bnsd_inputs(
    variant: DenseBnsdVariant = VARIANT,
    *,
    device_index: int = 0,
) -> dict[str, object]:
    device = _device_for(device_index)
    torch.npu.set_device(device)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(variant.seed)

    shape = (variant.batch, variant.heads, variant.seq_len, variant.head_dim)
    query_cpu = torch.randn(shape, generator=generator, dtype=torch.float32).mul(variant.input_scale).to(torch.float16)
    key_cpu = torch.randn(shape, generator=generator, dtype=torch.float32).mul(variant.input_scale).to(torch.float16)
    value_cpu = torch.randn(shape, generator=generator, dtype=torch.float32).mul(variant.input_scale).to(torch.float16)

    inputs = {
        "device": device,
        "variant": variant.as_dict(),
        "shape_summary": variant.shape_summary,
        "query": query_cpu.npu(),
        "query_pto": query_cpu.mul(_scale(variant)).to(torch.float16).npu(),
        "key": key_cpu.npu(),
        "value": value_cpu.npu(),
        "key_t": key_cpu.transpose(-1, -2).contiguous().npu(),
        "pto_stream_count": _pto_stream_count(variant),
        "scores_pto": torch.empty(
            (_pto_stream_count(variant), variant.seq_len, variant.seq_len), dtype=torch.float16
        ).npu(),
        "output_pto": torch.empty(shape, dtype=torch.float16).npu(),
    }
    if inputs["pto_stream_count"] > 1:
        inputs["pto_streams"] = [torch.npu.Stream(device=inputs["output_pto"].device) for _ in range(inputs["pto_stream_count"])]
        inputs["pto_stream_ptrs"] = [stream.npu_stream for stream in inputs["pto_streams"]]
    inputs["pto_head_views"] = [
        (
            inputs["output_pto"][batch_idx, head_idx],
            inputs["query_pto"][batch_idx, head_idx],
            inputs["key_t"][batch_idx, head_idx],
            inputs["value"][batch_idx, head_idx],
        )
        for batch_idx in range(variant.batch)
        for head_idx in range(variant.heads)
    ]
    if _use_npu_reference(variant):
        inputs["reference"] = run_torch_npu_flash_attention_score(inputs)[0].float().cpu()
    else:
        inputs["reference"] = _reference_cpu(query_cpu, key_cpu, value_cpu, variant)
    return inputs


def run_torch_npu_flash_attention_score(inputs: dict[str, object]):
    variant = inputs["variant"]
    return torch_npu.npu_fusion_attention_v2(
        inputs["query"],
        inputs["key"],
        inputs["value"],
        variant["heads"],
        variant["input_layout"],
        scale=_scale(DenseBnsdVariant(**variant)),
        keep_prob=variant["keep_prob"],
        pre_tokens=2147483647,
        next_tokens=2147483647,
        sparse_mode=variant["sparse_mode"],
    )


def run_pto_flash_attention_score_variant(wrapper, inputs: dict[str, object]) -> torch.Tensor:
    variant = DenseBnsdVariant(**inputs["variant"])
    output = inputs["output_pto"]
    scores = inputs["scores_pto"]
    query = inputs["query_pto"]
    key_t = inputs["key_t"]
    value = inputs["value"]
    stream_count = int(inputs.get("pto_stream_count", 1))
    head_views = inputs["pto_head_views"]

    if stream_count > 1:
        streams = inputs["pto_streams"]
        stream_ptrs = inputs["pto_stream_ptrs"]
        heads_per_stream = (variant.heads + stream_count - 1) // stream_count
        for flat_head_idx, (out_view, query_view, key_t_view, value_view) in enumerate(head_views):
            stream_idx = min((flat_head_idx % variant.heads) // heads_per_stream, stream_count - 1)
            stream = streams[stream_idx]
            wrapper(
                out_view,
                scores[stream_idx],
                query_view,
                key_t_view,
                value_view,
                stream_ptr=stream_ptrs[stream_idx],
            )
        return inputs["output_pto"]

    for out_view, query_view, key_t_view, value_view in head_views:
        wrapper(
            out_view,
            scores[0],
            query_view,
            key_t_view,
            value_view,
        )
    return inputs["output_pto"]
