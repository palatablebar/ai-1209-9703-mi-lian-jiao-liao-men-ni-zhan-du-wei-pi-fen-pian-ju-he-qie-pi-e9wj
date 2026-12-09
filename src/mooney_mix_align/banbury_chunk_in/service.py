"""Telemetry validation, canonical ordering, and micro-batch chunking."""

import math
from typing import Any, Sequence

from .contracts import BanburySample, ChunkManifest, InvalidTelemetryError, MicroChunk


def _coerce_float(value: Any, field_name: str, allow_nan: bool = True) -> float:
    if value is None:
        if allow_nan:
            return float("nan")
        raise InvalidTelemetryError(f"Field '{field_name}' must not be None")
    if isinstance(value, bool):
        raise InvalidTelemetryError(f"Field '{field_name}' must be numeric, got bool")
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise InvalidTelemetryError(f"Field '{field_name}' is not numeric: {value!r}") from exc
    if not allow_nan and not math.isfinite(num):
        raise InvalidTelemetryError(f"Field '{field_name}' must be finite, got {num}")
    return num


def _require_text(raw: dict[str, Any], key: str, default: str | None = None) -> str:
    val = raw.get(key, default)
    if not isinstance(val, str) or not val.strip():
        raise InvalidTelemetryError(f"Field '{key}' must be a non-empty string")
    return val.strip()


def parse_sample(raw: dict[str, Any] | BanburySample, default_seq: int = 0) -> BanburySample:
    if isinstance(raw, BanburySample):
        return raw
    if not isinstance(raw, dict):
        raise InvalidTelemetryError("Sample record must be a mapping or BanburySample")
    batch_id = _require_text(raw, "batch_id")
    shard_id = _require_text(raw, "shard_id", "shard-0")
    rubber_grade = _require_text(raw, "rubber_grade", "NR-SMR20")
    event_ts = _coerce_float(raw.get("event_ts", 0.0), "event_ts", allow_nan=False)
    window_end_ts = _coerce_float(raw.get("window_end_ts", event_ts), "window_end_ts", allow_nan=False)
    if event_ts < 0.0 or window_end_ts < 0.0:
        raise InvalidTelemetryError("Timestamps must be non-negative")
    rotor_torque_nm = _coerce_float(raw.get("rotor_torque_nm"), "rotor_torque_nm")
    chamber_temp_c = _coerce_float(raw.get("chamber_temp_c"), "chamber_temp_c")
    mooney_ml = _coerce_float(raw.get("mooney_ml"), "mooney_ml")
    scorch_t5_min = _coerce_float(raw.get("scorch_t5_min", 12.0), "scorch_t5_min")
    policy_version = int(raw.get("policy_version", 1))
    if policy_version < 1:
        raise InvalidTelemetryError(f"policy_version must be >= 1, got {policy_version}")
    is_padding = bool(raw.get("is_padding", False))
    sample_seq = int(raw.get("sample_seq", default_seq))
    return BanburySample(
        batch_id=batch_id,
        shard_id=shard_id,
        rubber_grade=rubber_grade,
        event_ts=event_ts,
        window_end_ts=window_end_ts,
        rotor_torque_nm=rotor_torque_nm,
        chamber_temp_c=chamber_temp_c,
        mooney_ml=mooney_ml,
        scorch_t5_min=scorch_t5_min,
        policy_version=policy_version,
        is_padding=is_padding,
        sample_seq=sample_seq,
    )


def ingest_batch(records: Sequence[dict[str, Any] | BanburySample]) -> list[BanburySample]:
    if not records:
        return []
    return [parse_sample(rec, default_seq=idx) for idx, rec in enumerate(records)]


def canonical_sort(samples: Sequence[BanburySample]) -> list[BanburySample]:
    return sorted(
        samples,
        key=lambda s: (s.event_ts, s.shard_id, s.batch_id, s.sample_seq, s.rubber_grade),
    )


def group_by_shard(samples: Sequence[BanburySample]) -> dict[str, list[BanburySample]]:
    grouped: dict[str, list[BanburySample]] = {}
    for sample in samples:
        grouped.setdefault(sample.shard_id, []).append(sample)
    return {k: grouped[k] for k in sorted(grouped)}


def split_micro_chunks(
    samples: Sequence[BanburySample],
    chunk_size: int = 32,
    cutoff_ts: float | None = None,
    by_shard: bool = False,
) -> list[MicroChunk]:
    if chunk_size < 1:
        raise InvalidTelemetryError(f"chunk_size must be >= 1, got {chunk_size}")
    if not samples:
        return []
    buckets: list[tuple[str, list[BanburySample]]] = []
    if by_shard:
        for shard_id, items in group_by_shard(samples).items():
            buckets.append((shard_id, items))
    else:
        buckets.append(("all", list(samples)))

    chunks: list[MicroChunk] = []
    for bucket_key, items in buckets:
        for offset in range(0, len(items), chunk_size):
            slice_items = tuple(items[offset : offset + chunk_size])
            head = slice_items[0]
            eff_cutoff = cutoff_ts if cutoff_ts is not None else max(s.window_end_ts for s in slice_items)
            chunk_id = f"{head.batch_id}:{bucket_key}:{len(chunks)}"
            chunks.append(
                MicroChunk(
                    chunk_id=chunk_id,
                    batch_id=head.batch_id,
                    shard_id=head.shard_id if by_shard else bucket_key,
                    policy_version=head.policy_version,
                    cutoff_ts=eff_cutoff,
                    samples=slice_items,
                )
            )
    return chunks


def summarize_chunks(chunks: Sequence[MicroChunk]) -> ChunkManifest:
    if not chunks:
        return ChunkManifest(0, 0, 0, (), 0.0, 0.0)
    all_samples = [s for ch in chunks for s in ch.samples]
    shards = tuple(sorted({s.shard_id for s in all_samples}))
    padding = sum(1 for s in all_samples if s.is_padding)
    times = [s.event_ts for s in all_samples]
    return ChunkManifest(
        total_samples=len(all_samples),
        chunk_count=len(chunks),
        padding_count=padding,
        shard_ids=shards,
        min_event_ts=min(times),
        max_event_ts=max(times),
    )
