"""Data contracts for Banbury mixer telemetry and micro-batch chunks."""

from dataclasses import dataclass


class InvalidTelemetryError(ValueError):
    """Raised when an incoming Banbury cycle record fails structural validation."""


@dataclass(frozen=True, slots=True)
class BanburySample:
    batch_id: str
    shard_id: str
    rubber_grade: str
    event_ts: float
    window_end_ts: float
    rotor_torque_nm: float
    chamber_temp_c: float
    mooney_ml: float
    scorch_t5_min: float
    policy_version: int = 1
    is_padding: bool = False
    sample_seq: int = 0


@dataclass(frozen=True, slots=True)
class MicroChunk:
    chunk_id: str
    batch_id: str
    shard_id: str
    policy_version: int
    cutoff_ts: float
    samples: tuple[BanburySample, ...]


@dataclass(frozen=True, slots=True)
class ChunkManifest:
    total_samples: int
    chunk_count: int
    padding_count: int
    shard_ids: tuple[str, ...]
    min_event_ts: float
    max_event_ts: float
