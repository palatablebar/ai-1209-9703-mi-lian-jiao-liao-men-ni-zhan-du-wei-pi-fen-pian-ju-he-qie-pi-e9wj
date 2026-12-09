"""Unit tests for banbury_chunk_in."""

import math
import unittest

from mooney_mix_align.banbury_chunk_in import (
    InvalidTelemetryError,
    canonical_sort,
    group_by_shard,
    ingest_batch,
    parse_sample,
    split_micro_chunks,
    summarize_chunks,
)


class TestBanburyChunkIn(unittest.TestCase):
    def _rec(self, seq: int = 0, shard: str = "s1", ts: float = 10.0, pad: bool = False) -> dict:
        return {
            "batch_id": "b-100",
            "shard_id": shard,
            "rubber_grade": "NR-SMR20",
            "event_ts": ts,
            "window_end_ts": 50.0,
            "rotor_torque_nm": 132.5,
            "chamber_temp_c": 112.0,
            "mooney_ml": 63.1,
            "scorch_t5_min": 11.5,
            "policy_version": 1,
            "is_padding": pad,
            "sample_seq": seq,
        }

    def test_parse_sample_accepts_none_as_nan(self) -> None:
        rec = self._rec()
        rec["rotor_torque_nm"] = None
        sample = parse_sample(rec)
        self.assertTrue(math.isnan(sample.rotor_torque_nm))
        self.assertEqual(sample.batch_id, "b-100")

    def test_parse_sample_rejects_empty_batch_and_negative_ts(self) -> None:
        bad_id = self._rec()
        bad_id["batch_id"] = "  "
        with self.assertRaises(InvalidTelemetryError):
            parse_sample(bad_id)

        bad_ts = self._rec(ts=-1.0)
        with self.assertRaises(InvalidTelemetryError):
            parse_sample(bad_ts)

    def test_parse_sample_rejects_bool_metric(self) -> None:
        bad_bool = self._rec()
        bad_bool["mooney_ml"] = True
        with self.assertRaises(InvalidTelemetryError):
            parse_sample(bad_bool)

    def test_canonical_sort_is_deterministic_on_ties(self) -> None:
        raw = [
            self._rec(seq=2, shard="s2", ts=10.0),
            self._rec(seq=1, shard="s1", ts=10.0),
            self._rec(seq=0, shard="s1", ts=10.0),
            self._rec(seq=3, shard="s1", ts=5.0),
        ]
        ordered = canonical_sort(ingest_batch(raw))
        self.assertEqual([s.sample_seq for s in ordered], [3, 0, 1, 2])

    def test_split_micro_chunks_by_shard_and_size(self) -> None:
        raw = [
            self._rec(seq=0, shard="s2", ts=1.0),
            self._rec(seq=1, shard="s1", ts=2.0),
            self._rec(seq=2, shard="s1", ts=3.0),
            self._rec(seq=3, shard="s2", ts=4.0, pad=True),
        ]
        samples = ingest_batch(raw)
        grouped = group_by_shard(samples)
        self.assertEqual(list(grouped.keys()), ["s1", "s2"])
        chunks = split_micro_chunks(samples, chunk_size=1, by_shard=True)
        self.assertEqual(len(chunks), 4)
        summary = summarize_chunks(chunks)
        self.assertEqual(summary.padding_count, 1)
        self.assertEqual(summary.shard_ids, ("s1", "s2"))

    def test_split_micro_chunks_rejects_invalid_chunk_size(self) -> None:
        samples = ingest_batch([self._rec()])
        with self.assertRaises(InvalidTelemetryError):
            split_micro_chunks(samples, chunk_size=0)


if __name__ == "__main__":
    unittest.main()
