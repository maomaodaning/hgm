"""Unit tests for the isolated HGM semantic retrieval package."""

from __future__ import annotations

import json
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Data

from src.model import CATEGORIES
from src.retrieval import (
    Candidate,
    CandidateRecord,
    CategoryQuery,
    HeteroIDSSemanticScorer,
    IDSVariant,
    IndexNotFoundError,
    InvalidIndexError,
    RetrievalIndex,
    StaleIndexError,
    aggregate_mean_logits,
    character_id_to_symbol,
    load_index,
)
from src.retrieval.evaluation import ndcg_at_k, precision_at_k, recall_at_k
from src.retrieval.fingerprints import checkpoint_fingerprint, file_fingerprint
from src.retrieval.index import RANKING_NAME, save_index
from src.retrieval.query import CATEGORY_INDEX
from src.retrieval.retriever import score_query, search
from src.retrieval.scoring import sigmoid


def make_record(character_id: str, symbol: str, split: str = "test", variants: int = 1) -> CandidateRecord:
    return CandidateRecord(
        character_id=character_id,
        symbol=symbol,
        split=split,
        ids_variants=tuple(
            IDSVariant(
                graph_id=f"{character_id}#alt{index + 1}",
                expression=symbol,
                raw_ids=symbol,
                alternative_index=index,
            )
            for index in range(variants)
        ),
    )


class RetrievalIndexFixture(unittest.TestCase):
    def setUp(self) -> None:
        self._temp = tempfile.TemporaryDirectory()
        self.root = Path(self._temp.name)
        self.checkpoint = self.root / "checkpoint.pt"
        self.checkpoint.write_bytes(b"fake-checkpoint-v1")
        self.dataset = self.root / "train.pt"
        self.dataset.write_bytes(b"fake-dataset-v1")
        self.index_dir = self.root / "index"
        self.records = [
            make_record("U+6C34", "水"),
            make_record("U+6728", "木", variants=2),
            make_record("U+706B", "火"),
        ]
        self.probabilities = np.asarray(
            [
                [0.90, 0.20, 0.10] + [0.0] * 17,
                [0.30, 0.80, 0.10] + [0.0] * 17,
                [0.20, 0.10, 0.90] + [0.0] * 17,
            ],
            dtype=np.float32,
        )
        self.labels = np.zeros_like(self.probabilities, dtype=np.uint8)
        self.labels[0, 0] = 1
        self.labels[1, 1] = 1
        self.labels[2, 0] = 1
        self.labels[2, 1] = 1
        self.manifest = {
            "index_version": 1,
            "categories": list(CATEGORIES),
            "ranking": {"name": RANKING_NAME, "description": "test"},
            "source": {
                "type": "test_source",
                "fingerprint": {
                    "files": {"train": file_fingerprint(self.dataset)}
                },
            },
            "checkpoint": checkpoint_fingerprint(self.checkpoint),
            "num_candidates": len(self.records),
            "candidates": [record.to_dict() for record in self.records],
        }
        save_index(self.index_dir, self.manifest, self.probabilities, self.labels)

    def tearDown(self) -> None:
        self._temp.cleanup()

    def load(self) -> RetrievalIndex:
        return load_index(self.index_dir, checkpoint_path=self.checkpoint, verify=True)


class QueryParsingTests(unittest.TestCase):
    def test_case_normalization_and_deduplication(self) -> None:
        query = CategoryQuery.parse(" Water, nature,water , MOVEMENT ")
        self.assertEqual(query.categories, ("water", "nature", "movement"))
        self.assertEqual(query.text, "water, nature, movement")

    def test_empty_query_rejected(self) -> None:
        for value in ("", "   ", ",,,"):
            with self.assertRaises(ValueError):
                CategoryQuery.parse(value)

    def test_unknown_category_rejected(self) -> None:
        with self.assertRaises(ValueError) as context:
            CategoryQuery.parse("water, lava")
        message = str(context.exception)
        self.assertIn("lava", message)
        self.assertIn("Valid categories", message)

    def test_categories_follow_project_order(self) -> None:
        expected = [
            "nature", "water", "fire", "plant", "animal", "human",
            "body_part", "action", "emotion", "tool", "building",
            "abstract", "time", "space", "color", "sound",
            "speech", "movement", "state", "other",
        ]
        self.assertEqual(list(CATEGORIES), expected)
        self.assertEqual(list(CATEGORY_INDEX), expected)
        query = CategoryQuery.parse("movement, water")
        self.assertEqual(query.indices, (CATEGORY_INDEX["movement"], CATEGORY_INDEX["water"]))


class AggregationTests(unittest.TestCase):
    def test_mean_logits_aggregation(self) -> None:
        merged = aggregate_mean_logits(
            [np.asarray([1.0, 2.0]), np.asarray([3.0, 4.0])]
        )
        np.testing.assert_allclose(merged, np.asarray([2.0, 3.0]))

    def test_mean_logits_then_sigmoid_scorer(self) -> None:
        class FakeModel(torch.nn.Module):
            def forward(self, batch):
                return batch.logits.view(batch.num_graphs, 20)

        first = np.zeros(20, dtype=np.float32)
        first[1] = 2.0
        second = np.zeros(20, dtype=np.float32)
        second[1] = 4.0
        graphs = [
            Data(x=torch.zeros(1, 1), logits=torch.tensor(first)),
            Data(x=torch.zeros(1, 1), logits=torch.tensor(second)),
        ]
        candidate = Candidate(
            character_id="U+6C34",
            symbol="水",
            split="test",
            graphs=graphs,
            ids_variants=(
                IDSVariant("U+6C34#alt1", "水", "水", 0),
                IDSVariant("U+6C34#alt2", "水", "水", 1),
            ),
        )
        scorer = HeteroIDSSemanticScorer(FakeModel(), "cpu", batch_size=1)
        probabilities = scorer.score([candidate])
        expected = sigmoid(np.asarray([0.0, 3.0] + [0.0] * 18, dtype=np.float64))
        np.testing.assert_allclose(probabilities[0], expected.astype(np.float32), rtol=1e-6)


class RankingTests(RetrievalIndexFixture):
    def test_score_uses_mean_requested_probability(self) -> None:
        query = CategoryQuery.parse("water, nature")
        scores = score_query(self.probabilities.astype(np.float64), query)
        np.testing.assert_allclose(scores, [0.55, 0.55, 0.15])

    def test_results_sorted_unique_and_scored(self) -> None:
        index = self.load()
        query = CategoryQuery.parse("water, nature")
        results = search(index, query, top_k=10)
        self.assertEqual(len(results), 3)
        self.assertEqual(
            [result.record.character_id for result in results],
            ["U+6728", "U+6C34", "U+706B"],
        )
        scores = [result.match_score for result in results]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertEqual(len({result.record.character_id for result in results}), 3)
        for result in results:
            self.assertEqual(set(result.requested_probabilities), {"water", "nature"})
            self.assertEqual(tuple(result.full_probabilities), tuple(CATEGORIES))

    def test_top_k_returns_only_available(self) -> None:
        index = self.load()
        results = search(index, CategoryQuery.parse("water"), top_k=10)
        self.assertEqual(len(results), 3)
        self.assertEqual(len(search(index, CategoryQuery.parse("water"), top_k=1)), 1)

    def test_invalid_top_k_rejected(self) -> None:
        index = self.load()
        with self.assertRaises(ValueError):
            search(index, CategoryQuery.parse("water"), top_k=0)

    def test_duplicate_candidates_rejected(self) -> None:
        with self.assertRaises(InvalidIndexError):
            RetrievalIndex(
                manifest={"has_labels": True},
                records=[make_record("U+6C34", "水"), make_record("U+6C34", "水")],
                probabilities=np.zeros((2, 20), dtype=np.float32),
                labels=np.zeros((2, 20), dtype=np.uint8),
            )


class IndexLifecycleTests(RetrievalIndexFixture):
    def test_index_reuse_does_not_rewrite_files(self) -> None:
        first = self.load()
        manifest_path = self.index_dir / "manifest.json"
        arrays_path = self.index_dir / "semantic_index.npz"
        before = (manifest_path.stat().st_mtime_ns, arrays_path.stat().st_mtime_ns)
        time.sleep(0.01)
        second = self.load()
        after = (manifest_path.stat().st_mtime_ns, arrays_path.stat().st_mtime_ns)
        self.assertEqual(before, after)
        self.assertEqual(first.candidate_count, second.candidate_count)
        self.assertEqual(second.candidate_count, 3)

    def test_stale_checkpoint_detected(self) -> None:
        self.load()
        with self.checkpoint.open("ab") as file:
            file.write(b"new-weights")
        with self.assertRaises(StaleIndexError):
            self.load()

    def test_stale_dataset_detected(self) -> None:
        self.load()
        with self.dataset.open("ab") as file:
            file.write(b"changed")
        with self.assertRaises(StaleIndexError):
            self.load()

    def test_missing_index_detected(self) -> None:
        with self.assertRaises(IndexNotFoundError):
            load_index(self.root / "missing", checkpoint_path=self.checkpoint)

    def test_wrong_category_order_rejected(self) -> None:
        manifest_path = self.index_dir / "manifest.json"
        with manifest_path.open("r", encoding="utf-8") as file:
            manifest = json.load(file)
        manifest["categories"] = list(reversed(manifest["categories"]))
        with manifest_path.open("w", encoding="utf-8") as file:
            json.dump(manifest, file)
        with self.assertRaises(InvalidIndexError):
            self.load()

    def test_checkpoint_switch_uses_content_hash(self) -> None:
        self.load()
        other = self.root / "other_checkpoint.pt"
        other.write_bytes(b"fake-checkpoint-v1")
        # Same content is accepted even under a different path.
        load_index(self.index_dir, checkpoint_path=other, verify=True)

    def test_character_id_to_symbol(self) -> None:
        self.assertEqual(character_id_to_symbol("U+6C34"), "水")
        with self.assertRaises(ValueError):
            character_id_to_symbol("not-a-character-id")


class EvaluationMetricTests(unittest.TestCase):
    def test_precision_recall_at_k(self) -> None:
        relevant = [1, 0, 1, 0, 0]
        self.assertAlmostEqual(precision_at_k(relevant, 2), 0.5)
        self.assertAlmostEqual(recall_at_k(relevant, 2, 2), 0.5)
        self.assertIsNone(recall_at_k(relevant, 0, 2))

    def test_ndcg_at_k(self) -> None:
        value = ndcg_at_k([1.0, 0.0, 1.0], 3)
        self.assertIsNotNone(value)
        self.assertAlmostEqual(value, 0.919720789, places=6)

    def test_ndcg_zero_relevance(self) -> None:
        self.assertIsNone(ndcg_at_k([0.0, 0.0], 2))


if __name__ == "__main__":
    unittest.main()
