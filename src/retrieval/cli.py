"""Command line interface for HGM semantic retrieval.

Examples:
    python -m src.retrieval.cli build-index
    python -m src.retrieval.cli query "water, nature, movement" --top-k 10
    python -m src.retrieval.cli evaluate
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from src.predictor import DEFAULT_IDS_PATH, DEFAULT_MODEL_PATH, Predictor

from .catalog import ExistingCatalogSource
from .evaluation import evaluate_queries
from .fingerprints import checkpoint_fingerprint, resolve_path
from .index import (
    IndexNotFoundError,
    InvalidIndexError,
    RetrievalIndex,
    StaleIndexError,
    load_index,
)
from .index_builder import build_index
from .models import Candidate
from .query import CategoryQuery
from .retriever import search
from .scoring import HeteroIDSSemanticScorer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INDEX_DIR = PROJECT_ROOT / "output" / "semantic_retrieval" / "index"
DEFAULT_DATA_DIR = PROJECT_ROOT / "output" / "semantic_dataset"
DEFAULT_METADATA_PATH = PROJECT_ROOT / "output" / "graph_dataset" / "metadata.json"
DEFAULT_VOCAB_PATH = PROJECT_ROOT / "output" / "graph_dataset" / "vocab.json"
DEFAULT_EVALUATION_PATH = PROJECT_ROOT / "output" / "semantic_retrieval" / "evaluation.json"


def _configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8")
            except Exception:
                pass


def _progress_printer():
    def progress(done: int, total: int) -> None:
        if done == total or done % 1024 == 0:
            print(f"  scored graphs: {done:,}/{total:,}", flush=True)

    return progress


def _build_command(args: argparse.Namespace) -> RetrievalIndex:
    index_dir = resolve_path(args.index_dir)
    checkpoint = resolve_path(args.checkpoint)

    if not getattr(args, "force", False) and (index_dir / "manifest.json").exists():
        try:
            existing = load_index(index_dir, checkpoint_path=checkpoint, verify=True)
            print(
                f"Index already exists and is valid: {index_dir} "
                f"({existing.candidate_count:,} candidates). Use --force to rebuild."
            )
            return existing
        except (IndexNotFoundError, StaleIndexError, InvalidIndexError) as exc:
            print(f"Existing index is not usable: {exc}")
            print("Rebuilding the semantic index...")

    if not checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

    load_started = time.perf_counter()
    predictor = Predictor(
        model_path=checkpoint,
        vocab_path=resolve_path(args.vocab),
        ids_path=DEFAULT_IDS_PATH,
    )
    source = ExistingCatalogSource(
        data_dir=resolve_path(args.data_dir),
        metadata_path=resolve_path(args.metadata),
        vocab_path=resolve_path(args.vocab),
    )
    candidates = source.load()
    load_seconds = time.perf_counter() - load_started

    print(f"Checkpoint: {checkpoint}")
    print(f"Device: {predictor.device}")
    print(f"Catalog candidates: {len(candidates):,}")
    print(f"Catalog graphs: {sum(candidate.graph_count for candidate in candidates):,}")
    print(f"Catalog load time: {load_seconds:.2f} s")
    print("Scoring all candidates once...")

    scorer = HeteroIDSSemanticScorer(
        model=predictor.model,
        device=predictor.device,
        batch_size=getattr(args, "batch_size", 64),
    )
    checkpoint_info = checkpoint_fingerprint(checkpoint)

    build_started = time.perf_counter()
    result = build_index(
        candidates=candidates,
        scorer=scorer,
        source=source,
        checkpoint=checkpoint_info,
        output_dir=index_dir,
        progress=_progress_printer(),
    )
    total_seconds = time.perf_counter() - build_started

    print()
    print("Index built successfully.")
    print(f"  candidates: {result['manifest']['num_candidates']:,}")
    print(f"  graphs: {result['manifest']['num_graphs']:,}")
    print(f"  scoring time: {result['score_seconds']:.2f} s")
    print(f"  total build time (score + save + verify): {total_seconds:.2f} s")
    print(f"  index size: {result['index_bytes'] / (1024 * 1024):.2f} MiB")
    print(f"  index directory: {index_dir}")
    print(f"  checkpoint sha256: {checkpoint_info['sha256']}")
    return result["index"]


def _ensure_index(args: argparse.Namespace) -> RetrievalIndex:
    index_dir = resolve_path(args.index_dir)
    checkpoint = resolve_path(args.checkpoint)

    try:
        return load_index(index_dir, checkpoint_path=checkpoint, verify=True)
    except IndexNotFoundError as exc:
        if getattr(args, "no_build", False):
            raise
        print(f"{exc}")
        print("Building the index because it is missing...")
        return _build_command(args)
    except StaleIndexError as exc:
        if getattr(args, "rebuild", False):
            print(f"{exc}")
            print("Rebuilding the stale index...")
            return _build_command(args)
        raise
    except InvalidIndexError as exc:
        if getattr(args, "rebuild", False):
            print(f"{exc}")
            print("Rebuilding the invalid index...")
            return _build_command(args)
        raise


def _format_text_results(
    index: RetrievalIndex,
    query: CategoryQuery,
    results,
    show_all: bool,
) -> None:
    print(f"Query: {query.text}")
    print("Ranking score: mean predicted probability over requested categories (S_positive)")
    print(f"Candidates in index: {index.candidate_count:,}")
    print(f"Checkpoint sha256: {index.checkpoint_sha256[:16]}...")
    print()

    if not results:
        print("No candidates found.")
        return

    for position, result in enumerate(results, start=1):
        record = result.record
        print(f"{position}. {record.symbol}  ({record.character_id})")
        print(f"   Match score: {result.match_score:.6f}")
        print("   Requested category probabilities:")
        for category, probability in result.requested_probabilities.items():
            print(f"     {category}: {probability:.6f}")
        print(f"   IDS variants: {record.graph_count}")
        for variant in record.ids_variants:
            print(f"     - {variant.graph_id}: {variant.expression}")
        if show_all:
            print("   Full 20-category distribution:")
            for category, probability in result.full_probabilities.items():
                print(f"     {category}: {probability:.6f}")
        print()

    print(
        f"Showing {len(results)} candidate(s). "
        "Only existing catalog characters are returned; no generated IDS are produced."
    )
    if not show_all:
        print("Use --show-all to print the full 20-category distribution.")


def _query_command(args: argparse.Namespace) -> int:
    index = _ensure_index(args)
    query = CategoryQuery.parse(args.query)

    started = time.perf_counter()
    results = search(index, query, top_k=args.top_k)
    elapsed_ms = (time.perf_counter() - started) * 1000.0

    if args.json:
        payload = {
            "query": query.text,
            "ranking": index.manifest.get("ranking"),
            "index": {
                "candidate_count": index.candidate_count,
                "checkpoint_sha256": index.checkpoint_sha256,
                "query_elapsed_ms": round(elapsed_ms, 3),
            },
            "results": [result.to_dict() for result in results],
        }
        if args.output:
            output_path = resolve_path(args.output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with output_path.open("w", encoding="utf-8") as file:
                json.dump(payload, file, ensure_ascii=False, indent=2)
            print(f"JSON results saved to: {output_path}", file=sys.stderr)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    _format_text_results(index, query, results, show_all=args.show_all)
    print(f"Query time: {elapsed_ms:.2f} ms")
    return 0


def _evaluate_command(args: argparse.Namespace) -> int:
    index = _ensure_index(args)
    query_texts = args.queries or [
        "water",
        "water, nature",
        "water, nature, movement",
    ]
    queries = [CategoryQuery.parse(text) for text in query_texts]

    result = evaluate_queries(index, queries, split=args.split, k=args.k)

    print(f"Retrieval quality diagnostics (split={args.split}, K={args.k})")
    print("Relevance uses automatic pseudo-labels; this is not an expert gold standard.")
    print()
    print(f"{'Query':<32} {'P@K':>8} {'R@K':>8} {'NDCG@K':>8} {'Relevant':>9}")
    print("-" * 72)
    for query_result in result["queries"]:
        precision = query_result["precision_at_k"]
        recall = query_result["recall_at_k"]
        ndcg = query_result["ndcg_at_k"]
        print(
            f"{query_result['query']:<32} "
            f"{precision if precision is not None else float('nan'):>8.4f} "
            f"{recall if recall is not None else float('nan'):>8.4f} "
            f"{ndcg if ndcg is not None else float('nan'):>8.4f} "
            f"{query_result['total_relevant']:>9}"
        )

    output_path = resolve_path(args.output or DEFAULT_EVALUATION_PATH)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2)
    print()
    print(f"Evaluation saved to: {output_path}")
    return 0


def _add_build_paths(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--metadata", default=str(DEFAULT_METADATA_PATH))
    parser.add_argument("--vocab", default=str(DEFAULT_VOCAB_PATH))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.retrieval.cli",
        description="Semantic retrieval over existing HGM characters.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    build = subparsers.add_parser("build-index", help="Build and persist the semantic index.")
    build.add_argument("--index-dir", default=str(DEFAULT_INDEX_DIR))
    build.add_argument("--checkpoint", default=str(DEFAULT_MODEL_PATH))
    build.add_argument("--batch-size", type=int, default=64)
    build.add_argument("--force", action="store_true", help="Rebuild even if a valid index exists.")
    _add_build_paths(build)
    build.set_defaults(func=lambda args: (_build_command(args), 0)[1])

    query = subparsers.add_parser("query", help="Rank existing characters for a category query.")
    query.add_argument("query", help='Comma-separated categories, e.g. "water, nature".')
    query.add_argument("--index-dir", default=str(DEFAULT_INDEX_DIR))
    query.add_argument("--checkpoint", default=str(DEFAULT_MODEL_PATH))
    query.add_argument("--top-k", type=int, default=10)
    query.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    query.add_argument("--output", default=None, help="Write the JSON payload to this path (requires --json).")
    query.add_argument("--show-all", action="store_true", help="Print all 20 category probabilities.")
    query.add_argument("--rebuild", action="store_true", help="Rebuild if the index is stale.")
    query.add_argument("--no-build", action="store_true", help="Fail instead of building a missing index.")
    _add_build_paths(query)
    query.set_defaults(func=_query_command)

    evaluate = subparsers.add_parser("evaluate", help="Compute pseudo-label retrieval diagnostics.")
    evaluate.add_argument("--index-dir", default=str(DEFAULT_INDEX_DIR))
    evaluate.add_argument("--checkpoint", default=str(DEFAULT_MODEL_PATH))
    evaluate.add_argument("--queries", nargs="+", default=None)
    evaluate.add_argument("--split", default="test", choices=["all", "train", "val", "test"])
    evaluate.add_argument("--k", type=int, default=10)
    evaluate.add_argument("--output", default=None)
    evaluate.add_argument("--rebuild", action="store_true")
    evaluate.add_argument("--no-build", action="store_true")
    _add_build_paths(evaluate)
    evaluate.set_defaults(func=_evaluate_command)

    return parser


def main(argv: list[str] | None = None) -> int:
    _configure_stdio()
    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "k", None) is not None and args.k <= 0:
        parser.error("--k must be positive")
    if getattr(args, "top_k", None) is not None and args.top_k <= 0:
        parser.error("--top-k must be positive")
    if args.command == "query" and args.output and not args.json:
        parser.error("--output requires --json for the query command")

    try:
        return int(args.func(args))
    except (ValueError, StaleIndexError, InvalidIndexError, IndexNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
