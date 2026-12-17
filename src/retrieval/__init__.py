"""HGM semantic retrieval: query existing characters by semantic categories."""

from .catalog import ExistingCatalogSource, character_id_to_symbol
from .evaluation import evaluate_queries, evaluate_query
from .index import (
    IndexNotFoundError,
    InvalidIndexError,
    RetrievalIndex,
    StaleIndexError,
    load_index,
    save_index,
)
from .index_builder import build_index
from .models import (
    Candidate,
    CandidateRecord,
    CandidateSource,
    IDSVariant,
    SemanticScorer,
)
from .query import CATEGORY_INDEX, CategoryQuery
from .retriever import RetrievalResult, rank_indices, score_query, search
from .scoring import HeteroIDSSemanticScorer, aggregate_mean_logits, sigmoid

__all__ = [
    "CATEGORY_INDEX",
    "Candidate",
    "CandidateRecord",
    "CandidateSource",
    "CategoryQuery",
    "ExistingCatalogSource",
    "HeteroIDSSemanticScorer",
    "IDSVariant",
    "IndexNotFoundError",
    "InvalidIndexError",
    "RetrievalIndex",
    "RetrievalResult",
    "SemanticScorer",
    "StaleIndexError",
    "aggregate_mean_logits",
    "build_index",
    "character_id_to_symbol",
    "evaluate_queries",
    "evaluate_query",
    "load_index",
    "rank_indices",
    "save_index",
    "score_query",
    "search",
    "sigmoid",
]
