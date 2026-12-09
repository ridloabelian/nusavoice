"""NusaVoice v1.0 — Indonesian ASR, Code-Switch & Currency/Tax ITN package."""

from __future__ import annotations

from nusavoice.metrics import (
    aggregate_scored_samples,
    cer,
    evaluate_suite_records,
    formatted_tokens,
    levenshtein_distance,
    normalize_text,
    score_entity_itn,
    score_sample,
    wer,
)
from nusavoice.templates import (
    SPLIT_SPEC,
    format_idr,
    generate_all_samples,
    int_to_id_words,
    verify_zero_leakage,
)

__version__ = "1.0.0"

__all__ = [
    "SPLIT_SPEC",
    "__version__",
    "aggregate_scored_samples",
    "cer",
    "evaluate_suite_records",
    "format_idr",
    "formatted_tokens",
    "generate_all_samples",
    "int_to_id_words",
    "levenshtein_distance",
    "normalize_text",
    "score_entity_itn",
    "score_sample",
    "verify_zero_leakage",
    "wer",
]
