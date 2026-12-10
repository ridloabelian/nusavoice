"""Pure-Python ASR evaluation metrics (WER, CER, text normalization, and ITN entity scorer)."""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Sequence


def normalize_text(text: str) -> str:
    """Normalize Indonesian/English ASR text for lexical WER/CER comparison."""
    s = unicodedata.normalize("NFKC", text or "").lower().strip()
    # Separate currency prefix from digits ("rp250.000" / "rp. 250.000" -> "rp 250.000")
    s = re.sub(r"\brp\.?\s*(?=\d)", "rp ", s)
    # Strip Indonesian thousand-group dots ("250.000" -> "250000", "1.450.000" -> "1450000")
    s = re.sub(r"(?<=\d)\.(?=\d{3}(?:\D|$))", "", s)
    # Replace remaining punctuation/symbols with whitespace
    s = re.sub(r"[^\w\s]", " ", s)
    return " ".join(s.split())


def formatted_tokens(text: str) -> list[str]:
    """Tokenize text preserving casing, punctuation, currency ITN, and acronyms."""
    s = unicodedata.normalize("NFKC", text or "").strip()
    s = re.sub(r"\s+", " ", s)
    return s.split(" ") if s else []


def levenshtein_distance(seq_a: Sequence[Any], seq_b: Sequence[Any]) -> int:
    """Compute exact Levenshtein edit distance in O(min(N, M)) space."""
    n, m = len(seq_a), len(seq_b)
    if n == 0:
        return m
    if m == 0:
        return n
    if n < m:
        seq_a, seq_b = seq_b, seq_a
        n, m = m, n

    prev = list(range(m + 1))
    curr = [0] * (m + 1)
    for i in range(1, n + 1):
        curr[0] = i
        a_i = seq_a[i - 1]
        for j in range(1, m + 1):
            cost = 0 if a_i == seq_b[j - 1] else 1
            curr[j] = min(
                prev[j] + 1,
                curr[j - 1] + 1,
                prev[j - 1] + cost,
            )
        prev, curr = curr, prev
    return prev[m]


def wer(ref: str, hyp: str, *, normalize: bool = True) -> float:
    """Compute Word Error Rate between reference and hypothesis strings."""
    ref_toks = normalize_text(ref).split() if normalize else formatted_tokens(ref)
    hyp_toks = normalize_text(hyp).split() if normalize else formatted_tokens(hyp)
    if not ref_toks:
        return 0.0 if not hyp_toks else 1.0
    return levenshtein_distance(ref_toks, hyp_toks) / len(ref_toks)


def cer(ref: str, hyp: str, *, normalize: bool = True) -> float:
    """Compute Character Error Rate between reference and hypothesis strings."""
    ref_s = normalize_text(ref) if normalize else " ".join(formatted_tokens(ref))
    hyp_s = normalize_text(hyp) if normalize else " ".join(formatted_tokens(hyp))
    if not ref_s:
        return 0.0 if not hyp_s else 1.0
    return levenshtein_distance(ref_s, hyp_s) / len(ref_s)


def score_entity_itn(
    hyp_text: str,
    target_entities: Sequence[str] | None,
) -> tuple[int, int, list[str], list[str]]:
    """Check exact ITN/acronym presence with alphanumeric boundary guards."""
    if not target_entities:
        return 0, 0, [], []

    cleaned_hyp = " ".join(unicodedata.normalize("NFKC", hyp_text or "").split())
    matched: list[str] = []
    missed: list[str] = []
    for raw_ent in target_entities:
        ent = " ".join(unicodedata.normalize("NFKC", raw_ent).split())
        if not ent:
            continue
        pat = (
            r"(?<![A-Za-z0-9])"
            + r"\s+".join(re.escape(part) for part in ent.split())
            + r"(?![A-Za-z0-9])"
        )
        if re.search(pat, cleaned_hyp):
            matched.append(ent)
        else:
            missed.append(ent)
    return len(matched), len(matched) + len(missed), matched, missed


def score_sample(
    ref_text: str,
    hyp_text: str,
    target_entities: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compute full per-utterance ASR + ITN metrics and raw corpus-aggregation counts."""
    ref_norm = normalize_text(ref_text)
    hyp_norm = normalize_text(hyp_text)
    ref_norm_toks = ref_norm.split()
    hyp_norm_toks = hyp_norm.split()
    norm_w_edits = levenshtein_distance(ref_norm_toks, hyp_norm_toks)
    norm_w_len = len(ref_norm_toks)

    norm_c_edits = levenshtein_distance(ref_norm, hyp_norm)
    norm_c_len = len(ref_norm)

    ref_fmt_toks = formatted_tokens(ref_text)
    hyp_fmt_toks = formatted_tokens(hyp_text)
    fmt_w_edits = levenshtein_distance(ref_fmt_toks, hyp_fmt_toks)
    fmt_w_len = len(ref_fmt_toks)

    ent_matched, ent_total, matched_list, missed_list = score_entity_itn(hyp_text, target_entities)

    return {
        "norm_wer": round(norm_w_edits / norm_w_len if norm_w_len else (0.0 if not hyp_norm_toks else 1.0), 4),
        "norm_cer": round(norm_c_edits / norm_c_len if norm_c_len else (0.0 if not hyp_norm else 1.0), 4),
        "formatted_wer": round(fmt_w_edits / fmt_w_len if fmt_w_len else (0.0 if not hyp_fmt_toks else 1.0), 4),
        "entity_itn_recall": round(ent_matched / ent_total, 4) if ent_total > 0 else None,
        "matched_entities": matched_list,
        "missed_entities": missed_list,
        "counts": {
            "norm_w_edits": norm_w_edits,
            "norm_w_len": norm_w_len,
            "norm_c_edits": norm_c_edits,
            "norm_c_len": norm_c_len,
            "fmt_w_edits": fmt_w_edits,
            "fmt_w_len": fmt_w_len,
            "ent_matched": ent_matched,
            "ent_total": ent_total,
        },
    }


def aggregate_scored_samples(samples: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Micro-average corpus WER, CER, formatted WER, and entity ITN recall."""
    if not samples:
        return {
            "count": 0,
            "norm_wer": 0.0,
            "norm_cer": 0.0,
            "formatted_wer": 0.0,
            "entity_itn_recall": None,
        }

    nw_e = sum(s["counts"]["norm_w_edits"] for s in samples)
    nw_l = sum(s["counts"]["norm_w_len"] for s in samples)
    nc_e = sum(s["counts"]["norm_c_edits"] for s in samples)
    nc_l = sum(s["counts"]["norm_c_len"] for s in samples)
    fw_e = sum(s["counts"]["fmt_w_edits"] for s in samples)
    fw_l = sum(s["counts"]["fmt_w_len"] for s in samples)
    ent_m = sum(s["counts"]["ent_matched"] for s in samples)
    ent_t = sum(s["counts"]["ent_total"] for s in samples)

    return {
        "count": len(samples),
        "norm_wer": round(nw_e / max(1, nw_l), 4),
        "norm_cer": round(nc_e / max(1, nc_l), 4),
        "formatted_wer": round(fw_e / max(1, fw_l), 4),
        "entity_itn_recall": round(ent_m / ent_t, 4) if ent_t > 0 else None,
    }


def evaluate_suite_records(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Score records containing `split`, `ref`, `hyp`, and optional `target_entities`."""
    scored_by_split: dict[str, list[dict[str, Any]]] = {}
    all_scored: list[dict[str, Any]] = []
    domain_scored: list[dict[str, Any]] = []

    for rec in records:
        sc = score_sample(rec["ref"], rec["hyp"], rec.get("target_entities"))
        split = str(rec["split"])
        scored_by_split.setdefault(split, []).append(sc)
        all_scored.append(sc)
        if sc["counts"]["ent_total"] > 0:
            domain_scored.append(sc)

    return {
        "overall": aggregate_scored_samples(all_scored),
        "overall_domain": aggregate_scored_samples(domain_scored),
        "per_split": {sp: aggregate_scored_samples(items) for sp, items in scored_by_split.items()},
    }
