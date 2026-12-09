#!/usr/bin/env python3
"""Build clean-room NusaVoice paired text/segment manifests and verify zero cross-split leakage."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from nusavoice.templates import SPLIT_SPEC, generate_all_samples, verify_zero_leakage  # noqa: E402

TEST_DOMAIN_SPLITS: tuple[str, ...] = (
    "test_clean_financial_gov",
    "test_codeswitch_jaksel_tech",
    "test_noisy_telephony_umkm",
)


def pick_showcase_rows(
    all_by_split: dict[str, list[dict[str, Any]]],
    per_split: int = 4,
) -> list[dict[str, Any]]:
    """Select 12 representative test samples (4 per unseen domain test split)."""
    showcase: list[dict[str, Any]] = []
    for split_name in TEST_DOMAIN_SPLITS:
        rows = all_by_split[split_name]
        step = max(1, len(rows) // per_split)
        picked = [rows[i * step] for i in range(per_split)]
        for row in picked:
            showcase.append(
                {
                    "id": row["id"],
                    "split": row["split"],
                    "domain": row["domain"],
                    "issuer": row["issuer"],
                    "item": row["item"],
                    "speaker_id": row["speaker_id"],
                    "acoustic_profile": row["acoustic_profile"],
                    "audio_filename": f"{row['id']}.wav",
                    "ground_truth": row["transcript"],
                    "target_entities": row["target_entities"],
                    "segments": row["segments"],
                }
            )
    return showcase


def build_manifests(out_dir: Path, base_seed: int = 20261209) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any], list[dict[str, Any]]]:
    """Generate all 1,810 paired samples, verify zero cross-split leakage, and write JSONL + audit files."""
    out_dir.mkdir(parents=True, exist_ok=True)
    all_by_split = generate_all_samples(base_seed=base_seed)
    audit = verify_zero_leakage(all_by_split)
    showcase = pick_showcase_rows(all_by_split, per_split=4)

    for split_name, rows in all_by_split.items():
        jsonl_path = out_dir / f"{split_name}.jsonl"
        jsonl_path.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
            encoding="utf-8",
        )

    audit_full = {
        **audit,
        "expected_split_totals": {sp: sum(c.values()) for sp, c in SPLIT_SPEC.items()},
        "showcase_count": len(showcase),
        "synthetic_pii_only": True,
        "base_seed": base_seed,
    }
    (out_dir / "dataset_audit.json").write_text(json.dumps(audit_full, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "showcase_manifest.json").write_text(json.dumps(showcase, indent=2, ensure_ascii=False), encoding="utf-8")
    return all_by_split, audit_full, showcase


def main() -> int:
    parser = argparse.ArgumentParser(description="Build NusaVoice v1.0 clean-room dataset manifests & leakage audit")
    parser.add_argument("--out-dir", type=Path, default=Path("out_nusavoice_bench"))
    parser.add_argument("--seed", type=int, default=20261209)
    args = parser.parse_args()

    _, audit, _ = build_manifests(args.out_dir, base_seed=args.seed)
    print(f"[build_dataset] Audit passed: {json.dumps(audit, ensure_ascii=False)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
