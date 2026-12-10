"""Deterministic offline tests for NusaVoice v1.0 metrics, DSP, Whisper log-mel, and zero-leakage suite."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import nusavoice
from nusavoice.audio_dsp import (
    N_FRAMES,
    N_MELS,
    SAMPLE_RATE,
    SPEAKER_PROFILES,
    crossfade_segments,
    decode_wav_bytes,
    encode_wav_bytes,
    peak_normalize,
    rms_normalize_segment,
    slaney_mel_filters,
    trim_silence,
    whisper_log_mel,
)


def test_package_exports_and_version() -> None:
    assert nusavoice.__version__ == "1.0.0"
    for sym in ("wer", "cer", "normalize_text", "generate_all_samples", "verify_zero_leakage"):
        assert sym in nusavoice.__all__


def test_normalize_text_and_metrics() -> None:
    assert nusavoice.normalize_text("Bayar Rp250.000 & Rp. 1.450.000 sekarang!") == "bayar rp 250000 rp 1450000 sekarang"
    assert nusavoice.formatted_tokens("  PT   Nusa\tRp 125.000  ") == ["PT", "Nusa", "Rp", "125.000"]
    assert nusavoice.levenshtein_distance(["a", "b", "c"], ["a", "x", "c", "d"]) == 2
    assert nusavoice.wer("Tagihan PPN Rp250.000", "tagihan ppn rp 250.000") == 0.0
    assert nusavoice.cer("PPh 21", "PPh 21") == 0.0


def test_itn_entity_scoring_and_suite_aggregation() -> None:
    matched, total, m_list, miss_list = nusavoice.score_entity_itn(
        "Pembayaran PPN 11% sebesar Rp 250.000 via QRIS selesai",
        ["PPN 11%", "Rp 250.000", "NPWP"],
    )
    assert matched == 2 and total == 3
    assert m_list == ["PPN 11%", "Rp 250.000"]
    assert miss_list == ["NPWP"]

    # Boundary guard: avoid matching "10" inside "100"
    m_guard, _, _, _ = nusavoice.score_entity_itn("total 100 unit", ["10"])
    assert m_guard == 0

    summary = nusavoice.evaluate_suite_records(
        [
            {
                "split": "test_clean_financial_gov",
                "ref": "Tagihan Rp 250.000 lunas",
                "hyp": "Tagihan Rp 250.000 lunas",
                "target_entities": ["Rp 250.000"],
            },
            {
                "split": "test_real_human_fleurs",
                "ref": "Selamat pagi Indonesia",
                "hyp": "Selamat pagi Indonesia",
                "target_entities": [],
            },
        ]
    )
    assert summary["overall"]["count"] == 2
    assert summary["overall"]["norm_wer"] == 0.0
    assert summary["overall_domain"]["count"] == 1
    assert summary["overall_domain"]["entity_itn_recall"] == 1.0


def test_indonesian_number_verbalization_and_currency() -> None:
    assert nusavoice.int_to_id_words(0) == "nol"
    assert nusavoice.int_to_id_words(11) == "sebelas"
    assert nusavoice.int_to_id_words(115) == "seratus lima belas"
    assert nusavoice.int_to_id_words(1_250_000) == "satu juta dua ratus lima puluh ribu"
    assert nusavoice.format_idr(1_250_000) == (
        "Rp1.250.000",
        "satu juta dua ratus lima puluh ribu rupiah",
    )
    with pytest.raises(ValueError):
        nusavoice.int_to_id_words(-1)
    with pytest.raises(ValueError):
        nusavoice.int_to_id_words(1_000_000_000)


def test_generate_all_samples_zero_leakage() -> None:
    splits = nusavoice.generate_all_samples(base_seed=42)
    audit = nusavoice.verify_zero_leakage(splits)
    assert audit["total_samples"] == 1810
    assert audit["cross_split_issuer_overlap_count"] == 0
    assert audit["cross_split_item_overlap_count"] == 0
    assert audit["cross_split_transcript_overlap_count"] == 0
    assert audit["train_test_speaker_overlap_count"] == 0

    # Verify self-match ITN recall is 100% including multi-word entities like "PPh 21" / "PPh 23"
    pph_rows = [r for r in splits["train"] if any(" " in e for e in r["target_entities"])]
    assert pph_rows
    for row in pph_rows[:10]:
        sc = nusavoice.score_sample(row["transcript"], row["transcript"], row["target_entities"])
        assert sc["entity_itn_recall"] == 1.0
        assert sc["missed_entities"] == []


def test_audio_dsp_roundtrip_and_whisper_log_mel() -> None:
    assert len(SPEAKER_PROFILES) == 20
    t = np.linspace(0.0, 0.5, SAMPLE_RATE // 2, endpoint=False, dtype=np.float32)
    tone = 0.4 * np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32)

    normed = peak_normalize(tone, target_peak=0.92)
    assert np.isclose(float(np.max(np.abs(normed))), 0.92, atol=1e-4)

    rms_normed = rms_normalize_segment(tone, target_rms=0.12)
    assert rms_normed.dtype == np.float32

    padded = np.concatenate([np.zeros(2000, dtype=np.float32), tone, np.zeros(2000, dtype=np.float32)])
    trimmed = trim_silence(padded, sr=SAMPLE_RATE)
    assert trimmed.size < padded.size

    xfaded = crossfade_segments([tone, tone], sr=SAMPLE_RATE, crossfade_ms=20)
    assert xfaded.size < tone.size * 2

    wav_bytes = encode_wav_bytes(normed, sr=SAMPLE_RATE)
    decoded, sr = decode_wav_bytes(wav_bytes)
    assert sr == SAMPLE_RATE
    assert decoded.shape == normed.shape
    assert np.allclose(decoded, normed, atol=1e-3)

    mel_fb = slaney_mel_filters()
    assert mel_fb.shape == (201, N_MELS)

    sample_wav = Path(__file__).resolve().parents[1] / "space_playground" / "samples" / "nv_tcfg_0000.wav"
    audio, wav_sr = decode_wav_bytes(sample_wav.read_bytes())
    mel = whisper_log_mel(audio, sr=wav_sr, mel_filters=mel_fb)
    assert mel.shape == (1, N_MELS, N_FRAMES)
    assert mel.dtype == np.float32
    assert np.all(np.isfinite(mel))
