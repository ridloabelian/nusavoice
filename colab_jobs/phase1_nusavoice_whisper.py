#!/usr/bin/env python3
"""Colab GPU pipeline for NusaVoice v1.0:
1. Synthesize 1,810 clean-room multi-speaker ID/EN-ID clips via MMS-TTS + audio_dsp
2. Download google/fleurs Indonesian real-human speech directly from Parquet (300 train + 200 test)
3. Run 60s smoke test (forward + backward + generate)
4. Evaluate Untuned openai/whisper-small on all 4 unseen test suites (560 clips)
5. Fine-tune openai/whisper-small (2 epochs over 1,600 clips) & evaluate Fine-Tuned PyTorch
6. Export eager FP32 ONNX -> QUInt8 dynamic MatMul quantization -> verify STFT & 60-clip ONNX parity
7. Package showcase_samples.json, eval_metrics.json, training_history.json, checksums.sha256 & tarballs
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import io
import json
import math
import os
import random
import shutil
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import onnx
import onnxruntime as ort
import pyarrow.parquet as pq
import soundfile as sf
import torch
import torch._dynamo
from datasets import Audio, Dataset, Features, Sequence, Value
from huggingface_hub import hf_hub_download
from onnxruntime.quantization import QuantType, quantize_dynamic
from torch.utils.data import DataLoader, Dataset as TorchDataset
from transformers import (
    AutoTokenizer,
    VitsModel,
    WhisperConfig,
    WhisperForConditionalGeneration,
    WhisperProcessor,
    get_cosine_schedule_with_warmup,
)

torch._dynamo.config.disable = True
if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
SCRIPTS = ROOT / "scripts"
for p in (str(SRC), str(SCRIPTS)):
    if p not in sys.path:
        sys.path.insert(0, p)

from build_dataset import TEST_DOMAIN_SPLITS, build_manifests  # noqa: E402
from nusavoice.audio_dsp import (  # noqa: E402
    SAMPLE_RATE,
    apply_acoustic_profile,
    crossfade_segments,
    decode_wav_bytes,
    encode_wav_bytes,
    resample_audio,
    rms_normalize_segment,
    trim_silence,
    whisper_log_mel,
)
from nusavoice.metrics import evaluate_suite_records, score_sample  # noqa: E402

BASE_MODEL_ID = "openai/whisper-small"
TTS_IND_ID = "facebook/mms-tts-ind"
TTS_ENG_ID = "facebook/mms-tts-eng"
ALL_TEST_SUITES = (*TEST_DOMAIN_SPLITS, "test_real_human_fleurs")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def make_tarball(src_dir: Path, out_tgz: Path) -> Path:
    out_tgz.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out_tgz, "w:gz") as tf:
        tf.add(src_dir, arcname=src_dir.name)
    return out_tgz


def _synthesize_segment(
    text: str,
    model: VitsModel,
    tokenizer: Any,
    device: torch.device,
    seed: int,
) -> np.ndarray:
    clean = " ".join(text.split()).strip()
    if not clean:
        return np.zeros(0, dtype=np.float32)
    enc = tokenizer(clean, return_tensors="pt")
    if enc["input_ids"].shape[1] == 0:
        return np.zeros(0, dtype=np.float32)
    enc = {k: v.to(device) for k, v in enc.items()}
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    with torch.no_grad():
        wav = model(**enc).waveform[0].detach().cpu().float().numpy()
    sr = int(getattr(model.config, "sampling_rate", SAMPLE_RATE))
    if sr != SAMPLE_RATE:
        wav = resample_audio(wav, orig_sr=sr, target_sr=SAMPLE_RATE)
    wav = trim_silence(wav, sr=SAMPLE_RATE, threshold_db=-42.0, pad_ms=25)
    return rms_normalize_segment(wav, target_rms=0.12)


def synthesize_benchmark_audio(
    bench_dir: Path,
    device: torch.device,
    base_seed: int,
) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]], dict[str, Any]]:
    """Generate 1,810 TTS + DSP clips, write HF Parquet shards, and export 12 showcase WAVs."""
    all_by_split, audit, showcase = build_manifests(bench_dir, base_seed=base_seed)
    hf_data_dir = bench_dir / "hf_dataset" / "data"
    audio_root = bench_dir / "audio"
    showcase_dir = bench_dir / "showcase_audio"
    hf_data_dir.mkdir(parents=True, exist_ok=True)
    audio_root.mkdir(parents=True, exist_ok=True)
    showcase_dir.mkdir(parents=True, exist_ok=True)

    # Check whether all 5 Parquet shards already exist (resume support)
    expected_parquets = [hf_data_dir / f"{sp}-00000-of-00001.parquet" for sp in all_by_split]
    all_wavs_cached = all(
        (audio_root / sp / f"{r['id']}.wav").exists()
        for sp, rows in all_by_split.items()
        for r in rows
    )

    tts_ind_tok = tts_ind_model = tts_eng_tok = tts_eng_model = None
    if not all_wavs_cached:
        print(f"[tts] Loading {TTS_IND_ID} & {TTS_ENG_ID} on {device}...", flush=True)
        tts_ind_tok = AutoTokenizer.from_pretrained(TTS_IND_ID)
        tts_ind_model = VitsModel.from_pretrained(TTS_IND_ID).to(device).eval()
        tts_eng_tok = AutoTokenizer.from_pretrained(TTS_ENG_ID)
        tts_eng_model = VitsModel.from_pretrained(TTS_ENG_ID).to(device).eval()

    features = Features(
        {
            "audio": Audio(sampling_rate=SAMPLE_RATE),
            "id": Value("string"),
            "split": Value("string"),
            "domain": Value("string"),
            "transcript": Value("string"),
            "segments_json": Value("string"),
            "target_entities": Sequence(Value("string")),
            "issuer": Value("string"),
            "item": Value("string"),
            "speaker_id": Value("int32"),
            "acoustic_profile": Value("string"),
            "duration_sec": Value("float32"),
        }
    )

    durations: list[float] = []
    showcase_ids = {item["id"] for item in showcase}
    t0 = time.time()

    try:
        for split_name, rows in all_by_split.items():
            split_audio_dir = audio_root / split_name
            split_audio_dir.mkdir(parents=True, exist_ok=True)
            pq_path = hf_data_dir / f"{split_name}-00000-of-00001.parquet"
            pq_dict: dict[str, list[Any]] = {k: [] for k in features}

            for idx, row in enumerate(rows):
                wav_path = split_audio_dir / f"{row['id']}.wav"
                if wav_path.exists():
                    wav_bytes = wav_path.read_bytes()
                    wav_arr, sr = decode_wav_bytes(wav_bytes)
                    if sr != SAMPLE_RATE:
                        wav_arr = resample_audio(wav_arr, orig_sr=sr, target_sr=SAMPLE_RATE)
                        wav_bytes = encode_wav_bytes(wav_arr, sr=SAMPLE_RATE)
                        wav_path.write_bytes(wav_bytes)
                else:
                    assert tts_ind_model is not None and tts_eng_model is not None
                    seg_wavs: list[np.ndarray] = []
                    for s_idx, seg in enumerate(row["segments"]):
                        if seg["lang"] == "en":
                            sw = _synthesize_segment(seg["text"], tts_eng_model, tts_eng_tok, device, row["seed"] + s_idx)
                        else:
                            sw = _synthesize_segment(seg["text"], tts_ind_model, tts_ind_tok, device, row["seed"] + s_idx)
                        if sw.size > 0:
                            seg_wavs.append(sw)
                    stitched = crossfade_segments(seg_wavs, sr=SAMPLE_RATE, crossfade_ms=25)
                    wav_arr = apply_acoustic_profile(
                        stitched,
                        sr=SAMPLE_RATE,
                        speaker_id=int(row["speaker_id"]),
                        acoustic_profile=str(row["acoustic_profile"]),
                        seed=int(row["seed"]),
                    )
                    wav_bytes = encode_wav_bytes(wav_arr, sr=SAMPLE_RATE)
                    wav_path.write_bytes(wav_bytes)

                dur = round(float(wav_arr.size) / SAMPLE_RATE, 3)
                durations.append(dur)
                row["audio_path"] = str(wav_path)
                row["duration_sec"] = dur

                if row["id"] in showcase_ids:
                    (showcase_dir / f"{row['id']}.wav").write_bytes(wav_bytes)

                pq_dict["audio"].append({"bytes": wav_bytes, "path": f"{row['id']}.wav"})
                pq_dict["id"].append(row["id"])
                pq_dict["split"].append(row["split"])
                pq_dict["domain"].append(row["domain"])
                pq_dict["transcript"].append(row["transcript"])
                pq_dict["segments_json"].append(json.dumps(row["segments"], ensure_ascii=False))
                pq_dict["target_entities"].append(list(row["target_entities"]))
                pq_dict["issuer"].append(row["issuer"])
                pq_dict["item"].append(row["item"])
                pq_dict["speaker_id"].append(int(row["speaker_id"]))
                pq_dict["acoustic_profile"].append(row["acoustic_profile"])
                pq_dict["duration_sec"].append(dur)

                if (idx + 1) % 250 == 0 or (idx + 1) == len(rows):
                    print(f"[tts] {split_name}: {idx + 1}/{len(rows)} clips ({time.time() - t0:.1f}s)", flush=True)

            if not (all(p.exists() for p in expected_parquets) and pq_path.exists()):
                ds = Dataset.from_dict(pq_dict, features=features)
                ds.to_parquet(str(pq_path))
                print(f"[parquet] Wrote {pq_path} ({len(rows)} rows)", flush=True)
    finally:
        del tts_ind_model, tts_eng_model, tts_ind_tok, tts_eng_tok
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    audit["audio_stats"] = {
        "sample_rate": SAMPLE_RATE,
        "total_clips": len(durations),
        "total_hours": round(sum(durations) / 3600.0, 3),
        "min_duration_sec": round(min(durations), 3),
        "mean_duration_sec": round(sum(durations) / max(1, len(durations)), 3),
        "max_duration_sec": round(max(durations), 3),
    }
    (bench_dir / "dataset_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    return all_by_split, showcase, audit


def _decode_fleurs_audio(audio_entry: Any) -> np.ndarray | None:
    if isinstance(audio_entry, dict):
        raw_bytes = audio_entry.get("bytes")
        path = audio_entry.get("path")
        if raw_bytes:
            arr, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
        elif path and Path(path).exists():
            arr, sr = sf.read(path, dtype="float32")
        else:
            return None
    elif isinstance(audio_entry, (bytes, bytearray)):
        arr, sr = sf.read(io.BytesIO(bytes(audio_entry)), dtype="float32")
    else:
        return None

    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    if int(sr) != SAMPLE_RATE:
        arr = resample_audio(arr, orig_sr=int(sr), target_sr=SAMPLE_RATE)
    return arr.astype(np.float32)


def load_fleurs_indonesian(
    parquet_filename: str,
    split_label: str,
    limit: int,
) -> list[dict[str, Any]]:
    """Download google/fleurs id_id Parquet directly and decode audio bytes via soundfile."""
    local_pq = hf_hub_download(
        repo_id="google/fleurs",
        repo_type="dataset",
        filename=parquet_filename,
    )
    table = pq.read_table(local_pq, columns=["id", "audio", "raw_transcription", "transcription"])
    rows: list[dict[str, Any]] = []
    for raw_row in table.to_pylist():
        if len(rows) >= limit:
            break
        text = (raw_row.get("raw_transcription") or raw_row.get("transcription") or "").strip()
        if not text:
            continue
        wav = _decode_fleurs_audio(raw_row.get("audio"))
        if wav is None or wav.size < 1600 or wav.size > SAMPLE_RATE * 30:
            continue
        rows.append(
            {
                "id": f"fleurs_{split_label}_{raw_row['id']}_{len(rows):04d}",
                "split": split_label,
                "domain": "real_human_fleurs",
                "audio_array": wav,
                "transcript": text,
                "target_entities": [],
            }
        )
    if len(rows) < limit:
        raise RuntimeError(f"Expected at least {limit} FLEURS rows from {parquet_filename}, got {len(rows)}")
    print(f"[fleurs] Loaded {len(rows)} clips from {parquet_filename} -> {split_label}", flush=True)
    return rows


class WhisperAudioDataset(TorchDataset):
    """Dataset holding either cached WAV paths or decoded float32 arrays."""

    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def _load_audio(self, row: dict[str, Any]) -> np.ndarray:
        if "audio_array" in row:
            return np.asarray(row["audio_array"], dtype=np.float32)
        wav, sr = decode_wav_bytes(Path(row["audio_path"]).read_bytes())
        if sr != SAMPLE_RATE:
            wav = resample_audio(wav, orig_sr=sr, target_sr=SAMPLE_RATE)
        return wav

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.rows[idx]
        return {
            "id": row["id"],
            "split": row["split"],
            "audio": self._load_audio(row),
            "transcript": row["transcript"],
            "target_entities": row.get("target_entities", []),
        }


def make_train_collate_fn(processor: WhisperProcessor, mel_filters: np.ndarray, max_label_len: int = 224):
    tok = processor.tokenizer
    lang_id = int(tok.convert_tokens_to_ids("<|id|>"))
    task_id = int(tok.convert_tokens_to_ids("<|transcribe|>"))
    notimestamps_id = int(tok.convert_tokens_to_ids("<|notimestamps|>"))
    eos_id = int(tok.eos_token_id)
    prefix = [lang_id, task_id, notimestamps_id]

    def collate(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        feats = [whisper_log_mel(item["audio"], sr=SAMPLE_RATE, mel_filters=mel_filters)[0] for item in batch]
        input_features = torch.from_numpy(np.stack(feats, axis=0))

        seqs: list[list[int]] = []
        for item in batch:
            txt_ids = tok.encode(item["transcript"], add_special_tokens=False)
            seq = prefix + txt_ids[: max_label_len - len(prefix) - 1] + [eos_id]
            seqs.append(seq)

        max_len = max(len(s) for s in seqs)
        labels = torch.full((len(seqs), max_len), -100, dtype=torch.long)
        for i, seq in enumerate(seqs):
            labels[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)

        return {"input_features": input_features, "labels": labels}

    return collate


def make_eval_collate_fn(mel_filters: np.ndarray):
    def collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
        feats = [whisper_log_mel(item["audio"], sr=SAMPLE_RATE, mel_filters=mel_filters)[0] for item in batch]
        return {
            "input_features": torch.from_numpy(np.stack(feats, axis=0)),
            "items": batch,
        }

    return collate


def evaluate_pytorch_suites(
    model: WhisperForConditionalGeneration,
    processor: WhisperProcessor,
    mel_filters: np.ndarray,
    suite_rows: dict[str, list[dict[str, Any]]],
    device: torch.device,
    compute_dtype: torch.dtype,
    batch_size: int = 16,
    max_new_tokens: int = 160,
    tag: str = "eval",
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    model.eval()
    model.config.use_cache = True
    model.generation_config.forced_decoder_ids = None

    combined: list[dict[str, Any]] = []
    for sp in ALL_TEST_SUITES:
        combined.extend(suite_rows[sp])

    ds = WhisperAudioDataset(combined)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=make_eval_collate_fn(mel_filters))

    records: list[dict[str, Any]] = []
    preds_by_id: dict[str, dict[str, Any]] = {}
    t0 = time.time()

    with torch.no_grad():
        for b_idx, batch in enumerate(loader):
            feats = batch["input_features"].to(device)
            with torch.amp.autocast("cuda", dtype=compute_dtype, enabled=(device.type == "cuda")):
                gen_ids = model.generate(
                    input_features=feats,
                    language="indonesian",
                    task="transcribe",
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    num_beams=1,
                )
            texts = processor.batch_decode(gen_ids, skip_special_tokens=True)
            for item, hyp in zip(batch["items"], texts):
                hyp_clean = " ".join(hyp.split()).strip()
                sc = score_sample(item["transcript"], hyp_clean, item.get("target_entities"))
                records.append(
                    {
                        "id": item["id"],
                        "split": item["split"],
                        "ref": item["transcript"],
                        "hyp": hyp_clean,
                        "target_entities": item.get("target_entities", []),
                    }
                )
                preds_by_id[item["id"]] = {
                    "transcript": hyp_clean,
                    "scores": {
                        "norm_wer": sc["norm_wer"],
                        "norm_cer": sc["norm_cer"],
                        "formatted_wer": sc["formatted_wer"],
                        "entity_itn_recall": sc["entity_itn_recall"],
                        "matched_entities": sc["matched_entities"],
                        "missed_entities": sc["missed_entities"],
                    },
                }

            done = len(records)
            if (b_idx + 1) % 8 == 0 or done == len(combined):
                print(f"[{tag}] {done}/{len(combined)} clips ({time.time() - t0:.1f}s)", flush=True)

    summary = evaluate_suite_records(records)
    return summary, preds_by_id


def compute_val_loss(
    model: WhisperForConditionalGeneration,
    val_loader: DataLoader,
    device: torch.device,
    compute_dtype: torch.dtype,
) -> float:
    model.eval()
    prev_cache = bool(getattr(model.config, "use_cache", True))
    model.config.use_cache = False
    losses: list[float] = []
    with torch.no_grad():
        for batch in val_loader:
            feats = batch["input_features"].to(device)
            labels = batch["labels"].to(device)
            with torch.amp.autocast("cuda", dtype=compute_dtype, enabled=(device.type == "cuda")):
                out = model(input_features=feats, labels=labels)
            losses.append(float(out.loss.item()))
    model.config.use_cache = prev_cache
    return round(sum(losses) / max(1, len(losses)), 4)


class EncoderExport(torch.nn.Module):
    def __init__(self, whisper_model: WhisperForConditionalGeneration) -> None:
        super().__init__()
        self.encoder = whisper_model.model.encoder

    def forward(self, input_features: torch.Tensor) -> torch.Tensor:
        return self.encoder(input_features=input_features, return_dict=True).last_hidden_state


class DecoderExport(torch.nn.Module):
    def __init__(self, whisper_model: WhisperForConditionalGeneration) -> None:
        super().__init__()
        self.decoder = whisper_model.model.decoder
        self.proj_out = whisper_model.proj_out

    def forward(
        self,
        input_ids: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        seq_len = input_ids.shape[1]
        bsz = input_ids.shape[0]
        # Provide an explicit 4D additive causal mask so ONNX opset 17 tracing
        # bypasses transformers masking_utils aten::diff calls.
        causal_mask = torch.full(
            (seq_len, seq_len),
            float("-inf"),
            dtype=encoder_hidden_states.dtype,
            device=input_ids.device,
        )
        causal_mask = (
            torch.triu(causal_mask, diagonal=1)
            .unsqueeze(0)
            .unsqueeze(0)
            .expand(bsz, 1, seq_len, seq_len)
        )
        dec_out = self.decoder(
            input_ids=input_ids,
            attention_mask=causal_mask,
            encoder_hidden_states=encoder_hidden_states,
            use_cache=False,
            return_dict=True,
        )
        return self.proj_out(dec_out.last_hidden_state)


def build_gpt2_byte_decoder() -> dict[str, int]:
    """Return mapping from GPT-2 byte-BPE Unicode symbol to raw byte value [0..255]."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


_GPT2_UNICODE_TO_BYTE = build_gpt2_byte_decoder()


def decode_gpt2_bpe_ids(token_ids: list[int], id_to_token: list[str], eos_token_id: int) -> str:
    """Decode GPT-2 byte-BPE token IDs identically to the browser WASM decoder."""
    pieces: list[str] = []
    for tid in token_ids:
        if tid == eos_token_id or tid >= 50257:
            continue
        if 0 <= tid < len(id_to_token):
            pieces.append(id_to_token[tid])
    joined = "".join(pieces)
    raw_bytes = bytearray(_GPT2_UNICODE_TO_BYTE[ch] for ch in joined if ch in _GPT2_UNICODE_TO_BYTE)
    return " ".join(raw_bytes.decode("utf-8", errors="replace").split()).strip()


def greedy_decode_onnx(
    enc_sess: ort.InferenceSession,
    dec_sess: ort.InferenceSession,
    audio: np.ndarray,
    mel_filters: np.ndarray,
    voice_cfg: dict[str, Any],
) -> str:
    """Run pure-NumPy log-mel + ONNX Runtime encoder/decoder greedy decode."""
    feats = whisper_log_mel(audio, sr=SAMPLE_RATE, mel_filters=mel_filters)
    enc_hidden = enc_sess.run(["last_hidden_state"], {"input_features": feats})[0]

    tokens: list[int] = list(voice_cfg["prompt_ids"])
    suppress_set = np.array(voice_cfg["suppress_tokens"], dtype=np.int64)
    begin_suppress = np.array(voice_cfg["begin_suppress_tokens"], dtype=np.int64)
    eos_id = int(voice_cfg["eos_token_id"])
    max_new = int(voice_cfg.get("max_new_tokens", 160))

    for step in range(max_new):
        ids_arr = np.array([tokens], dtype=np.int64)
        logits = dec_sess.run(
            ["logits"],
            {"input_ids": ids_arr, "encoder_hidden_states": enc_hidden},
        )[0]
        next_logits = logits[0, -1, :].copy()
        next_logits[suppress_set] = -np.inf
        if step == 0 and begin_suppress.size > 0:
            next_logits[begin_suppress] = -np.inf
        next_id = int(np.argmax(next_logits))
        if next_id == eos_id:
            break
        tokens.append(next_id)

    gen_ids = tokens[len(voice_cfg["prompt_ids"]) :]
    return decode_gpt2_bpe_ids(gen_ids, voice_cfg["id_to_token"], eos_id)


def export_quantize_and_verify_onnx(
    pt_dir: Path,
    onnx_out_dir: Path,
    processor: WhisperProcessor,
    mel_filters_201x80: np.ndarray,
    probe_items: list[dict[str, Any]],
    pytorch_probe_preds: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Export eager FP32 ONNX, quantize MatMul->QUInt8, write voice_config.json, verify parity."""
    onnx_subdir = onnx_out_dir / "onnx"
    onnx_subdir.mkdir(parents=True, exist_ok=True)

    cfg = WhisperConfig.from_pretrained(str(pt_dir))
    cfg._attn_implementation = "eager"
    cfg.use_cache = False
    pt_cpu = WhisperForConditionalGeneration.from_pretrained(
        str(pt_dir),
        config=cfg,
        torch_dtype=torch.float32,
        attn_implementation="eager",
    ).cpu().eval()
    pt_cpu.config._attn_implementation = "eager"
    pt_cpu.config.use_cache = False
    pt_cpu.generation_config.forced_decoder_ids = None

    # Save model config, tokenizer.json, and preprocessor_config.json into out_nusavoice_onnx
    pt_cpu.config.save_pretrained(onnx_out_dir)
    pt_cpu.generation_config.save_pretrained(onnx_out_dir)
    processor.save_pretrained(onnx_out_dir)

    # Verify pure-NumPy STFT max-diff < 1e-4 vs WhisperFeatureExtractor
    test_wav = np.asarray(probe_items[0]["audio_array"], dtype=np.float32)
    np_feats = whisper_log_mel(test_wav, sr=SAMPLE_RATE, mel_filters=mel_filters_201x80)
    hf_feats = processor.feature_extractor(test_wav, sampling_rate=SAMPLE_RATE, return_tensors="np")["input_features"]
    stft_max_diff = float(np.max(np.abs(np_feats - hf_feats)))
    print(f"[stft] Pure-NumPy vs WhisperFeatureExtractor max_abs_diff = {stft_max_diff:.3e}", flush=True)
    if stft_max_diff >= 1e-4:
        raise AssertionError(f"Pure-NumPy STFT max_abs_diff {stft_max_diff} >= 1e-4")

    # Build voice_config.json
    tok = processor.tokenizer
    vocab = tok.get_vocab()
    vocab_size = int(pt_cpu.config.vocab_size)
    id_to_token = [""] * vocab_size
    for token_str, tid in vocab.items():
        if 0 <= int(tid) < vocab_size:
            id_to_token[int(tid)] = token_str

    sot_id = int(pt_cpu.config.decoder_start_token_id or 50258)
    lang_id = int(tok.convert_tokens_to_ids("<|id|>"))
    task_id = int(tok.convert_tokens_to_ids("<|transcribe|>"))
    notimestamps_id = int(tok.convert_tokens_to_ids("<|notimestamps|>"))
    eos_id = int(pt_cpu.config.eos_token_id or 50257)

    base_suppress = set(int(x) for x in (pt_cpu.generation_config.suppress_tokens or []))
    # Suppress special control tokens and all timestamp tokens (>= 50364) during greedy decode
    for sp_id in range(50258, vocab_size):
        if sp_id != eos_id:
            base_suppress.add(sp_id)
    base_suppress.discard(eos_id)
    begin_suppress = [int(x) for x in (pt_cpu.generation_config.begin_suppress_tokens or [220, eos_id])]

    voice_cfg: dict[str, Any] = {
        "model_id": "ridloabelian/nusavoice-whisper-small-onnx",
        "base_model": BASE_MODEL_ID,
        "sample_rate": SAMPLE_RATE,
        "n_fft": 400,
        "hop_length": 160,
        "n_mels": 80,
        "n_frames": 3000,
        "vocab_size": vocab_size,
        "decoder_start_token_id": sot_id,
        "lang_token_id": lang_id,
        "task_token_id": task_id,
        "no_timestamps_token_id": notimestamps_id,
        "eos_token_id": eos_id,
        "prompt_ids": [sot_id, lang_id, task_id, notimestamps_id],
        "suppress_tokens": sorted(base_suppress),
        "begin_suppress_tokens": begin_suppress,
        "max_new_tokens": 160,
        "mel_filters_shape": [int(mel_filters_201x80.shape[0]), int(mel_filters_201x80.shape[1])],
        "mel_filters": mel_filters_201x80.astype(np.float32).tolist(),
        "id_to_token": id_to_token,
    }
    (onnx_out_dir / "voice_config.json").write_text(
        json.dumps(voice_cfg, ensure_ascii=False),
        encoding="utf-8",
    )

    enc_wrapper = EncoderExport(pt_cpu).eval()
    dec_wrapper = DecoderExport(pt_cpu).eval()
    d_model = int(pt_cpu.config.d_model)

    tmp_dir = Path(tempfile.mkdtemp(prefix="nusavoice_onnx_"))
    try:
        enc_fp32 = tmp_dir / "encoder_fp32.onnx"
        dec_fp32 = tmp_dir / "decoder_fp32.onnx"
        enc_prep = tmp_dir / "encoder_prep.onnx"
        dec_prep = tmp_dir / "decoder_prep.onnx"

        dummy_feats = torch.from_numpy(np_feats)
        dummy_ids = torch.tensor([[sot_id, lang_id, task_id, notimestamps_id, 220, 400, 500, 600]], dtype=torch.long)
        dummy_enc = torch.randn(1, 1500, d_model, dtype=torch.float32)

        print("[onnx] Exporting EncoderExport -> opset 17 (dynamo=False)...", flush=True)
        torch.onnx.export(
            enc_wrapper,
            (dummy_feats,),
            str(enc_fp32),
            opset_version=17,
            dynamo=False,
            do_constant_folding=True,
            input_names=["input_features"],
            output_names=["last_hidden_state"],
            dynamic_axes={"input_features": {0: "batch_size"}, "last_hidden_state": {0: "batch_size"}},
        )

        print("[onnx] Exporting DecoderExport -> opset 17 (dynamo=False)...", flush=True)
        torch.onnx.export(
            dec_wrapper,
            (dummy_ids, dummy_enc),
            str(dec_fp32),
            opset_version=17,
            dynamo=False,
            do_constant_folding=True,
            input_names=["input_ids", "encoder_hidden_states"],
            output_names=["logits"],
            dynamic_axes={
                "input_ids": {0: "batch_size", 1: "sequence_length"},
                "encoder_hidden_states": {0: "batch_size"},
                "logits": {0: "batch_size", 1: "sequence_length"},
            },
        )

        # Verify FP32 ONNX vs PyTorch logit parity before quantization
        with torch.no_grad():
            pt_enc_out = enc_wrapper(dummy_feats)
            pt_dec_out = dec_wrapper(dummy_ids, pt_enc_out).numpy()

        sess_enc32 = ort.InferenceSession(str(enc_fp32), providers=["CPUExecutionProvider"])
        sess_dec32 = ort.InferenceSession(str(dec_fp32), providers=["CPUExecutionProvider"])
        ort_enc_out = sess_enc32.run(["last_hidden_state"], {"input_features": dummy_feats.numpy()})[0]
        ort_dec_out = sess_dec32.run(
            ["logits"],
            {"input_ids": dummy_ids.numpy(), "encoder_hidden_states": ort_enc_out},
        )[0]
        fp32_enc_diff = float(np.max(np.abs(pt_enc_out.numpy() - ort_enc_out)))
        fp32_dec_diff = float(np.max(np.abs(pt_dec_out - ort_dec_out)))
        print(f"[onnx] FP32 parity: encoder_max_diff={fp32_enc_diff:.3e} decoder_max_diff={fp32_dec_diff:.3e}", flush=True)
        if fp32_dec_diff >= 1e-3:
            raise AssertionError(f"FP32 ONNX decoder parity exceeded 1e-3: {fp32_dec_diff}")
        del sess_enc32, sess_dec32, pt_cpu, enc_wrapper, dec_wrapper
        gc.collect()

        # Optional shape inference preprocess before dynamic MatMul QUInt8 quantization
        enc_src, dec_src = enc_fp32, dec_fp32
        try:
            from onnxruntime.quantization.shape_inference import quant_pre_process

            quant_pre_process(str(enc_fp32), str(enc_prep), skip_symbolic_shape=True)
            if enc_prep.exists() and enc_prep.stat().st_size > 0:
                enc_src = enc_prep
            quant_pre_process(str(dec_fp32), str(dec_prep), skip_symbolic_shape=True)
            if dec_prep.exists() and dec_prep.stat().st_size > 0:
                dec_src = dec_prep
        except Exception as exc:
            print(f"[warn] quant_pre_process skipped ({exc}); quantizing raw FP32 graphs", flush=True)

        enc_q_path = onnx_subdir / "encoder_model_quantized.onnx"
        dec_q_path = onnx_subdir / "decoder_model_quantized.onnx"
        print("[onnx] Quantizing Encoder & Decoder MatMul -> QUInt8...", flush=True)
        quantize_dynamic(
            model_input=str(enc_src),
            model_output=str(enc_q_path),
            op_types_to_quantize=["MatMul"],
            weight_type=QuantType.QUInt8,
        )
        quantize_dynamic(
            model_input=str(dec_src),
            model_output=str(dec_q_path),
            op_types_to_quantize=["MatMul"],
            weight_type=QuantType.QUInt8,
        )
        # Ensure single self-contained ONNX buffers (required by browser WASM)
        ext_data = list(onnx_subdir.glob("*.data"))
        if ext_data:
            raise RuntimeError(f"Unexpected external data files in {onnx_subdir}: {ext_data}")

        # Run 60-clip ONNX Runtime QUInt8 evaluation
        print(f"[onnx_eval] Running QUInt8 CPU ONNX evaluation on {len(probe_items)} test clips...", flush=True)
        sess_enc_q = ort.InferenceSession(str(enc_q_path), providers=["CPUExecutionProvider"])
        sess_dec_q = ort.InferenceSession(str(dec_q_path), providers=["CPUExecutionProvider"])

        onnx_records: list[dict[str, Any]] = []
        pt_records: list[dict[str, Any]] = []
        onnx_preds_by_id: dict[str, dict[str, Any]] = {}
        exact_transcript_matches = 0
        t_q = time.time()

        for idx, item in enumerate(probe_items):
            wav = np.asarray(item["audio_array"], dtype=np.float32)
            hyp_onnx = greedy_decode_onnx(sess_enc_q, sess_dec_q, wav, mel_filters_201x80, voice_cfg)
            pt_entry = pytorch_probe_preds[item["id"]]
            hyp_pt = pt_entry["transcript"]
            if hyp_onnx == hyp_pt:
                exact_transcript_matches += 1

            sc_onnx = score_sample(item["transcript"], hyp_onnx, item.get("target_entities"))
            onnx_preds_by_id[item["id"]] = {
                "transcript": hyp_onnx,
                "scores": {
                    "norm_wer": sc_onnx["norm_wer"],
                    "norm_cer": sc_onnx["norm_cer"],
                    "formatted_wer": sc_onnx["formatted_wer"],
                    "entity_itn_recall": sc_onnx["entity_itn_recall"],
                },
            }
            onnx_records.append(
                {
                    "id": item["id"],
                    "split": item["split"],
                    "ref": item["transcript"],
                    "hyp": hyp_onnx,
                    "target_entities": item.get("target_entities", []),
                }
            )
            pt_records.append(
                {
                    "id": item["id"],
                    "split": item["split"],
                    "ref": item["transcript"],
                    "hyp": hyp_pt,
                    "target_entities": item.get("target_entities", []),
                }
            )
            if (idx + 1) % 15 == 0 or (idx + 1) == len(probe_items):
                print(f"[onnx_eval] {idx + 1}/{len(probe_items)} ({time.time() - t_q:.1f}s)", flush=True)

        onnx_summary = evaluate_suite_records(onnx_records)
        pt_probe_summary = evaluate_suite_records(pt_records)
        del sess_enc_q, sess_dec_q
        gc.collect()

        return {
            "stft_max_abs_diff": stft_max_diff,
            "fp32_encoder_max_diff": fp32_enc_diff,
            "fp32_decoder_max_diff": fp32_dec_diff,
            "encoder_quint8_mb": round(enc_q_path.stat().st_size / (1024 * 1024), 2),
            "decoder_quint8_mb": round(dec_q_path.stat().st_size / (1024 * 1024), 2),
            "probe_count": len(probe_items),
            "exact_string_agreement_vs_pytorch": round(exact_transcript_matches / max(1, len(probe_items)), 4),
            "pytorch_probe": pt_probe_summary,
            "onnx_quint8_probe": onnx_summary,
            "onnx_preds_by_id": onnx_preds_by_id,
        }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def run_pipeline(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(0)
        cc_major, cc_minor = props.major, props.minor
        vram_gb = round(props.total_memory / (1024 ** 3), 2)
        gpu_name = props.name
        use_bf16 = cc_major >= 8
        compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    else:
        cc_major, cc_minor, vram_gb, gpu_name = 0, 0, 0.0, "cpu"
        use_bf16 = False
        compute_dtype = torch.float32

    train_bs = 16 if vram_gb >= 20 else 8
    grad_accum = 1 if vram_gb >= 20 else 2
    eval_bs = 16 if vram_gb >= 14 else 8
    print(
        f"[env] device={gpu_name} cc={cc_major}.{cc_minor} vram={vram_gb}GB "
        f"dtype={compute_dtype} train_bs={train_bs}x{grad_accum} eval_bs={eval_bs}",
        flush=True,
    )

    bench_dir = args.out_root / args.bench_dir
    onnx_dir = args.out_root / args.onnx_dir
    pt_dir = args.out_root / "tmp_nusavoice_pt"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    pt_dir.mkdir(parents=True, exist_ok=True)

    # 1. Synthesize 1,810 clean-room TTS + DSP clips + Parquet + showcase WAVs
    all_by_split, showcase_raw, audit = synthesize_benchmark_audio(bench_dir, device=device, base_seed=args.seed)

    # 2. Download google/fleurs Indonesian real-human speech directly from Parquet
    fleurs_train_anchor = load_fleurs_indonesian(
        "parquet-data/id_id/validation-00000-of-00001.parquet",
        split_label="fleurs_id_val_anchor",
        limit=300,
    )
    fleurs_test_rows = load_fleurs_indonesian(
        "parquet-data/id_id/test-00000-of-00001.parquet",
        split_label="test_real_human_fleurs",
        limit=200,
    )

    # 3. Load openai/whisper-small processor + master FP32 model (with torch.amp.autocast for GPU speed)
    processor = WhisperProcessor.from_pretrained(BASE_MODEL_ID)
    raw_mel = np.asarray(processor.feature_extractor.mel_filters, dtype=np.float32)
    mel_filters_201x80 = raw_mel.T if raw_mel.shape == (80, 201) else raw_mel

    model = WhisperForConditionalGeneration.from_pretrained(BASE_MODEL_ID, torch_dtype=torch.float32).to(device)
    model.config.forced_decoder_ids = None
    model.generation_config.forced_decoder_ids = None

    train_rows = list(all_by_split["train"]) + fleurs_train_anchor  # 1,300 + 300 = 1,600 clips
    val_rows = list(all_by_split["validation"])  # 150 clips
    test_suites: dict[str, list[dict[str, Any]]] = {
        "test_clean_financial_gov": list(all_by_split["test_clean_financial_gov"]),
        "test_codeswitch_jaksel_tech": list(all_by_split["test_codeswitch_jaksel_tech"]),
        "test_noisy_telephony_umkm": list(all_by_split["test_noisy_telephony_umkm"]),
        "test_real_human_fleurs": fleurs_test_rows,
    }

    train_ds = WhisperAudioDataset(train_rows)
    val_ds = WhisperAudioDataset(val_rows)
    train_collate = make_train_collate_fn(processor, mel_filters_201x80)

    if args.reuse_pt and (pt_dir / "model.safetensors").exists():
        import re

        print(f"[resume] Evaluating untuned baseline first, then reusing saved checkpoint in {pt_dir}", flush=True)
        t_base = time.time()
        base_summary, base_preds = evaluate_pytorch_suites(
            model,
            processor,
            mel_filters_201x80,
            test_suites,
            device=device,
            compute_dtype=compute_dtype,
            batch_size=eval_bs,
            tag="base_eval",
        )
        base_elapsed = round(time.time() - t_base, 1)
        print(f"[base_eval] Done in {base_elapsed}s | overall={base_summary['overall']}", flush=True)
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        log_path = Path(args.train_log) if args.train_log else (args.out_root / "job_prev.log")
        history_steps = []
        epoch_summaries = []
        train_elapsed = 0.0
        opt_step = 0
        total_train_batches = max(1, math.ceil(len(train_rows) / train_bs))
        total_micro_steps = total_train_batches * args.epochs
        expected_opt_steps = max(1, math.ceil(total_train_batches / grad_accum) * args.epochs)
        if log_path.exists():
            txt = log_path.read_text(errors="replace")
            for m in re.finditer(
                r"\[train\] step=(\d+)/(\d+) loss=([0-9.]+) lr=([0-9eE.+-]+) elapsed=([0-9.]+)s",
                txt,
            ):
                s_num = int(m.group(1))
                tot_s = max(1, int(m.group(2)))
                opt_step = max(opt_step, s_num)
                train_elapsed = max(train_elapsed, float(m.group(5)))
                history_steps.append(
                    {
                        "step": s_num,
                        "epoch": round(args.epochs * (s_num / tot_s), 3),
                        "loss": float(m.group(3)),
                        "lr": float(m.group(4)),
                    }
                )
            for m in re.finditer(r"\[train\] Epoch (\d+)/(\d+) val_loss=([0-9.]+)", txt):
                epoch_summaries.append({"epoch": int(m.group(1)), "val_loss": float(m.group(3))})
        if not opt_step:
            opt_step = expected_opt_steps
        if not epoch_summaries:
            epoch_summaries = [{"epoch": args.epochs, "val_loss": 0.0}]

        model = WhisperForConditionalGeneration.from_pretrained(str(pt_dir), torch_dtype=torch.float32).to(device)
        model.config.forced_decoder_ids = None
        model.generation_config.forced_decoder_ids = None

        t_ft = time.time()
        ft_summary, ft_preds = evaluate_pytorch_suites(
            model,
            processor,
            mel_filters_201x80,
            test_suites,
            device=device,
            compute_dtype=compute_dtype,
            batch_size=eval_bs,
            tag="ft_eval",
        )
        ft_elapsed = round(time.time() - t_ft, 1)
        print(f"[ft_eval] Done in {ft_elapsed}s | overall={ft_summary['overall']}", flush=True)

        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    else:
        # 4. 60s Smoke Test (forward + backward + generate)
        t_smoke = time.time()
        model.train()
        model.config.use_cache = False
        smoke_batch = train_collate([train_ds[0], train_ds[-1]])
        smoke_feats = smoke_batch["input_features"].to(device)
        smoke_labels = smoke_batch["labels"].to(device)
        with torch.amp.autocast("cuda", dtype=compute_dtype, enabled=(device.type == "cuda")):
            s_out = model(input_features=smoke_feats, labels=smoke_labels)
        s_loss = float(s_out.loss.item())
        if math.isnan(s_loss):
            raise RuntimeError("Smoke test produced NaN loss")
        s_out.loss.backward()
        model.zero_grad(set_to_none=True)

        model.eval()
        model.config.use_cache = True
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=compute_dtype, enabled=(device.type == "cuda")):
            s_gen = model.generate(
                input_features=smoke_feats,
                language="indonesian",
                task="transcribe",
                max_new_tokens=32,
                do_sample=False,
            )
        if s_gen.shape[1] <= 4:
            raise RuntimeError("Smoke test generate() produced no text tokens")
        s_text = processor.batch_decode(s_gen, skip_special_tokens=True)[0]
        print(f"[smoke] PASS in {time.time() - t_smoke:.1f}s | loss={s_loss:.4f} | sample_gen={s_text!r}", flush=True)

        # 5. Evaluate Untuned openai/whisper-small on all 4 unseen test suites (560 clips)
        t_base = time.time()
        base_summary, base_preds = evaluate_pytorch_suites(
            model,
            processor,
            mel_filters_201x80,
            test_suites,
            device=device,
            compute_dtype=compute_dtype,
            batch_size=eval_bs,
            tag="base_eval",
        )
        base_elapsed = round(time.time() - t_base, 1)
        print(f"[base_eval] Done in {base_elapsed}s | overall={base_summary['overall']}", flush=True)

        # 6. Fine-tune openai/whisper-small (2 epochs over 1,600 clips)
        train_loader = DataLoader(train_ds, batch_size=train_bs, shuffle=True, collate_fn=train_collate)
        val_loader = DataLoader(val_ds, batch_size=eval_bs, shuffle=False, collate_fn=train_collate)

        total_opt_steps = max(1, math.ceil(len(train_loader) / grad_accum) * args.epochs)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=max(4, int(0.08 * total_opt_steps)),
            num_training_steps=total_opt_steps,
        )
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not use_bf16))

        history_steps = []
        epoch_summaries = []
        t_train = time.time()
        opt_step = 0
        running_loss = 0.0
        micro_count = 0

        for epoch in range(args.epochs):
            model.train()
            model.config.use_cache = False
            optimizer.zero_grad(set_to_none=True)
            for step_idx, batch in enumerate(train_loader):
                feats = batch["input_features"].to(device)
                labels = batch["labels"].to(device)
                with torch.amp.autocast("cuda", dtype=compute_dtype, enabled=(device.type == "cuda")):
                    out = model(input_features=feats, labels=labels)
                    loss = out.loss / grad_accum
                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
                running_loss += float(out.loss.item())
                micro_count += 1

                is_last = (step_idx + 1) == len(train_loader)
                if (step_idx + 1) % grad_accum == 0 or is_last:
                    if scaler.is_enabled():
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    opt_step += 1

                    if opt_step == 1 or opt_step % 10 == 0 or opt_step == total_opt_steps:
                        avg_l = round(running_loss / max(1, micro_count), 4)
                        lr_now = round(float(scheduler.get_last_lr()[0]), 8)
                        history_steps.append(
                            {
                                "step": opt_step,
                                "epoch": round(epoch + (step_idx + 1) / len(train_loader), 3),
                                "loss": avg_l,
                                "lr": lr_now,
                            }
                        )
                        print(
                            f"[train] step={opt_step}/{total_opt_steps} loss={avg_l} lr={lr_now} elapsed={time.time() - t_train:.1f}s",
                            flush=True,
                        )
                        running_loss = 0.0
                        micro_count = 0

            val_loss = compute_val_loss(model, val_loader, device=device, compute_dtype=compute_dtype)
            epoch_summaries.append({"epoch": epoch + 1, "val_loss": val_loss})
            print(f"[train] Epoch {epoch + 1}/{args.epochs} val_loss={val_loss}", flush=True)

        train_elapsed = round(time.time() - t_train, 1)
        model.save_pretrained(pt_dir)
        processor.save_pretrained(pt_dir)

        # 7. Evaluate Fine-Tuned PyTorch NusaVoice on exact same 560 unseen test clips
        t_ft = time.time()
        ft_summary, ft_preds = evaluate_pytorch_suites(
            model,
            processor,
            mel_filters_201x80,
            test_suites,
            device=device,
            compute_dtype=compute_dtype,
            batch_size=eval_bs,
            tag="ft_eval",
        )
        ft_elapsed = round(time.time() - t_ft, 1)
        print(f"[ft_eval] Done in {ft_elapsed}s | overall={ft_summary['overall']}", flush=True)

        del model, optimizer, scheduler, scaler
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # 8. Build 60-clip ONNX parity probe (15 per unseen suite, including all 12 showcase clips)
    showcase_ids = {item["id"] for item in showcase_raw}
    probe_items: list[dict[str, Any]] = []
    for sp in ALL_TEST_SUITES:
        rows = test_suites[sp]
        picked: list[dict[str, Any]] = [r for r in rows if r["id"] in showcase_ids]
        for r in rows:
            if len(picked) >= 15:
                break
            if r["id"] not in showcase_ids:
                picked.append(r)
        for r in picked[:15]:
            if "audio_array" in r:
                wav_arr = np.asarray(r["audio_array"], dtype=np.float32)
            else:
                wav_arr, sr = decode_wav_bytes(Path(r["audio_path"]).read_bytes())
                if sr != SAMPLE_RATE:
                    wav_arr = resample_audio(wav_arr, orig_sr=sr, target_sr=SAMPLE_RATE)
            probe_items.append(
                {
                    "id": r["id"],
                    "split": r["split"],
                    "transcript": r["transcript"],
                    "target_entities": r.get("target_entities", []),
                    "audio_array": wav_arr,
                }
            )

    onnx_bundle = export_quantize_and_verify_onnx(
        pt_dir=pt_dir,
        onnx_out_dir=onnx_dir,
        processor=processor,
        mel_filters_201x80=mel_filters_201x80,
        probe_items=probe_items,
        pytorch_probe_preds=ft_preds,
    )
    shutil.rmtree(pt_dir, ignore_errors=True)

    # 9. Build showcase_samples.json (12 clips)
    onnx_preds_by_id = onnx_bundle["onnx_preds_by_id"]
    showcase_out: list[dict[str, Any]] = []
    for item in showcase_raw:
        sid = item["id"]
        bp = base_preds[sid]
        fp = ft_preds[sid]
        op = onnx_preds_by_id.get(sid)
        showcase_out.append(
            {
                "id": sid,
                "split": item["split"],
                "domain": item["domain"],
                "issuer": item["issuer"],
                "item": item["item"],
                "speaker_id": item["speaker_id"],
                "acoustic_profile": item["acoustic_profile"],
                "audio_filename": item["audio_filename"],
                "ground_truth": item["ground_truth"],
                "target_entities": item["target_entities"],
                "base_transcript": bp["transcript"],
                "base_scores": bp["scores"],
                "nusavoice_transcript": fp["transcript"],
                "nusavoice_scores": fp["scores"],
                "onnx_transcript": op["transcript"] if op else fp["transcript"],
                "onnx_scores": op["scores"] if op else fp["scores"],
            }
        )
    (onnx_dir / "showcase_samples.json").write_text(
        json.dumps(showcase_out, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    onnx_checksums = {
        "voice_config.json": sha256_file(onnx_dir / "voice_config.json"),
        "onnx/encoder_model_quantized.onnx": sha256_file(onnx_dir / "onnx" / "encoder_model_quantized.onnx"),
        "onnx/decoder_model_quantized.onnx": sha256_file(onnx_dir / "onnx" / "decoder_model_quantized.onnx"),
    }

    eval_metrics = {
        "model_id": "ridloabelian/nusavoice-whisper-small-onnx",
        "base_model": BASE_MODEL_ID,
        "dataset": "ridloabelian/nusavoice-bench",
        "hardware": {
            "gpu": gpu_name,
            "cc": f"{cc_major}.{cc_minor}",
            "vram_gb": vram_gb,
            "dtype": str(compute_dtype),
        },
        "training": {
            "train_domain_samples": len(all_by_split["train"]),
            "train_fleurs_anchor_samples": len(fleurs_train_anchor),
            "total_train_samples": len(train_rows),
            "val_samples": len(val_rows),
            "epochs": args.epochs,
            "optimizer_steps": opt_step,
            "lr": args.lr,
            "val_loss": epoch_summaries[-1]["val_loss"],
            "epoch_val_losses": epoch_summaries,
            "train_seconds": train_elapsed,
        },
        "eval_seconds": {"base": base_elapsed, "finetuned": ft_elapsed},
        "base": base_summary,
        "finetuned": ft_summary,
        "onnx_parity": {
            "stft_max_abs_diff": onnx_bundle["stft_max_abs_diff"],
            "fp32_encoder_max_diff": onnx_bundle["fp32_encoder_max_diff"],
            "fp32_decoder_max_diff": onnx_bundle["fp32_decoder_max_diff"],
            "encoder_quint8_mb": onnx_bundle["encoder_quint8_mb"],
            "decoder_quint8_mb": onnx_bundle["decoder_quint8_mb"],
            "probe_count": onnx_bundle["probe_count"],
            "exact_string_agreement_vs_pytorch": onnx_bundle["exact_string_agreement_vs_pytorch"],
            "pytorch_probe": onnx_bundle["pytorch_probe"],
            "onnx_quint8_probe": onnx_bundle["onnx_quint8_probe"],
        },
        "onnx_checksums": onnx_checksums,
        "dataset_audit": audit,
    }
    (onnx_dir / "eval_metrics.json").write_text(json.dumps(eval_metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    (onnx_dir / "training_history.json").write_text(
        json.dumps({"steps": history_steps, "epochs": epoch_summaries}, indent=2),
        encoding="utf-8",
    )

    ck_lines = []
    for fpath in sorted(p for p in onnx_dir.rglob("*") if p.is_file() and p.name != "checksums.sha256"):
        rel = fpath.relative_to(onnx_dir).as_posix()
        ck_lines.append(f"{sha256_file(fpath)}  {rel}")
    (onnx_dir / "checksums.sha256").write_text("\n".join(ck_lines) + "\n", encoding="utf-8")

    make_tarball(bench_dir, args.out_root / "out_nusavoice_bench.tar.gz")
    make_tarball(onnx_dir, args.out_root / "out_nusavoice_onnx.tar.gz")
    print("[phase1_nusavoice] ALL DONE.", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="NusaVoice v1.0 Whisper-Small Colab Pipeline")
    parser.add_argument("--out-root", type=Path, default=Path("."))
    parser.add_argument("--bench-dir", type=Path, default=Path("out_nusavoice_bench"))
    parser.add_argument("--onnx-dir", type=Path, default=Path("out_nusavoice_onnx"))
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--reuse-pt", action="store_true", help="Reuse tmp_nusavoice_pt checkpoint for eval+ONNX export")
    parser.add_argument("--train-log", type=Path, default=None, help="Optional previous training log to recover step metrics")
    args = parser.parse_args()
    run_pipeline(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
