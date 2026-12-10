# NusaVoice v1.0 (`ridloabelian/nusavoice-whisper-small-onnx`)

[![Dataset](https://img.shields.io/badge/HF%20Dataset-ridloabelian%2Fnusavoice--bench-blue)](https://huggingface.co/datasets/ridloabelian/nusavoice-bench)
[![Model](https://img.shields.io/badge/HF%20Model-ridloabelian%2Fnusavoice--whisper--small--onnx-green)](https://huggingface.co/ridloabelian/nusavoice-whisper-small-onnx)
[![Playground](https://img.shields.io/badge/HF%20Space-nusavoice--playground-purple)](https://huggingface.co/spaces/ridloabelian/nusavoice-playground)

**NusaVoice v1.0** adalah model *Automatic Speech Recognition* (**ASR**) & *Inverse Text Normalization* (**ITN**) Bahasa Indonesia dan *code-switching* Indonesia–Inggris (*Jaksel tech*) berbasis **`openai/whisper-small` (`MIT`)** yang diekspor ke graf **MatMul-QUInt8 ONNX** tanpa sidecar eksternal (`encoder_model_quantized.onnx` `93.5 MB` + `decoder_model_quantized.onnx` `300.23 MB`) sehingga berjalan **100% di Browser WebAssembly (WASM)** maupun Python CPU murni (`numpy` + `onnxruntime`) tanpa PyTorch/SciPy/librosa.

---

## Ringkasan Benchmark (`n = 560` Klip Unseen)

Dilatih di Google Colab Tesla T4 (`2` epoch, `200` step, `lr=3e-5`, waktu training `414.4s`; `val_loss` Epoch 1 `0.3168` → Epoch 2 `0.2973`) pada `1,300` klip domain clean-room (`facebook/mms-tts-ind` + `mms-tts-eng`, 20 profil pembicara virtual, RIR, noise babble/pink, dan band-pass telepon 300–3400 Hz) + `300` klip jangkar suara manusia asli `google/fleurs` (`id_id`).

| Suite Uji (`n = 560`) | Count | Base `norm_wer` | NusaVoice `norm_wer` | Base `formatted_wer` | NusaVoice `formatted_wer` | Base Entity ITN Recall | NusaVoice Entity ITN Recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`test_clean_financial_gov`** | 120 | 65.56% | **14.29%** | 77.97% | **16.74%** | 9.38% | **85.42%** |
| **`test_codeswitch_jaksel_tech`** | 120 | 77.28% | **15.76%** | 88.33% | **17.10%** | 8.64% | **91.64%** |
| **`test_noisy_telephony_umkm`** | 120 | 70.34% | **21.00%** | 83.97% | **23.96%** | 4.31% | **99.24%** |
| **`test_real_human_fleurs`** (`id_id`) | 200 | 17.23% | 18.68% | 26.48% | **24.93%** | — | — |
| **Domain Suites (`overall_domain`)** | 360 | 70.91% | **16.83%** | 83.27% | **19.07%** | 7.54% | **91.65%** |
| **Overall (`n = 560`)** | 560 | 53.98% | **17.41%** | 64.71% | **20.99%** | 7.54% | **91.65%** |

### Paritas Pure-NumPy STFT & CPU QUInt8 ONNX (`60` Klip Probe)
- **Pure-NumPy STFT vs `WhisperFeatureExtractor`:** `max_abs_diff = 2.068e-05`
- **FP32 ONNX vs PyTorch Logits:** Encoder `8.278e-04`, Decoder `2.670e-05`
- **CPU 60-Klip QUInt8 ONNX vs PyTorch FP32:** `norm_wer = 15.97%` vs `16.34%`, `formatted_wer = 19.54%` vs `19.86%`, `entity_itn_recall = 93.38%`

---

## Audit Kebocoran Dataset (`ridloabelian/nusavoice-bench`)
- Total klip domain sintetis clean-room: `1,810` (`7.634` jam audio `16 kHz`, rata-rata `15.184s` / klip)
- `cross_split_issuer_overlap_count = 0`
- `cross_split_item_overlap_count = 0`
- `cross_split_transcript_overlap_count = 0`
- `train_test_speaker_overlap_count = 0`
- `synthetic_pii_only = true`

---

## Struktur Repositori

- `src/nusavoice/` — Modul `templates.py`, `audio_dsp.py`, `metrics.py`
- `scripts/build_dataset.py` — Generator & audit zero-leakage `nusavoice-bench`
- `colab_jobs/phase1_nusavoice_whisper.py` — Pipeline Colab TTS, FLEURS anchor, training & ekspor ONNX QUInt8
- `space_playground/` — Aplikasi statis 100% WebAssembly ONNX playground (`index.html`, `app.js`, 12 sampel `.wav`)
- `logs/nusavoice_training.ipynb` — Notebook rekaman log & metrik training Google Colab T4

## Uji Lokal & Pemaketan

```bash
pip install -e ".[dev]"
python -m compileall -q src scripts tests
pytest -v
```

## Lisensi & Ekosistem Terkait
**MIT License** — Seluruh kode, bobot ONNX `NusaVoice v1.0`, dan dataset `nusavoice-bench`.

- **Unified SDK & Pipeline:** [github.com/ridloabelian/nusastack](https://github.com/ridloabelian/nusastack) · [github.com/ridloabelian/nusastack-starter-kit](https://github.com/ridloabelian/nusastack-starter-kit)
