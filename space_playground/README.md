---
title: NusaVoice v1.0 Playground
emoji: 🎙️
colorFrom: indigo
colorTo: green
sdk: static
app_file: index.html
pinned: false
license: mit
short_description: Indonesian Whisper ONNX WASM ASR & ITN Playground
---

# NusaVoice v1.0 — Indonesian Speech-to-Text & ITN WASM Playground

100% client-side browser ASR & Inverse Text Normalization (ITN) powered by [`ridloabelian/nusavoice-whisper-small-onnx`](https://huggingface.co/ridloabelian/nusavoice-whisper-small-onnx) (`openai/whisper-small` fine-tuned on `ridloabelian/nusavoice-bench` + `google/fleurs` Indonesian, quantized `QUInt8` ONNX).

- **Zero server GPU**: Web Audio `16kHz` resampling + pure-JS 400-pt STFT & Slaney mel filterbank + ONNX Runtime Web WASM greedy decode
- **Web Crypto SHA-256 verification** on cached & downloaded model artifacts
- **Side-by-side benchmark**: Untuned `openai/whisper-small` vs Fine-Tuned `NusaVoice v1.0` across 4 unseen test suites (`n = 560`) and 12 interactive showcase `.wav` clips
