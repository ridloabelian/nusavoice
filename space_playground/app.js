/* NusaVoice v1.0 — 100% Browser WASM Whisper-Small ONNX ASR & ITN Playground */
(function () {
  "use strict";

  const CACHE_NAME = "nusavoice-onnx-v1";
  const MODEL_REPO_BASE = "https://huggingface.co/ridloabelian/nusavoice-whisper-small-onnx/resolve/main/";
  const SAMPLE_RATE = 16000;
  const N_FFT = 400;
  const HOP_LENGTH = 160;
  const N_MELS = 80;
  const N_BINS = 201; // N_FFT / 2 + 1
  const N_SAMPLES = 480000; // 30s * 16000
  const N_FRAMES = 3000; // N_SAMPLES / HOP_LENGTH

  const SPECS = {
    voiceConfig: { file: "voice_config.json", label: "Voice Config & Mel Filters", sha256: "23cbc78cb90b94233f73b1f9678271dbcf6f0613a0c5a877f5ed558595113ddb" },
    encoder: { file: "onnx/encoder_model_quantized.onnx", label: "Whisper Encoder QUInt8 ONNX", sha256: "76964fe5143b43660470c9ec3c5416906bb5ed20c5d8e44a818e0e431eda6fce" },
    decoder: { file: "onnx/decoder_model_quantized.onnx", label: "Whisper Decoder QUInt8 ONNX", sha256: "f8bd17bdfe2582059bdc8064160ac8fe43c32e5a2e69651452bfd62710f790b3" },
  };

  const $ = (id) => document.getElementById(id);

  let encoderSession = null;
  let decoderSession = null;
  let voiceConfig = null;
  let stftTables = null;
  let byteDecoderMap = null;
  let currentAudio16k = null;
  let currentAudioUrl = null;
  let samples = [];
  let activeSplit = "all";
  let activeIdx = 0;
  let mediaRecorder = null;
  let recordChunks = [];
  let recordTimerId = null;
  let recordStartMs = 0;

  function setStatus(text, state = "loading") {
    $("status-text").textContent = text;
    const dot = $("status-dot");
    dot.className = "dot" + (state === "ready" ? " ready" : state === "error" ? " error" : "");
  }

  function escapeHtml(s) {
    return String(s || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function pct(v) {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
    return `${(Number(v) * 100).toFixed(2)}%`;
  }

  function deltaCell(base, ft, lowerIsBetter = true) {
    if (base === null || base === undefined || ft === null || ft === undefined) return "<td>—</td>";
    const diff = (Number(ft) - Number(base)) * 100;
    const improved = lowerIsBetter ? diff <= 0 : diff >= 0;
    const sign = diff > 0 ? "+" : "";
    return `<td class="${improved ? "delta-pos" : "delta-neg"}">${sign}${diff.toFixed(2)} pp</td>`;
  }

  async function sha256Hex(buffer) {
    const hash = await crypto.subtle.digest("SHA-256", buffer);
    return Array.from(new Uint8Array(hash))
      .map((b) => b.toString(16).padStart(2, "0"))
      .join("");
  }

  async function fetchVerifiedAsset(spec) {
    const url = MODEL_REPO_BASE + spec.file;
    const expectedSha = (spec.sha256 || "").trim().toLowerCase();
    let cache = null;
    try {
      cache = await caches.open(CACHE_NAME);
      const cached = await cache.match(url);
      if (cached) {
        const buf = await cached.arrayBuffer();
        const got = await sha256Hex(buf);
        if (!expectedSha || got === expectedSha) {
          return { buf, sha256: got };
        }
        await cache.delete(url);
      }
    } catch (_) {}

    setStatus(`Mengunduh ${spec.label} dari Hugging Face Hub & menghitung SHA-256...`);
    const resp = await fetch(url);
    if (!resp.ok) throw new Error(`HTTP ${resp.status} untuk ${spec.file}`);
    const buf = await resp.arrayBuffer();
    const got = await sha256Hex(buf);
    if (expectedSha && got !== expectedSha) {
      throw new Error(`SHA-256 mismatch pada ${spec.file}: ${got.slice(0, 12)} != ${expectedSha.slice(0, 12)}`);
    }
    if (cache) {
      try {
        await cache.put(url, new Response(buf.slice(0)));
      } catch (_) {}
    }
    return { buf, sha256: got };
  }

  function buildStftTables() {
    // Periodic Hann window matching torch.hann_window(400, periodic=True)
    const cosWin = new Float64Array(N_BINS * N_FFT);
    const sinWin = new Float64Array(N_BINS * N_FFT);
    const hann = new Float64Array(N_FFT);
    for (let n = 0; n < N_FFT; n++) {
      hann[n] = 0.5 * (1.0 - Math.cos((2.0 * Math.PI * n) / N_FFT));
    }
    for (let k = 0; k < N_BINS; k++) {
      const base = k * N_FFT;
      const w0 = (2.0 * Math.PI * k) / N_FFT;
      for (let n = 0; n < N_FFT; n++) {
        const angle = w0 * n;
        cosWin[base + n] = hann[n] * Math.cos(angle);
        sinWin[base + n] = hann[n] * Math.sin(angle);
      }
    }
    return { cosWin, sinWin };
  }

  function buildGpt2ByteDecoder() {
    const bs = [];
    for (let c = "!".charCodeAt(0); c <= "~".charCodeAt(0); c++) bs.push(c);
    for (let c = "¡".charCodeAt(0); c <= "¬".charCodeAt(0); c++) bs.push(c);
    for (let c = "®".charCodeAt(0); c <= "ÿ".charCodeAt(0); c++) bs.push(c);
    const cs = bs.slice();
    let n = 0;
    for (let b = 0; b < 256; b++) {
      if (!bs.includes(b)) {
        bs.push(b);
        cs.push(256 + n);
        n += 1;
      }
    }
    const map = new Map();
    for (let i = 0; i < bs.length; i++) {
      map.set(String.fromCharCode(cs[i]), bs[i]);
    }
    return map;
  }

  function flattenMelFilters(melFilters201x80) {
    const flat = new Float64Array(N_BINS * N_MELS);
    if (melFilters201x80.length === N_MELS && melFilters201x80[0].length === N_BINS) {
      for (let m = 0; m < N_MELS; m++) {
        for (let k = 0; k < N_BINS; k++) flat[k * N_MELS + m] = Number(melFilters201x80[m][k]);
      }
      return flat;
    }
    for (let k = 0; k < N_BINS; k++) {
      const row = melFilters201x80[k];
      for (let m = 0; m < N_MELS; m++) flat[k * N_MELS + m] = Number(row[m]);
    }
    return flat;
  }

  function computeWhisperLogMel(audio16k, melFlat) {
    if (!stftTables) stftTables = buildStftTables();
    const { cosWin, sinWin } = stftTables;

    // Pad or truncate to 480,000 samples (30s @ 16kHz)
    const x480 = new Float64Array(N_SAMPLES);
    const copyLen = Math.min(audio16k.length, N_SAMPLES);
    for (let i = 0; i < copyLen; i++) x480[i] = audio16k[i];

    // Reflect pad 200 samples on both sides -> 480,400 samples
    const padHalf = N_FFT >> 1; // 200
    const padded = new Float64Array(N_SAMPLES + N_FFT);
    for (let i = 0; i < padHalf; i++) padded[i] = x480[padHalf - i];
    padded.set(x480, padHalf);
    for (let i = 0; i < padHalf; i++) padded[padHalf + N_SAMPLES + i] = x480[N_SAMPLES - 2 - i];

    const melSpec = new Float64Array(N_MELS * N_FRAMES);
    const power = new Float64Array(N_BINS);
    const activePadEnd = padHalf + copyLen;

    for (let t = 0; t < N_FRAMES; t++) {
      const start = t * HOP_LENGTH;
      if (start >= activePadEnd) {
        // Pure zero-padded tail -> all bins have power 0
        continue;
      }
      for (let k = 0; k < N_BINS; k++) {
        const wBase = k * N_FFT;
        let re = 0.0;
        let im = 0.0;
        for (let n = 0; n < N_FFT; n++) {
          const s = padded[start + n];
          re += s * cosWin[wBase + n];
          im -= s * sinWin[wBase + n];
        }
        power[k] = re * re + im * im;
      }
      for (let k = 0; k < N_BINS; k++) {
        const p = power[k];
        if (p === 0.0) continue;
        const mBase = k * N_MELS;
        for (let m = 0; m < N_MELS; m++) {
          const w = melFlat[mBase + m];
          if (w !== 0.0) melSpec[m * N_FRAMES + t] += p * w;
        }
      }
    }

    const logSpec = new Float64Array(N_MELS * N_FRAMES);
    let maxLog = -Infinity;
    for (let i = 0; i < logSpec.length; i++) {
      const v = Math.log10(Math.max(melSpec[i], 1e-10));
      logSpec[i] = v;
      if (v > maxLog) maxLog = v;
    }

    const floorVal = maxLog - 8.0;
    const out = new Float32Array(N_MELS * N_FRAMES);
    for (let i = 0; i < out.length; i++) {
      const clamped = Math.max(logSpec[i], floorVal);
      out[i] = (clamped + 4.0) * 0.25;
    }
    return out;
  }

  function decodeGpt2Bpe(tokenIds, cfg) {
    if (!byteDecoderMap) byteDecoderMap = buildGpt2ByteDecoder();
    const eosId = Number(cfg.eos_token_id ?? 50257);
    const idToToken = cfg.id_to_token || [];
    let joined = "";
    for (const tid of tokenIds) {
      if (tid === eosId || tid >= 50257) continue;
      const piece = idToToken[tid];
      if (piece) joined += piece;
    }
    const bytes = [];
    for (const ch of joined) {
      const b = byteDecoderMap.get(ch);
      if (b !== undefined) bytes.push(b);
    }
    const raw = new TextDecoder("utf-8", { fatal: false }).decode(new Uint8Array(bytes));
    return raw.replace(/\s+/g, " ").trim();
  }

  async function decodeAudioBufferTo16k(arrayBuffer) {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    const ctx = new AudioCtx();
    try {
      const decoded = await ctx.decodeAudioData(arrayBuffer.slice(0));
      const numCh = decoded.numberOfChannels;
      const len = decoded.length;
      const mono = new Float32Array(len);
      for (let c = 0; c < numCh; c++) {
        const ch = decoded.getChannelData(c);
        for (let i = 0; i < len; i++) mono[i] += ch[i] / numCh;
      }
      if (decoded.sampleRate === SAMPLE_RATE) return mono;

      const targetLen = Math.max(1, Math.round((len * SAMPLE_RATE) / decoded.sampleRate));
      if (typeof OfflineAudioContext !== "undefined") {
        const off = new OfflineAudioContext(1, targetLen, SAMPLE_RATE);
        const buf = off.createBuffer(1, len, decoded.sampleRate);
        buf.copyToChannel(mono, 0);
        const src = off.createBufferSource();
        src.buffer = buf;
        src.connect(off.destination);
        src.start(0);
        const rendered = await off.startRendering();
        return rendered.getChannelData(0).slice();
      }
      // Fallback linear interpolation if OfflineAudioContext is unavailable
      const out = new Float32Array(targetLen);
      const ratio = (len - 1) / Math.max(1, targetLen - 1);
      for (let i = 0; i < targetLen; i++) {
        const pos = i * ratio;
        const lo = Math.floor(pos);
        const hi = Math.min(len - 1, lo + 1);
        const frac = pos - lo;
        out[i] = mono[lo] * (1 - frac) + mono[hi] * frac;
      }
      return out;
    } finally {
      await ctx.close().catch(() => {});
    }
  }

  function extractKeyEntitiesForDisplay(text) {
    const pats = [
      /\bRp\d{1,3}(?:\.\d{3})+\b/g,
      /\b(?:QRIS|NPWP|BPJS|PPN|PPh 21|PPh 23|SKRD|OJK|UMKM|BI-FAST|KTP|NIK)\b/g,
      /\b\d+(?:,\d+)?%/g,
    ];
    const found = [];
    for (const re of pats) {
      const matches = (text || "").match(re);
      if (matches) {
        for (const m of matches) {
          if (!found.includes(m)) found.push(m);
        }
      }
    }
    return found;
  }

  function setActiveAudio(audio16k, objectUrl, label) {
    currentAudio16k = audio16k;
    if (currentAudioUrl) URL.revokeObjectURL(currentAudioUrl);
    currentAudioUrl = objectUrl;
    $("audio-player").src = objectUrl;
    const durSec = (audio16k.length / SAMPLE_RATE).toFixed(2);
    $("audio-info").textContent = `${label} · ${durSec}s · ${audio16k.length} samples @ 16kHz`;
    $("transcribe-btn").disabled = !(encoderSession && decoderSession && currentAudio16k);
  }

  async function runWasmTranscription() {
    if (!encoderSession || !decoderSession || !voiceConfig || !currentAudio16k) return;
    const btn = $("transcribe-btn");
    btn.disabled = true;
    btn.textContent = "Menjalankan WASM...";
    try {
      const t0 = performance.now();
      const logMel = computeWhisperLogMel(currentAudio16k, voiceConfig._melFlat);
      const tStft = performance.now();

      const featTensor = new ort.Tensor("float32", logMel, [1, N_MELS, N_FRAMES]);
      const encOutMap = await encoderSession.run({ input_features: featTensor });
      const encHidden = encOutMap.last_hidden_state || Object.values(encOutMap)[0];
      const tEnc = performance.now();

      const promptIds = (voiceConfig.prompt_ids || [50258, 50275, 50359, 50363]).map(Number);
      const tokens = promptIds.slice();
      const eosId = Number(voiceConfig.eos_token_id ?? 50257);
      const maxNew = Number(voiceConfig.max_new_tokens ?? 160);
      const suppressSet = voiceConfig._suppressSet;
      const beginSuppress = voiceConfig._beginSuppress;

      for (let step = 0; step < maxNew; step++) {
        const idsBigInt = new BigInt64Array(tokens.length);
        for (let i = 0; i < tokens.length; i++) idsBigInt[i] = BigInt(tokens[i]);
        const idsTensor = new ort.Tensor("int64", idsBigInt, [1, tokens.length]);
        const decOutMap = await decoderSession.run({
          input_ids: idsTensor,
          encoder_hidden_states: encHidden,
        });
        const logitsTensor = decOutMap.logits || Object.values(decOutMap)[0];
        const logitsData = logitsTensor.data;
        const vocabSize = logitsTensor.dims[2];
        const offset = (tokens.length - 1) * vocabSize;

        let bestId = 0;
        let bestVal = -Infinity;
        for (let v = 0; v < vocabSize; v++) {
          if (suppressSet.has(v)) continue;
          if (step === 0 && beginSuppress.has(v)) continue;
          const score = logitsData[offset + v];
          if (score > bestVal) {
            bestVal = score;
            bestId = v;
          }
        }
        if (bestId === eosId) break;
        tokens.push(bestId);
      }
      const tDec = performance.now();

      const genTokens = tokens.slice(promptIds.length);
      const text = decodeGpt2Bpe(genTokens, voiceConfig);
      $("wasm-transcript").textContent = text || "(Tidak ada teks terdeteksi)";
      $("wasm-transcript").classList.remove("muted-text");
      $("wasm-meta").textContent =
        `STFT: ${Math.round(tStft - t0)} ms | Enc: ${Math.round(tEnc - tStft)} ms | Dec (${genTokens.length} tok): ${Math.round(tDec - tEnc)} ms | Total: ${Math.round(tDec - t0)} ms`;

      const ents = extractKeyEntitiesForDisplay(text);
      $("wasm-entities").innerHTML = ents.length
        ? ents.map((e) => `<span class="tag ent">${escapeHtml(e)}</span>`).join("")
        : `<span class="tag">Tidak ada entitas ITN terdeteksi</span>`;
    } catch (err) {
      console.error(err);
      setStatus(`Error WASM inference: ${err.message}`, "error");
    } finally {
      btn.disabled = false;
      btn.textContent = "Transkrip via ONNX WASM";
    }
  }

  async function loadShowcaseAudioClip(item) {
    try {
      const resp = await fetch(`./samples/${item.audio_filename}`);
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const buf = await resp.arrayBuffer();
      const wav16k = await decodeAudioBufferTo16k(buf);
      const blobUrl = URL.createObjectURL(new Blob([buf], { type: "audio/wav" }));
      setActiveAudio(wav16k, blobUrl, item.id);
    } catch (err) {
      $("audio-info").textContent = `Audio showcase ${item.audio_filename} belum tersedia (${err.message})`;
    }
  }

  function renderScores(el, sc) {
    if (!sc) { el.innerHTML = ""; return; }
    const items = [
      [`Norm WER ${pct(sc.norm_wer)}`, Number(sc.norm_wer) <= 0.12],
      [`Norm CER ${pct(sc.norm_cer)}`, Number(sc.norm_cer) <= 0.06],
      [`Fmt WER ${pct(sc.formatted_wer)}`, Number(sc.formatted_wer) <= 0.15],
    ];
    if (sc.entity_itn_recall !== null && sc.entity_itn_recall !== undefined) {
      items.push([`ITN Recall ${pct(sc.entity_itn_recall)}`, Number(sc.entity_itn_recall) >= 0.85]);
    }
    el.innerHTML = items.map(([lbl, ok]) => `<span class="tag ${ok ? "ok" : "bad"}">${escapeHtml(lbl)}</span>`).join("");
  }

  function renderSample() {
    const visible = samples
      .map((s, i) => ({ s, i }))
      .filter((x) => activeSplit === "all" || x.s.split === activeSplit)
      .map((x) => x.i);
    if (!visible.length) return;
    if (!visible.includes(activeIdx)) activeIdx = visible[0];

    $("sample-pills").innerHTML = visible
      .map((idx) => {
        const s = samples[idx];
        return `<button type="button" class="pill ${idx === activeIdx ? "active" : ""}" data-idx="${idx}">${escapeHtml(s.id)} · ${escapeHtml(s.split)}</button>`;
      })
      .join("");
    Array.from($("sample-pills").children).forEach((btn) => {
      btn.addEventListener("click", () => {
        activeIdx = Number(btn.dataset.idx);
        renderSample();
      });
    });

    const item = samples[activeIdx];
    $("sample-meta").textContent =
      `ID: ${item.id} | Split: ${item.split} | Profil: ${item.acoustic_profile} | Speaker: spk_${String(item.speaker_id).padStart(2, "0")} | Issuer: ${item.issuer}`;
    $("gt-text").textContent = item.ground_truth || "";
    $("gt-entities").innerHTML = (item.target_entities || [])
      .map((e) => `<span class="tag ent">${escapeHtml(e)}</span>`)
      .join("");
    $("base-text").textContent = item.base_transcript || "(Belum dievaluasi)";
    renderScores($("base-badges"), item.base_scores);
    $("base-entities").innerHTML = (item.base_scores?.matched_entities || [])
      .map((e) => `<span class="tag ok">${escapeHtml(e)}</span>`)
      .join("");
    $("ft-text").textContent = item.nusavoice_transcript || "(Belum dievaluasi)";
    renderScores($("ft-badges"), item.nusavoice_scores);
    $("ft-entities").innerHTML = (item.nusavoice_scores?.matched_entities || [])
      .map((e) => `<span class="tag ok">${escapeHtml(e)}</span>`)
      .join("");

    loadShowcaseAudioClip(item);
  }

  function renderTables(metrics) {
    if (!metrics || !metrics.base || !metrics.finetuned) return;
    const bo = metrics.base.overall;
    const fo = metrics.finetuned.overall;
    const bod = metrics.base.overall_domain || bo;
    const fod = metrics.finetuned.overall_domain || fo;
    const rows = [
      ["Normalized WER (All 560 Clips)", bo.norm_wer, fo.norm_wer, true],
      ["Normalized CER (All 560 Clips)", bo.norm_cer, fo.norm_cer, true],
      ["Formatted WER (Case + Punct + IDR ITN)", bo.formatted_wer, fo.formatted_wer, true],
      ["ITN Entity Recall (360 Domain Clips)", bod.entity_itn_recall, fod.entity_itn_recall, false],
    ];
    $("bench-overall-table").innerHTML = rows
      .map(([lbl, bv, fv, lower]) => `<tr><td>${lbl}</td><td>${pct(bv)}</td><td><strong>${pct(fv)}</strong></td>${deltaCell(bv, fv, lower)}</tr>`)
      .join("");

    const splits = Object.keys(metrics.finetuned.per_split || {});
    $("bench-split-table").innerHTML = splits
      .map((sp) => {
        const b = metrics.base.per_split[sp];
        const f = metrics.finetuned.per_split[sp];
        return `<tr>
          <td><code>${escapeHtml(sp)}</code></td>
          <td>${f.count}</td>
          <td>${pct(b.norm_wer)}</td>
          <td><strong>${pct(f.norm_wer)}</strong></td>
          <td>${pct(b.formatted_wer)}</td>
          <td><strong>${pct(f.formatted_wer)}</strong></td>
          <td>${pct(b.entity_itn_recall)}</td>
          <td><strong>${pct(f.entity_itn_recall)}</strong></td>
        </tr>`;
      })
      .join("");

    const op = metrics.onnx_parity || {};
    const pt60 = op.pytorch_probe?.overall || {};
    const oq60 = op.onnx_quint8_probe?.overall || {};
    const onnxRows = [
      ["Pure-NumPy vs HF STFT Max Abs Diff", op.stft_max_abs_diff !== undefined ? Number(op.stft_max_abs_diff).toExponential(3) : "—"],
      ["FP32 ONNX vs PyTorch Decoder Logit Max Diff", op.fp32_decoder_max_diff !== undefined ? Number(op.fp32_decoder_max_diff).toExponential(3) : "—"],
      ["Encoder / Decoder QUInt8 ONNX Size", `${op.encoder_quint8_mb ?? "—"} MB / ${op.decoder_quint8_mb ?? "—"} MB`],
      ["60-Clip Exact String Agreement vs PyTorch", pct(op.exact_string_agreement_vs_pytorch)],
      ["60-Clip PyTorch vs QUInt8 ONNX Norm WER", `${pct(pt60.norm_wer)} vs ${pct(oq60.norm_wer)}`],
      ["60-Clip PyTorch vs QUInt8 ONNX Fmt WER", `${pct(pt60.formatted_wer)} vs ${pct(oq60.formatted_wer)}`],
    ];
    $("bench-onnx-table").innerHTML = onnxRows
      .map(([k, v]) => `<tr><td>${k}</td><td><code>${escapeHtml(v)}</code></td></tr>`)
      .join("");
  }

  function setupMicAndUpload() {
    const recBtn = $("record-btn");
    const stopBtn = $("stop-record-btn");

    recBtn.addEventListener("click", async () => {
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        setStatus("Browser tidak mendukung perekaman mikrofon (getUserMedia).", "error");
        return;
      }
      try {
        const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
        recordChunks = [];
        mediaRecorder = new MediaRecorder(stream);
        mediaRecorder.ondataavailable = (ev) => {
          if (ev.data && ev.data.size > 0) recordChunks.push(ev.data);
        };
        mediaRecorder.onstop = async () => {
          clearInterval(recordTimerId);
          stream.getTracks().forEach((t) => t.stop());
          const blob = new Blob(recordChunks, { type: mediaRecorder.mimeType || "audio/webm" });
          const buf = await blob.arrayBuffer();
          const wav16k = await decodeAudioBufferTo16k(buf);
          setActiveAudio(wav16k, URL.createObjectURL(blob), "Rekaman Mikrofon");
          recBtn.disabled = false;
          stopBtn.disabled = true;
        };
        mediaRecorder.start();
        recordStartMs = Date.now();
        recBtn.disabled = true;
        stopBtn.disabled = false;
        $("record-timer").textContent = "00:00";
        recordTimerId = setInterval(() => {
          const sec = Math.floor((Date.now() - recordStartMs) / 1000);
          $("record-timer").textContent = `${String(Math.floor(sec / 60)).padStart(2, "0")}:${String(sec % 60).padStart(2, "0")}`;
        }, 250);
      } catch (err) {
        setStatus(`Izin mikrofon ditolak / gagal: ${err.message}`, "error");
      }
    });

    stopBtn.addEventListener("click", () => {
      if (mediaRecorder && mediaRecorder.state !== "inactive") {
        mediaRecorder.stop();
      }
    });

    $("audio-upload").addEventListener("change", async (ev) => {
      const file = ev.target.files?.[0];
      if (!file) return;
      try {
        const buf = await file.arrayBuffer();
        const wav16k = await decodeAudioBufferTo16k(buf);
        setActiveAudio(wav16k, URL.createObjectURL(file), file.name);
      } catch (err) {
        setStatus(`Gagal membaca berkas audio: ${err.message}`, "error");
      }
    });

    $("transcribe-btn").addEventListener("click", runWasmTranscription);
  }

  async function initData() {
    let metrics = null;
    try {
      const mResp = await fetch("./data/eval_metrics.json");
      if (mResp.ok) {
        metrics = await mResp.json();
        renderTables(metrics);
        const cks = metrics.onnx_checksums || {};
        if (cks["voice_config.json"]) SPECS.voiceConfig.sha256 = cks["voice_config.json"];
        if (cks["onnx/encoder_model_quantized.onnx"]) SPECS.encoder.sha256 = cks["onnx/encoder_model_quantized.onnx"];
        if (cks["onnx/decoder_model_quantized.onnx"]) SPECS.decoder.sha256 = cks["onnx/decoder_model_quantized.onnx"];
      }
    } catch (_) {}

    try {
      const sResp = await fetch("./data/showcase_samples.json");
      if (sResp.ok) {
        samples = await sResp.json();
        const splits = ["all", ...Array.from(new Set(samples.map((s) => s.split)))];
        $("split-filter").innerHTML = splits
          .map((sp) => `<button type="button" class="pill ${sp === "all" ? "active" : ""}" data-sp="${escapeHtml(sp)}">${sp === "all" ? `Semua (${samples.length})` : escapeHtml(sp)}</button>`)
          .join("");
        Array.from($("split-filter").children).forEach((btn) => {
          btn.addEventListener("click", () => {
            activeSplit = btn.dataset.sp;
            Array.from($("split-filter").children).forEach((b) => b.classList.toggle("active", b === btn));
            renderSample();
          });
        });
        renderSample();
      }
    } catch (_) {}

    return metrics;
  }

  async function initOnnxRuntime() {
    try {
      if (typeof ort === "undefined") {
        throw new Error("ONNX Runtime Web belum termuat");
      }
      const cfgAsset = await fetchVerifiedAsset(SPECS.voiceConfig);
      voiceConfig = JSON.parse(new TextDecoder().decode(cfgAsset.buf));
      voiceConfig._melFlat = flattenMelFilters(voiceConfig.mel_filters);
      voiceConfig._suppressSet = new Set((voiceConfig.suppress_tokens || []).map(Number));
      voiceConfig._beginSuppress = new Set((voiceConfig.begin_suppress_tokens || [220, 50257]).map(Number));

      const [encAsset, decAsset] = await Promise.all([
        fetchVerifiedAsset(SPECS.encoder),
        fetchVerifiedAsset(SPECS.decoder),
      ]);

      setStatus("Mengompilasi sesi ONNX Runtime Web WASM (Encoder & Decoder)...");
      ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 2) : 1;

      const sessOpts = { executionProviders: ["wasm"], graphOptimizationLevel: "all" };
      [encoderSession, decoderSession] = await Promise.all([
        ort.InferenceSession.create(new Uint8Array(encAsset.buf), sessOpts),
        ort.InferenceSession.create(new Uint8Array(decAsset.buf), sessOpts),
      ]);

      $("sha-badge").textContent =
        `SHA-256 enc:${encAsset.sha256.slice(0, 10)}… dec:${decAsset.sha256.slice(0, 10)}…`;
      setStatus("Siap · ONNX WASM & SHA-256 terverifikasi · 100% Lokal di Browser", "ready");
      if (currentAudio16k) $("transcribe-btn").disabled = false;
    } catch (err) {
      console.error(err);
      setStatus(`Model ONNX belum tersedia / gagal dimuat (${err.message})`, "error");
    }
  }

  window.addEventListener("DOMContentLoaded", async () => {
    setupMicAndUpload();
    await initData();
    await initOnnxRuntime();
  });
})();
