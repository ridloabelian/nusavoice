"""Pure-NumPy audio DSP augmentation & Whisper log-mel feature extractor (no librosa/torchaudio)."""

from __future__ import annotations

import io
import wave
from pathlib import Path
from typing import Any

import numpy as np

SAMPLE_RATE = 16000
N_FFT = 400
HOP_LENGTH = 160
N_MELS = 80
CHUNK_LENGTH_SEC = 30
N_SAMPLES = SAMPLE_RATE * CHUNK_LENGTH_SEC  # 480000
N_FRAMES = N_SAMPLES // HOP_LENGTH  # 3000


def _build_speaker_profiles() -> list[dict[str, Any]]:
    # 20 virtual speaker profiles spanning pitch/speed perturbation in [0.91, 1.10]
    pitches = [
        0.91, 0.93, 0.95, 0.96, 0.98, 0.99, 1.00, 1.02, 1.04, 1.06,
        1.08, 1.10, 0.92, 0.94, 0.97, 1.05, 0.92, 1.03, 0.96, 1.09,
    ]
    speeds = [
        0.95, 1.02, 0.97, 1.04, 0.93, 1.06, 1.00, 0.96, 1.05, 0.94,
        1.03, 0.98, 1.07, 0.92, 1.08, 0.99, 0.94, 1.06, 1.01, 0.95,
    ]
    tilts = [
        -1.8, -1.2, -0.8, -0.5, 0.0, 0.4, 0.0, 0.8, 1.2, 1.6,
        1.8, 2.0, -1.5, -1.0, -0.4, 1.4, -1.3, 1.0, -0.6, 1.7,
    ]
    return [
        {
            "speaker_id": idx,
            "name": f"spk_{idx:02d}",
            "pitch_factor": pitches[idx],
            "speed_factor": speeds[idx],
            "tilt_db": tilts[idx],
        }
        for idx in range(20)
    ]


SPEAKER_PROFILES: list[dict[str, Any]] = _build_speaker_profiles()


def peak_normalize(audio: np.ndarray, target_peak: float = 0.92) -> np.ndarray:
    """Peak-normalize waveform to float32 in [-1.0, 1.0]."""
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    if x.size == 0:
        return x
    peak = float(np.max(np.abs(x)))
    if peak > 1e-8:
        x = x * (target_peak / peak)
    return np.clip(x, -1.0, 1.0).astype(np.float32)


def rms_normalize_segment(audio: np.ndarray, target_rms: float = 0.12) -> np.ndarray:
    """Normalize segment RMS loudness before multi-language crossfading."""
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    if x.size == 0:
        return x
    rms = float(np.sqrt(np.mean(x * x)))
    if rms > 1e-6:
        x = x * (target_rms / rms)
    peak = float(np.max(np.abs(x)))
    if peak > 0.95:
        x = x * (0.95 / peak)
    return x.astype(np.float32)


def trim_silence(
    audio: np.ndarray,
    sr: int = SAMPLE_RATE,
    threshold_db: float = -42.0,
    pad_ms: int = 25,
) -> np.ndarray:
    """Trim leading and trailing low-energy silence while retaining short padding."""
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    if x.size == 0:
        return x
    peak = float(np.max(np.abs(x)))
    if peak < 1e-7:
        return x
    thresh = peak * (10.0 ** (threshold_db / 20.0))
    active = np.flatnonzero(np.abs(x) >= thresh)
    if active.size == 0:
        return x
    pad = int(sr * pad_ms / 1000)
    start = max(0, int(active[0]) - pad)
    end = min(x.size, int(active[-1]) + 1 + pad)
    return x[start:end].astype(np.float32)


def crossfade_segments(
    segments: list[np.ndarray],
    sr: int = SAMPLE_RATE,
    crossfade_ms: int = 25,
) -> np.ndarray:
    """Concatenate 1D float32 segments with smooth cosine crossfades."""
    valid = [np.asarray(s, dtype=np.float32).reshape(-1) for s in segments if np.asarray(s).size > 0]
    if not valid:
        return np.zeros(0, dtype=np.float32)
    out = valid[0].copy()
    xfade_len = max(1, int(sr * crossfade_ms / 1000))
    for nxt in valid[1:]:
        n = min(xfade_len, out.size // 2, nxt.size // 2)
        if n <= 1:
            out = np.concatenate([out, nxt])
            continue
        t = np.linspace(0.0, np.pi * 0.5, n, dtype=np.float32)
        fade_out = np.cos(t) ** 2
        fade_in = np.sin(t) ** 2
        overlap = out[-n:] * fade_out + nxt[:n] * fade_in
        out = np.concatenate([out[:-n], overlap, nxt[n:]])
    return out.astype(np.float32)


def resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int = SAMPLE_RATE) -> np.ndarray:
    """Bandlimited FFT resampling from orig_sr to target_sr."""
    x = np.asarray(audio, dtype=np.float64).reshape(-1)
    if orig_sr == target_sr or x.size == 0:
        return x.astype(np.float32)
    target_len = max(1, int(round(x.size * target_sr / float(orig_sr))))
    spec = np.fft.rfft(x)
    out_spec = np.zeros(target_len // 2 + 1, dtype=np.complex128)
    n_copy = min(spec.size, out_spec.size)
    out_spec[:n_copy] = spec[:n_copy]
    if target_len % 2 == 0 and target_len // 2 < spec.size and target_len // 2 < out_spec.size:
        out_spec[-1] = out_spec[-1].real
    y = np.fft.irfft(out_spec, n=target_len) * (target_len / float(x.size))
    return y.astype(np.float32)


def _linear_resample(audio: np.ndarray, rate_ratio: float) -> np.ndarray:
    """Resample by rate_ratio (<1 compresses/speeds up, >1 stretches)."""
    x = np.asarray(audio, dtype=np.float64).reshape(-1)
    if x.size <= 1 or abs(rate_ratio - 1.0) < 1e-4:
        return x.astype(np.float32)
    new_len = max(2, int(round(x.size * rate_ratio)))
    xp = np.arange(x.size, dtype=np.float64)
    x_new = np.linspace(0.0, float(x.size - 1), new_len, dtype=np.float64)
    return np.interp(x_new, xp, x).astype(np.float32)


def time_stretch_wsola(audio: np.ndarray, stretch_factor: float, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Pure-NumPy WSOLA overlap-add time-scaler preserving pitch."""
    x = np.asarray(audio, dtype=np.float64).reshape(-1)
    if x.size < int(sr * 0.08) or abs(stretch_factor - 1.0) < 1e-3:
        return x.astype(np.float32)

    win_len = int(sr * 0.040)  # 40ms frame
    if win_len % 2 == 1:
        win_len += 1
    syn_hop = win_len // 2
    ana_hop_float = syn_hop / float(stretch_factor)
    search_rad = int(sr * 0.008)

    window = np.hanning(win_len)
    out_len = max(win_len, int(round(x.size * stretch_factor)))
    out = np.zeros(out_len + win_len, dtype=np.float64)
    norm = np.zeros(out_len + win_len, dtype=np.float64)

    # First frame
    first = x[:win_len]
    if first.size < win_len:
        first = np.pad(first, (0, win_len - first.size))
    out[:win_len] += first * window
    norm[:win_len] += window

    syn_pos = syn_hop
    step = 1
    while syn_pos + win_len <= out_len + win_len // 2:
        nom_ana = int(round(step * ana_hop_float))
        if nom_ana >= x.size - win_len:
            break
        lo = max(0, nom_ana - search_rad)
        hi = min(x.size - win_len, nom_ana + search_rad)
        best_ana = nom_ana
        if hi > lo:
            ref = out[syn_pos : syn_pos + syn_hop]
            ref_norm = np.linalg.norm(ref) + 1e-8
            best_corr = -1e18
            for cand in range(lo, hi + 1, 2):
                seg = x[cand : cand + syn_hop]
                corr = float(np.dot(ref, seg)) / (ref_norm * (float(np.linalg.norm(seg)) + 1e-8))
                if corr > best_corr:
                    best_corr = corr
                    best_ana = cand
        frame = x[best_ana : best_ana + win_len]
        out[syn_pos : syn_pos + win_len] += frame * window
        norm[syn_pos : syn_pos + win_len] += window
        syn_pos += syn_hop
        step += 1

    valid = norm > 1e-6
    out[valid] /= norm[valid]
    return out[:out_len].astype(np.float32)


def apply_spectral_tilt(audio: np.ndarray, sr: int = SAMPLE_RATE, tilt_db: float = 0.0) -> np.ndarray:
    """Apply subtle spectral tilt in dB for virtual speaker timbre variation."""
    if abs(tilt_db) < 0.05 or audio.size < 16:
        return np.asarray(audio, dtype=np.float32)
    x = np.asarray(audio, dtype=np.float64)
    spec = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(x.size, d=1.0 / sr)
    norm_f = np.clip(freqs / (sr * 0.5), 0.0, 1.0) - 0.35
    gain = 10.0 ** ((tilt_db * norm_f) / 20.0)
    return np.fft.irfft(spec * gain, n=x.size).astype(np.float32)


def apply_speaker_profile(
    audio: np.ndarray,
    sr: int = SAMPLE_RATE,
    speaker_id: int = 0,
) -> np.ndarray:
    """Apply pitch/speed perturbation (0.91x..1.10x) and spectral tilt for a virtual speaker."""
    prof = SPEAKER_PROFILES[speaker_id % len(SPEAKER_PROFILES)]
    pitch = float(prof["pitch_factor"])
    speed = float(prof["speed_factor"])
    tilt = float(prof["tilt_db"])

    # Shift pitch via linear resampling (pitch up -> shorter), then restore target speed via WSOLA
    y = _linear_resample(audio, 1.0 / pitch)
    stretch_ratio = pitch / speed
    y = time_stretch_wsola(y, stretch_ratio, sr=sr)
    y = apply_spectral_tilt(y, sr=sr, tilt_db=tilt)
    return y.astype(np.float32)


def apply_room_reverb(
    audio: np.ndarray,
    sr: int = SAMPLE_RATE,
    rt60: float = 0.25,
    wet_gain: float = 0.20,
    seed: int = 0,
) -> np.ndarray:
    """Convolve audio with a synthetic Room Impulse Response (RIR) echo."""
    x = np.asarray(audio, dtype=np.float64).reshape(-1)
    if x.size == 0 or wet_gain <= 1e-4:
        return x.astype(np.float32)

    rng = np.random.default_rng(seed)
    rir_len = max(64, int(sr * rt60))
    rir = np.zeros(rir_len, dtype=np.float64)
    rir[0] = 1.0

    # Early reflections (5..40 ms)
    for delay_ms in (6, 11, 18, 27, 36):
        d = int(sr * delay_ms / 1000)
        if d < rir_len:
            rir[d] += wet_gain * rng.uniform(0.25, 0.55) * (0.85 ** (delay_ms / 10.0))

    # Exponential diffuse tail
    t = np.arange(rir_len, dtype=np.float64) / sr
    decay = np.exp(-6.9078 * t / max(rt60, 0.05))
    tail = rng.normal(0.0, 1.0, size=rir_len) * decay * wet_gain * 0.22
    tail[: int(sr * 0.004)] = 0.0
    rir += tail
    rir /= np.sqrt(np.sum(rir * rir)) + 1e-12

    n_fft = 1 << int(np.ceil(np.log2(x.size + rir_len - 1)))
    conv = np.fft.irfft(np.fft.rfft(x, n=n_fft) * np.fft.rfft(rir, n=n_fft), n=n_fft)
    return conv[: x.size].astype(np.float32)


def _generate_pink_noise(length: int, sr: int, rng: np.random.Generator) -> np.ndarray:
    white = rng.normal(0.0, 1.0, size=length)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(length, d=1.0 / sr)
    scale = np.ones_like(freqs)
    nz = freqs > 0
    scale[nz] = 1.0 / np.sqrt(freqs[nz])
    scale[0] = 0.0
    pink = np.fft.irfft(spec * scale, n=length)
    pink -= np.mean(pink)
    pink /= np.std(pink) + 1e-8
    return pink


def _generate_babble_noise(length: int, sr: int, rng: np.random.Generator) -> np.ndarray:
    t = np.arange(length, dtype=np.float64) / sr
    babble = _generate_pink_noise(length, sr, rng) * 0.35
    freqs = np.fft.rfftfreq(length, d=1.0 / sr)
    speech_mask = ((freqs >= 220.0) & (freqs <= 2800.0)).astype(np.float64)
    for _ in range(5):
        base = _generate_pink_noise(length, sr, rng)
        filtered = np.fft.irfft(np.fft.rfft(base) * speech_mask, n=length)
        mod_f = rng.uniform(2.5, 6.5)
        phase = rng.uniform(0.0, 2.0 * np.pi)
        env = 0.55 + 0.45 * np.sin(2.0 * np.pi * mod_f * t + phase)
        babble += filtered * env * 0.25
    babble -= np.mean(babble)
    babble /= np.std(babble) + 1e-8
    return babble


def add_ambient_noise(
    audio: np.ndarray,
    sr: int = SAMPLE_RATE,
    snr_db: float = 18.0,
    noise_type: str = "pink",
    seed: int = 0,
) -> np.ndarray:
    """Mix pink or babble ambient noise at target active-speech SNR (dB)."""
    x = np.asarray(audio, dtype=np.float64).reshape(-1)
    if x.size == 0:
        return x.astype(np.float32)

    rng = np.random.default_rng(seed)
    noise = _generate_babble_noise(x.size, sr, rng) if noise_type == "babble" else _generate_pink_noise(x.size, sr, rng)

    # Estimate RMS over active samples so long pauses do not skew SNR
    thresh = np.max(np.abs(x)) * 0.03
    active = x[np.abs(x) >= thresh] if thresh > 1e-7 else x
    sig_rms = float(np.sqrt(np.mean(active * active))) if active.size > 0 else float(np.sqrt(np.mean(x * x)))
    noise_rms = sig_rms / (10.0 ** (snr_db / 20.0))
    return (x + noise * noise_rms).astype(np.float32)


def apply_telephony_bandpass(
    audio: np.ndarray,
    sr: int = SAMPLE_RATE,
    low_hz: float = 300.0,
    high_hz: float = 3400.0,
    order: int = 4,
    mulaw_compand: bool = True,
) -> np.ndarray:
    """Apply 300-3400 Hz telephony bandpass filter and optional PSTN mu-law companding."""
    x = np.asarray(audio, dtype=np.float64).reshape(-1)
    if x.size < 16:
        return x.astype(np.float32)

    spec = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(x.size, d=1.0 / sr)
    f_safe = np.maximum(freqs, 1e-3)
    hp = ((f_safe / low_hz) ** (2 * order)) / (1.0 + (f_safe / low_hz) ** (2 * order))
    lp = 1.0 / (1.0 + (f_safe / high_hz) ** (2 * order))
    hp[0] = 0.0
    y = np.fft.irfft(spec * np.sqrt(hp * lp), n=x.size)

    if mulaw_compand:
        peak = float(np.max(np.abs(y)))
        if peak > 1e-8:
            mu = 255.0
            normed = np.clip(y / peak, -1.0, 1.0)
            comp = np.sign(normed) * np.log1p(mu * np.abs(normed)) / np.log1p(mu)
            q = np.round(comp * 127.0) / 127.0
            y = np.sign(q) * ((1.0 + mu) ** np.abs(q) - 1.0) / mu * peak

    return y.astype(np.float32)


def apply_acoustic_profile(
    audio: np.ndarray,
    sr: int = SAMPLE_RATE,
    speaker_id: int = 0,
    acoustic_profile: str = "clean",
    seed: int = 0,
) -> np.ndarray:
    """Apply virtual speaker perturbation plus clean / room_ambient / telephony_noisy chain."""
    rng = np.random.default_rng(seed)
    y = apply_speaker_profile(audio, sr=sr, speaker_id=speaker_id)

    if acoustic_profile == "clean":
        if rng.random() < 0.4:
            y = apply_room_reverb(y, sr=sr, rt60=0.14, wet_gain=0.06, seed=seed + 1)
    elif acoustic_profile == "room_ambient":
        rt60 = float(rng.uniform(0.18, 0.38))
        wet = float(rng.uniform(0.16, 0.28))
        snr = float(rng.uniform(16.0, 24.0))
        ntype = "babble" if rng.random() < 0.5 else "pink"
        y = apply_room_reverb(y, sr=sr, rt60=rt60, wet_gain=wet, seed=seed + 2)
        y = add_ambient_noise(y, sr=sr, snr_db=snr, noise_type=ntype, seed=seed + 3)
    elif acoustic_profile == "telephony_noisy":
        rt60 = float(rng.uniform(0.14, 0.28))
        wet = float(rng.uniform(0.12, 0.22))
        snr = float(rng.uniform(12.0, 18.0))
        ntype = "babble" if rng.random() < 0.65 else "pink"
        y = apply_room_reverb(y, sr=sr, rt60=rt60, wet_gain=wet, seed=seed + 4)
        y = apply_telephony_bandpass(y, sr=sr, low_hz=300.0, high_hz=3400.0, mulaw_compand=True)
        y = add_ambient_noise(y, sr=sr, snr_db=snr, noise_type=ntype, seed=seed + 5)
    else:
        raise ValueError(f"Unknown acoustic_profile: {acoustic_profile!r}")

    return peak_normalize(y, target_peak=0.92)


def encode_wav_bytes(audio: np.ndarray, sr: int = SAMPLE_RATE) -> bytes:
    """Encode 16kHz mono float32 waveform as PCM16 WAV bytes."""
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    if arr.size > 0 and float(np.max(np.abs(arr))) > 1.0:
        arr = peak_normalize(arr, target_peak=0.92)
    pcm16 = np.clip(np.round(arr * 32767.0), -32768, 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sr))
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def decode_wav_bytes(wav_bytes: bytes) -> tuple[np.ndarray, int]:
    """Decode PCM WAV bytes into mono float32 array and sample rate."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())

    if sampwidth == 2:
        arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sampwidth == 4:
        arr = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")

    if n_channels > 1:
        arr = arr.reshape(-1, n_channels).mean(axis=1)
    return arr.astype(np.float32), int(sr)


def write_wav(path: str | Path, audio: np.ndarray, sr: int = SAMPLE_RATE) -> Path:
    """Write mono float32 audio as PCM16 .wav file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(encode_wav_bytes(audio, sr=sr))
    return out_path


def slaney_mel_filters(
    sr: int = SAMPLE_RATE,
    n_fft: int = N_FFT,
    n_mels: int = N_MELS,
    f_min: float = 0.0,
    f_max: float = 8000.0,
) -> np.ndarray:
    """Compute exact Slaney-scaled & area-normalized mel filterbank of shape (n_fft//2+1, n_mels)."""
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = np.log(6.4) / 27.0

    def hz_to_mel(freqs: np.ndarray | float) -> np.ndarray:
        f = np.asarray(freqs, dtype=np.float64)
        return np.where(f >= min_log_hz, min_log_mel + np.log(np.maximum(f, 1e-12) / min_log_hz) / logstep, f / f_sp)

    def mel_to_hz(mels: np.ndarray) -> np.ndarray:
        m = np.asarray(mels, dtype=np.float64)
        return np.where(m >= min_log_mel, min_log_hz * np.exp(logstep * (m - min_log_mel)), f_sp * m)

    mel_points = np.linspace(float(hz_to_mel(f_min)), float(hz_to_mel(f_max)), n_mels + 2)
    filter_freqs = mel_to_hz(mel_points)
    fft_freqs = np.linspace(0.0, sr / 2.0, n_fft // 2 + 1, dtype=np.float64)

    filter_diff = np.diff(filter_freqs)
    slopes = filter_freqs[None, :] - fft_freqs[:, None]
    down_slopes = -slopes[:, :-2] / filter_diff[:-1]
    up_slopes = slopes[:, 2:] / filter_diff[1:]
    fb = np.maximum(0.0, np.minimum(down_slopes, up_slopes))

    enorm = 2.0 / (filter_freqs[2 : n_mels + 2] - filter_freqs[:n_mels])
    fb *= enorm[None, :]
    return fb.astype(np.float32)


def whisper_log_mel(
    audio: np.ndarray,
    sr: int = SAMPLE_RATE,
    mel_filters: np.ndarray | None = None,
) -> np.ndarray:
    """Pure-NumPy Whisper log-mel extractor returning shape (1, 80, 3000) float32."""
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    if sr != SAMPLE_RATE:
        x = resample_audio(x, orig_sr=sr, target_sr=SAMPLE_RATE)

    if x.size > N_SAMPLES:
        x = x[:N_SAMPLES]
    elif x.size < N_SAMPLES:
        x = np.pad(x, (0, N_SAMPLES - x.size), mode="constant", constant_values=0.0)

    x64 = x.astype(np.float64)
    padded = np.pad(x64, pad_width=N_FFT // 2, mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(padded, N_FFT)[::HOP_LENGTH][:N_FRAMES]

    # Periodic Hann window matching torch.hann_window(400, periodic=True)
    window = 0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(N_FFT, dtype=np.float64) / N_FFT))
    magnitudes = np.abs(np.fft.rfft(frames * window[None, :], n=N_FFT, axis=-1)) ** 2  # (3000, 201)

    fb = slaney_mel_filters() if mel_filters is None else np.asarray(mel_filters, dtype=np.float64)
    if fb.shape == (N_MELS, N_FFT // 2 + 1):
        fb = fb.T
    if fb.shape != (N_FFT // 2 + 1, N_MELS):
        raise ValueError(f"Expected mel_filters shape (201, 80), got {fb.shape}")

    mel_spec = fb.astype(np.float64).T @ magnitudes.T  # (80, 3000)
    log_spec = np.log10(np.maximum(mel_spec, 1e-10))
    log_spec = np.maximum(log_spec, log_spec.max() - 8.0)
    log_spec = (log_spec + 4.0) / 4.0
    return log_spec[None, :, :].astype(np.float32)
