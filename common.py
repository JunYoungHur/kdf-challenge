"""KDF v2 shared helpers: audio I/O, alignment, cropping, normalisation, renderings, statistics.

Single source of truth for the symmetric post-processing: every file, human or generated,
rendered or not, goes through `standardize()` with the same parameters.
"""
import csv
import hashlib
import os

import numpy as np
import soundfile as sf

SR = 16000
CROP = 64600          # fixed length of every released file (4.0375 s = AASIST input length)
INNER = int(0.05 * SR)  # pull speech boundaries inward by 50 ms (v1 v3 lesson)
ROOT = os.path.dirname(os.path.abspath(__file__))
V1_ROOT = os.environ.get("KDF_V1_ROOT", "C:/kdf-challenge")   # third_party clones live here

PROTOCOL_FIELDS = ["utt_id", "path", "split", "source", "system", "rendering", "speaker",
                   "source_utt", "corr_src", "lsd_src", "lead_sil", "trail_sil", "rms", "peak", "crest",
                   "hf_ratio", "dc", "zero_frac"]
STAT_FIELDS = ["lead_sil", "trail_sil", "rms", "peak", "crest", "hf_ratio", "dc", "zero_frac"]


# ---------- I/O ----------
def load_wav(path, target_sr=SR):
    x, sr = sf.read(path, dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != target_sr:
        x = resample(x, sr, target_sr)
    return x.astype(np.float32)


def save_wav(path, x, sr=SR):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    sf.write(path, np.clip(x, -1, 1), sr, subtype="PCM_16")


def resample(x, sr_in, sr_out):
    # scipy polyphase resampling: one implementation for every file (librosa needs numba/llvmlite,
    # which Windows Smart App Control blocks on the development machine).
    from math import gcd
    from scipy.signal import resample_poly
    if sr_in == sr_out:
        return np.asarray(x, np.float32)
    g = gcd(int(sr_in), int(sr_out))
    return resample_poly(np.asarray(x, np.float64), int(sr_out) // g, int(sr_in) // g).astype(np.float32)


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


# ---------- speech span, alignment, crop ----------
def _frame_db(x, frame=320):
    n = len(x) // frame
    if n == 0:
        return np.zeros(0)
    e = np.sqrt((x[: n * frame].reshape(n, frame) ** 2).mean(1) + 1e-12)
    return 20 * np.log10(e / (e.max() + 1e-12))


def speech_bounds(x, top_db=40.0, frame=320):
    """(start, end) samples of the span between first and last energetic frame."""
    keep = np.where(_frame_db(x, frame) > -top_db)[0]
    if len(keep) == 0:
        return 0, len(x)
    return int(keep[0] * frame), int((keep[-1] + 1) * frame)


def usable_span(bounds):
    """Speech span pulled inward on both sides; crops are taken from inside this span."""
    s, e = bounds
    return s + INNER, e - INNER


def crop_start(utt_id, bounds, seed=2026):
    """Deterministic crop offset inside the usable span, keyed by the SOURCE utterance id so
    that every rendering of the same utterance is cut at the same place. None if too short."""
    s, e = usable_span(bounds)
    room = e - s - CROP
    if room < 0:
        return None
    h = int(hashlib.sha256(f"{seed}:{utt_id}".encode()).hexdigest()[:12], 16)
    return s + (h % (room + 1))


def align_to(x, ref, max_lag_s=0.05, sr=SR):
    """Shift x so it is time-aligned with ref (codecs / vocoders add a few ms of delay)."""
    n = min(len(x), len(ref), 3 * sr)
    if n < 2048:
        return x, 0
    a, b = ref[:n] - ref[:n].mean(), x[:n] - x[:n].mean()
    L = 1 << int(np.ceil(np.log2(2 * n)))
    c = np.fft.irfft(np.fft.rfft(b, L) * np.conj(np.fft.rfft(a, L)), L)
    m = int(max_lag_s * sr)
    lags = np.r_[np.arange(0, m + 1), np.arange(-m, 0)]
    vals = np.r_[c[: m + 1], c[-m:]]
    lag = int(lags[np.argmax(vals)])
    if lag > 0:
        x = x[lag:]
    elif lag < 0:
        x = np.concatenate([np.zeros(-lag, np.float32), x])
    return x.astype(np.float32), lag


def rms_normalize(x, target_db=-23.0):
    r = np.sqrt(np.mean(x ** 2) + 1e-12)
    y = x * (10 ** (target_db / 20) / r)
    peak = np.abs(y).max()
    return (y * (0.99 / peak) if peak > 0.99 else y).astype(np.float32)


def standardize(x, start, fade_s=0.02):
    """Identical final processing for every file: fixed-length crop, fade, RMS normalisation."""
    y = np.zeros(CROP, np.float32)
    seg = x[start: start + CROP]
    y[: len(seg)] = seg
    y -= y.mean()            # DC offset: recordings carry one, generators do not -> shortcut (found on dev smoke run)
    f = int(fade_s * SR)
    ramp = np.linspace(0.0, 1.0, f, dtype=np.float32)
    y[:f] *= ramp
    y[-f:] *= ramp[::-1]
    y = rms_normalize(y)
    # Same +-1 LSB triangular dither on every file: without it the share of exactly-zero samples
    # separated recordings from generated speech on dev (stand-alone EER 26-34 %).
    rng = np.random.default_rng(int(start))
    y = y + (rng.random(CROP) - rng.random(CROP)).astype(np.float32) / 32767.0
    return (np.round(y * 32767.0) / 32767.0).astype(np.float32)   # statistics are taken on what is released (PCM16)


# ---------- label-preserving renderings that need no external model ----------
def mulaw_roundtrip(x, mu=255.0):
    """C1 telephone narrowband: 16 k -> 8 k, G.711 mu-law 8-bit companding, back to 16 k."""
    y = np.clip(resample(x, SR, 8000), -1, 1)
    c = np.sign(y) * np.log1p(mu * np.abs(y)) / np.log1p(mu)
    q = np.round((c + 1) / 2 * 255) / 255 * 2 - 1
    d = np.sign(q) * ((1 + mu) ** np.abs(q) - 1) / mu
    return resample(d.astype(np.float32), 8000, SR)


def alaw_roundtrip(x, A=87.6):
    """Training-augmentation counterpart of C1 (different implementation on purpose)."""
    y = np.clip(resample(x, SR, 8000), -1, 1)
    a = np.abs(y)
    c = np.where(a < 1 / A, A * a / (1 + np.log(A)), (1 + np.log(np.maximum(A * a, 1e-9))) / (1 + np.log(A)))
    q = np.round(c * 127) / 127
    d = np.where(q < 1 / (1 + np.log(A)), q * (1 + np.log(A)) / A, np.exp(q * (1 + np.log(A)) - 1) / A)
    return resample((np.sign(y) * d).astype(np.float32), 8000, SR)


# ---------- non-acoustic statistics used by the shortcut check ----------
def file_stats(y, top_db=40.0, frame=320):
    db = _frame_db(y, frame)
    keep = np.where(db > -top_db)[0]
    lead = keep[0] * frame / SR if len(keep) else 0.0
    trail = (len(db) - 1 - keep[-1]) * frame / SR if len(keep) else 0.0
    rms = float(np.sqrt(np.mean(y ** 2) + 1e-12))
    peak = float(np.abs(y).max())
    spec = np.abs(np.fft.rfft(y)) ** 2
    freqs = np.fft.rfftfreq(len(y), 1 / SR)
    hf = float(spec[freqs >= 7000].sum() / (spec.sum() + 1e-20))
    return {"lead_sil": f"{lead:.3f}", "trail_sil": f"{trail:.3f}", "rms": f"{rms:.5f}",
            "peak": f"{peak:.5f}", "crest": f"{peak / (rms + 1e-9):.4f}",
            "hf_ratio": f"{hf:.3e}", "dc": f"{float(y.mean()):.3e}",
            "zero_frac": f"{float(np.mean(y == 0)):.5f}"}


def log_spectral_distance(a, b, n_fft=512, hop=256):
    """Mean log-spectral distance in dB between two aligned segments (phase-blind, unlike
    waveform correlation: a vocoder does not reproduce phase, so correlation can be low even
    when the re-synthesis sounds identical)."""
    n = min(len(a), len(b))
    if n < n_fft:
        return float("nan")
    w = np.hanning(n_fft)
    idx = np.arange(0, n - n_fft, hop)[:, None] + np.arange(n_fft)[None]
    A = np.abs(np.fft.rfft(a[:n][idx] * w, axis=1)) ** 2
    B = np.abs(np.fft.rfft(b[:n][idx] * w, axis=1)) ** 2
    d = 10 * np.log10(A + 1e-10) - 10 * np.log10(B + 1e-10)
    return float(np.mean(np.sqrt(np.mean(d ** 2, axis=1))))
