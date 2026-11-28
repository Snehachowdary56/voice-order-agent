"""Audio: text-to-speech for test orders, drive-thru style noise, and mixing at a set SNR.

Noise is synthetic (no recorded drive-thru audio is used):
- engine: low-frequency idle hum with harmonics plus rumble
- wind: band-limited noise with slow gusts
- babble: other customers' orders spoken underneath (from the same TTS voices)
"""
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np

SR = 16000


def read_wav(path):
    with wave.open(str(path), "rb") as w:
        sr, n, ch, width = w.getframerate(), w.getnframes(), w.getnchannels(), w.getsampwidth()
        raw = w.readframes(n)
    dtype = {1: np.uint8, 2: np.int16, 4: np.int32}[width]
    x = np.frombuffer(raw, dtype=dtype).astype(np.float32)
    if width == 1:
        x = (x - 128) / 128.0
    else:
        x /= float(np.iinfo(dtype).max)
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    return resample(x, sr, SR)


def write_wav(path, x, sr=SR):
    x = np.clip(x, -1, 1)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((x * 32767).astype(np.int16).tobytes())


def resample(x, sr_in, sr_out):
    if sr_in == sr_out:
        return x
    from scipy.signal import resample_poly
    from math import gcd

    g = gcd(sr_in, sr_out)
    return resample_poly(x, sr_out // g, sr_in // g).astype(np.float32)


VOICES = ["en-us", "en-us+f3", "en-us+m3", "en-gb", "en-gb+f2", "en-us+m7", "en-029", "en-us+f4"]


def tts(text, voice="en-us", speed=165):
    """Speak text with espeak-ng; returns a 16 kHz float32 signal."""
    exe = shutil.which("espeak-ng") or shutil.which("espeak")
    if exe is None:
        raise RuntimeError("espeak-ng is not installed")
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "s.wav"
        subprocess.run([exe, "-v", voice, "-s", str(speed), "-w", str(out), text], check=True,
                       capture_output=True)
        return read_wav(out)


def power(x):
    return float(np.mean(np.square(x))) + 1e-12


def mix_at_snr(speech, noise, snr_db, return_parts=False):
    """Scale noise so that 10*log10(P_speech / P_noise) == snr_db, then add.

    If the mix would clip, speech and noise are turned down together, so the SNR is unchanged.
    """
    if len(noise) < len(speech):
        noise = np.tile(noise, int(np.ceil(len(speech) / len(noise))))
    noise = noise[: len(speech)]
    scaled_noise = noise * np.sqrt(power(speech) / (power(noise) * 10 ** (snr_db / 10)))
    gain = 1.0
    peak = np.max(np.abs(speech + scaled_noise))
    if peak > 0.95:
        gain = 0.95 / peak
    s, n = (speech * gain).astype(np.float32), (scaled_noise * gain).astype(np.float32)
    return (s + n, s, n) if return_parts else s + n


def measured_snr(speech, noise):
    return 10 * np.log10(power(speech) / power(noise))


def engine_noise(n, rng, sr=SR):
    t = np.arange(n) / sr
    f0 = rng.uniform(25, 40)
    hum = sum(np.sin(2 * np.pi * f0 * k * t + rng.uniform(0, 6.28)) / k for k in range(1, 6))
    rumble = np.cumsum(rng.standard_normal(n))
    rumble -= np.convolve(rumble, np.ones(400) / 400, mode="same")
    rumble /= np.std(rumble) + 1e-9
    return (hum / np.std(hum) + 0.5 * rumble).astype(np.float32)


def wind_noise(n, rng, sr=SR):
    from scipy.signal import butter, lfilter

    b, a = butter(2, [200 / (sr / 2), 2000 / (sr / 2)], btype="band")
    x = lfilter(b, a, rng.standard_normal(n))
    gust = 0.6 + 0.4 * np.sin(2 * np.pi * rng.uniform(0.2, 0.6) * np.arange(n) / sr)
    return (x * gust).astype(np.float32)


def babble_noise(n, others):
    """Overlay several other utterances (other customers talking)."""
    out = np.zeros(n, dtype=np.float32)
    for k, o in enumerate(others):
        if len(o) == 0:
            continue
        reps = np.tile(o, int(np.ceil(n / len(o))) + 1)
        shift = (k * 3331) % len(o)
        out += reps[shift: shift + n]
    return out


def make_noise(kind, n, rng, others=()):
    if kind == "engine":
        return engine_noise(n, rng)
    if kind == "wind":
        return wind_noise(n, rng)
    if kind == "babble":
        return babble_noise(n, others)
    raise ValueError(kind)
