"""Free text-to-speech. Preference order:
1. Piper (free, offline, natural-sounding neural voices): pass --voice path/to/voice.onnx or put one in ./voices/
2. espeak-ng (free, robotic; fine for drafts)
3. silent (timed by word count) -- e.g. if you will record your own voice-over later
"""
import glob
import os
import shutil
import subprocess
import wave

import numpy as np

RATE = 22050


def find_piper_model(explicit=None):
    if explicit:
        return explicit
    env = os.environ.get("FLYOVER_PIPER_MODEL")
    if env:
        return env
    found = sorted(glob.glob(os.path.join(os.path.dirname(__file__), "..", "voices", "*.onnx")))
    return found[0] if found else None


def _read_wav(path):
    with wave.open(path, "rb") as w:
        sr, ch, sw = w.getframerate(), w.getnchannels(), w.getsampwidth()
        data = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16 if sw == 2 else np.uint8)
    if sw != 2:
        data = ((data.astype(np.int16) - 128) * 256).astype(np.int16)
    if ch > 1:
        data = data.reshape(-1, ch).mean(axis=1).astype(np.int16)
    if sr != RATE:
        idx = np.linspace(0, len(data) - 1, int(len(data) * RATE / sr))
        data = np.interp(idx, np.arange(len(data)), data.astype(np.float32)).astype(np.int16)
    return data


def _trim(data, thresh=300):
    nz = np.where(np.abs(data) > thresh)[0]
    if len(nz) == 0:
        return data
    return data[max(0, nz[0] - int(0.03 * RATE)): nz[-1] + int(0.08 * RATE)]


class Voice:
    def __init__(self, model=None, engine="auto", speed=1.0):
        self.engine = engine
        self.model = find_piper_model(model)
        self.speed = speed
        self._piper = None
        if engine == "auto":
            if self.model and os.path.exists(self.model):
                self.engine = "piper"
            elif shutil.which("espeak-ng") or shutil.which("espeak"):
                self.engine = "espeak"
            else:
                self.engine = "silent"
        if self.engine == "piper":
            from piper import PiperVoice
            self._piper = PiperVoice.load(self.model)

    def describe(self):
        if self.engine == "piper":
            return f"piper ({os.path.basename(self.model)})"
        return self.engine

    def synth(self, text, tmp_path):
        """Return int16 mono samples at RATE."""
        if self.engine == "piper":
            from piper import SynthesisConfig
            cfg = SynthesisConfig(length_scale=1.0 / self.speed)
            with wave.open(tmp_path, "wb") as wf:
                self._piper.synthesize_wav(text, wf, syn_config=cfg)
            return _trim(_read_wav(tmp_path))
        if self.engine == "espeak":
            exe = shutil.which("espeak-ng") or shutil.which("espeak")
            subprocess.run([exe, "-v", "en-us", "-s", str(int(165 * self.speed)), "-w", tmp_path, text],
                           check=True, capture_output=True)
            return _trim(_read_wav(tmp_path))
        words = len(text.split())
        return np.zeros(int(RATE * (0.36 * words / self.speed + 0.3)), np.int16)


def write_wav(path, samples, rate=RATE):
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(samples.astype(np.int16).tobytes())
