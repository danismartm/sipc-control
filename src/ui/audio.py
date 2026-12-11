"""Sintetizador procedural de audio en memoria (sin ficheros externos)."""

from __future__ import annotations

import time
from typing import Optional

import numpy as np
import pygame


class SoundEngine:
    """Genera efectos de sonido cortos mediante síntesis con NumPy y pygame.mixer."""

    def __init__(self, sample_rate: int = 22050, enabled: bool = True) -> None:
        self.sample_rate = sample_rate
        self.muted = not enabled
        self.available = False
        self._sounds: dict[str, pygame.mixer.Sound] = {}
        self._last_played: dict[str, float] = {}

        if not enabled:
            return

        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init(frequency=sample_rate, size=-16, channels=2, buffer=512)
            self._build_bank()
            self.available = True
        except Exception:
            self.available = False

    def _synth_tone(
        self,
        freq_start: float,
        freq_end: float,
        duration: float,
        volume: float = 0.28,
        wave: str = "sine",
    ) -> pygame.mixer.Sound:
        n_samples = max(1, int(self.sample_rate * duration))
        t = np.linspace(0.0, duration, n_samples, endpoint=False)
        freqs = np.linspace(freq_start, freq_end, n_samples)
        phase = 2.0 * np.pi * np.cumsum(freqs) / self.sample_rate

        if wave == "triangle":
            sig = 2.0 * np.abs(2.0 * ((phase / (2.0 * np.pi)) % 1.0) - 1.0) - 1.0
        elif wave == "square":
            sig = np.sign(np.sin(phase)) * 0.65
        else:
            sig = np.sin(phase)

        # Envolvente exponencial con ataque suave para evitar clics
        attack = min(n_samples, max(1, int(self.sample_rate * 0.006)))
        env = np.exp(-5.0 * t / max(1e-4, duration))
        env[:attack] *= np.linspace(0.0, 1.0, attack)

        mono = np.clip(sig * env * volume, -1.0, 1.0)
        pcm = (mono * 32767.0).astype(np.int16)
        stereo = np.column_stack((pcm, pcm))
        return pygame.sndarray.make_sound(stereo)

    def _build_bank(self) -> None:
        self._sounds = {
            "bounce": self._synth_tone(340.0, 520.0, 0.07, volume=0.18, wave="sine"),
            "hit": self._synth_tone(240.0, 150.0, 0.08, volume=0.22, wave="triangle"),
            "shatter": self._synth_tone(480.0, 110.0, 0.16, volume=0.28, wave="square"),
            "bumper": self._synth_tone(520.0, 880.0, 0.11, volume=0.24, wave="sine"),
            "goal": self._synth_tone(523.25, 1046.5, 0.28, volume=0.30, wave="sine"),
            "portal": self._synth_tone(780.0, 320.0, 0.20, volume=0.22, wave="triangle"),
            "hazard": self._synth_tone(180.0, 75.0, 0.22, volume=0.28, wave="square"),
            "grab": self._synth_tone(300.0, 440.0, 0.06, volume=0.18, wave="sine"),
            "spawn": self._synth_tone(400.0, 640.0, 0.10, volume=0.18, wave="sine"),
            "gravity": self._synth_tone(260.0, 420.0, 0.18, volume=0.22, wave="triangle"),
            "level_up": self._synth_tone(440.0, 1320.0, 0.36, volume=0.30, wave="sine"),
        }

    def toggle_mute(self) -> bool:
        self.muted = not self.muted
        return self.muted

    def play(self, kind: str, min_interval: float = 0.045) -> None:
        """Reproduce un efecto sintetizado si el audio está activo y sin saturar."""
        if self.muted or not self.available:
            return
        snd: Optional[pygame.mixer.Sound] = self._sounds.get(kind)
        if snd is None:
            return
        now = time.perf_counter()
        if now - self._last_played.get(kind, 0.0) < min_interval:
            return
        self._last_played[kind] = now
        try:
            snd.play()
        except Exception:
            pass
