"""Shared bits of the field movies: the ffmpeg binary of an installed imageio-ffmpeg (PyPI wheel) for matplotlib's
FFMpegWriter, and the lateral (x) band-limited resampling of Ex slices."""
from __future__ import annotations

import glob
import os
import shutil

import numpy as np


def ffmpeg_path():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        pass
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    home = os.path.expanduser("~")
    hits = sorted(glob.glob(os.path.join(home, "AppData", "*", "*", "Python*", "*", "site-packages", "imageio_ffmpeg",
                                         "binaries", "ffmpeg*.exe"))
                  + glob.glob(os.path.join(home, "AppData", "Local", "Programs", "Python", "Python*", "lib", "site-packages",
                                           "imageio_ffmpeg", "binaries", "ffmpeg*.exe")))
    return hits[-1] if hits else None


def resample_x(E, n_out, real=True):
    """E (..., N) Ex samples at x = (i + 1/2) h of a periodic line -> (..., n_out) at x = (i + 1/2) L / n_out, Fourier
    series truncated to |m| < n_out / 2."""
    N = E.shape[-1]
    K = n_out // 2 - 1
    m = np.fft.fftfreq(N, 1.0 / N).astype(int)
    Fc = np.fft.fft(E, axis=-1) / N * np.exp(-1j * np.pi * m / N)
    keep = np.abs(m) <= K
    out = np.zeros(E.shape[:-1] + (n_out,), complex)
    out[..., m[keep] % n_out] = Fc[..., keep] * np.exp(1j * np.pi * m[keep] / n_out)
    r = np.fft.ifft(out, axis=-1) * n_out
    return np.real(r) if real else r
