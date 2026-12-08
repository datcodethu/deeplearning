"""Waveform and Mel-Spectrogram charts. Each render closes its figure."""
import io

import librosa
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import numpy as np
from PIL import Image

from model_handler import AudioClip, RATE

PAPER = '#0d1d24'
AXES_BG = '#0a171d'
INK = '#eef8f8'
MUTED = '#95b2bc'
GRID = '#1f3a46'


def finish(fig):
    try:
        stream = io.BytesIO()
        fig.savefig(stream, dpi=135, format='png', facecolor=fig.get_facecolor())
        stream.seek(0)
        with Image.open(stream) as image:
            return image.convert('RGB')
    finally:
        plt.close(fig)


def chart(title, ylabel):
    fig, ax = plt.subplots(figsize=(7.2, 2.85), layout='constrained', facecolor=PAPER)
    ax.set_facecolor(AXES_BG)
    ax.set_title(title, loc='left', color=INK, fontsize=12.5, fontweight='bold', pad=10)
    ax.set(xlabel='Thời gian (s)', ylabel=ylabel)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)
    ax.xaxis.label.set_fontsize(9.5)
    ax.yaxis.label.set_fontsize(9.5)
    ax.tick_params(colors=MUTED, labelsize=9)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('bottom', 'left'):
        ax.spines[side].set_color(GRID)
        ax.spines[side].set_linewidth(0.9)
    return fig, ax


def waveform(clip: AudioClip) -> Image.Image:
    fig, ax = chart('Dạng sóng toàn bộ tệp', 'Biên độ')
    try:
        if clip.peaks is not None:
            start, end, low, high = clip.peaks.T
            time = np.column_stack((start, end)).ravel() / RATE
            y_low, y_high = np.repeat(low, 2), np.repeat(high, 2)
            ax.fill_between(time, y_low, y_high, color='#14a89d', alpha=.42, linewidth=0)
            ax.fill_between(time, y_low * .65, y_high * .65, color='#6df0d6', alpha=.85, linewidth=0)
        else:
            time = np.arange(len(clip.samples)) / RATE
            ax.plot(time, clip.samples, color='#6df0d6', linewidth=.45)
        ax.axhline(0, color='#f46b53', linewidth=.85, alpha=.75)
        ax.set_xlim(0, clip.recorded_seconds or clip.seconds)
        ax.grid(axis='x', color=GRID, linewidth=.6, linestyle='--', alpha=.7)
        return finish(fig)
    except BaseException:
        plt.close(fig)
        raise


def mel_spectrogram(clip: AudioClip) -> Image.Image:
    n_fft, bands, hop = 512, 80, 160
    # No feature cache or full-length decode. Only the analyzed clip is plotted.
    padded = np.pad(clip.samples, (n_fft // 2, n_fft // 2))
    frames = np.lib.stride_tricks.sliding_window_view(padded, n_fft)[::hop]
    fft = np.fft.rfft(frames * np.hanning(n_fft), axis=-1)
    filterbank = librosa.filters.mel(sr=RATE, n_fft=n_fft, n_mels=bands, fmin=0, fmax=RATE // 2)
    mel = filterbank @ (np.abs(fft).astype(np.float32) ** 2).T
    db = 10 * np.log10(np.maximum(mel, 1e-10) / max(float(mel.max()), 1e-10))
    title = 'Phổ tần số Mel'
    if clip.recorded_seconds and clip.recorded_seconds > clip.seconds:
        title += ' · 30 giây đầu'
    fig, ax = chart(title, 'Dải Mel')
    try:
        img = ax.imshow(db, aspect='auto', origin='lower',
                        extent=(0, clip.seconds, 0, bands), cmap='inferno', vmin=-75, vmax=0)
        bar = fig.colorbar(img, ax=ax, pad=.02, aspect=22)
        bar.set_label('dB tương đối', color=MUTED, fontsize=9)
        bar.ax.tick_params(colors=MUTED, labelsize=8.5)
        bar.outline.set_edgecolor(GRID)
        return finish(fig)
    except BaseException:
        plt.close(fig)
        raise
