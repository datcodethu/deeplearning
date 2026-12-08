"""Bounded audio decoding and inference for the official AudioSet AST."""
import os
import heapq
import shutil
import subprocess
import tempfile
import time
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

import numpy as np
import soundfile as sf
import soxr
import torch
from transformers import ASTFeatureExtractor, ASTForAudioClassification

ROOT = Path(__file__).resolve().parent
MODEL_ID = 'MIT/ast-finetuned-audioset-10-10-0.4593'
MODEL_REVISION = 'f826b80d28226b62986cc218e5cec390b1096902'
MODEL_FILES = ('config.json', 'preprocessor_config.json', 'model.safetensors')
LABEL_FILE = ROOT / 'nhan_audioset_vi.tsv'
RATE = 16_000
MAX_SECONDS = 10
WINDOW_SECONDS = 4
HOP_SECONDS = 2
PREVIEW_SECONDS = 30
MIN_SECONDS = 0.25
MAX_BYTES = 32 * 1024 * 1024
MACRO_SECONDS, MICRO_SECONDS = 4, 2
PROMINENCE = .04
HYSTERESIS = .5
FG_MIN_SECONDS = 6
FG_CHUNK_SECONDS = 30
BACKGROUND_IDS = frozenset((
    *range(8), 137, *range(216, 283), *range(283, 298),
    327, *range(513, 522),
))
BG_MASK = np.array([i in BACKGROUND_IDS for i in range(527)], dtype=bool)
SCALE_ROW = np.dtype([('start', '<f4'), ('end', '<f4'), ('p', '<f4', (527,))])


class AudioInputError(ValueError):
    """An upload that the user can correct."""


class InferenceCapacityError(RuntimeError):
    """Insufficient accelerator memory for the current request."""


@dataclass(frozen=True)
class AudioClip:
    samples: np.ndarray
    recorded_seconds: float | None
    peaks: np.ndarray | None = None

    @property
    def seconds(self) -> float:
        return len(self.samples) / RATE


@dataclass(frozen=True)
class Prediction:
    # All labels remain available for UI filtering without a second forward pass.
    scores: tuple[tuple[str, float], ...]
    inference_ms: float
    processing_ms: float
    device: str
    clip: AudioClip
    timeline: 'Timeline | AdaptiveTimeline'


@dataclass(frozen=True)
class Timeline:
    path: Path
    windows: int
    duration: float
    ranked: tuple[tuple[int, str, float], ...]

    def delete(self):
        self.path.unlink(missing_ok=True)

    def intervals(self, threshold, label_id=None, include_id=False):
        """Yield above-threshold intervals in label rank order."""
        data = np.memmap(self.path, mode='r', dtype=np.float32, shape=(self.windows, len(self.ranked)))
        try:
            for index, label, peak in self.ranked:
                if peak < threshold or (label_id is not None and index != label_id):
                    continue
                first = last = None
                score = 0.
                for offset in range(0, self.windows, 512):
                    column = data[offset:offset + 512, index]
                    for row in np.flatnonzero(column >= threshold):
                        window = offset + int(row)
                        if last is not None and window != last + 1:
                            span = (first * HOP_SECONDS, min(last * HOP_SECONDS + WINDOW_SECONDS, self.duration), score)
                            yield (index, label, *span) if include_id else (label, *span)
                            first = None
                        if first is None:
                            first, score = window, 0.
                        last = window
                        score = max(score, float(column[row]))
                if last is not None:
                    span = (first * HOP_SECONDS, min(last * HOP_SECONDS + WINDOW_SECONDS, self.duration), score)
                    yield (index, label, *span) if include_id else (label, *span)
        finally:
            del data


@dataclass(frozen=True)
class AdaptiveTimeline:
    files: tuple[tuple[Path, int], ...]
    duration: float
    ranked: tuple[tuple[int, str, float], ...]
    medians: tuple[float, ...]

    @property
    def windows(self):
        return sum(count for _, count in self.files)

    def delete(self):
        for path, _ in self.files:
            path.unlink(missing_ok=True)

    def qualifies(self, index, score, threshold):
        if index in BACKGROUND_IDS:
            return score >= threshold * 2.5
        sustained = self.medians[index] >= threshold * 1.5
        return score >= threshold and (sustained or score > self.medians[index] + PROMINENCE)

    def intervals(self, threshold, label_id=None, include_id=False):
        records = [np.memmap(path, mode='r', dtype=SCALE_ROW, shape=(count,))
                   for path, count in self.files if count]

        def active(data, index):
            is_bg = index in BACKGROUND_IDS
            sustained = not is_bg and self.medians[index] >= threshold * 1.5
            win_threshold = threshold * (2.5 if is_bg else 1.) * HYSTERESIS
            win_prominence = self.medians[index] + PROMINENCE * HYSTERESIS
            for offset in range(0, len(data), 256):
                batch = data[offset:offset + 256]
                column = batch['p'][:, index]
                if is_bg or sustained:
                    mask = column >= win_threshold
                else:
                    mask = (column >= win_threshold) & (column > win_prominence)
                for row, score in zip(batch[mask], column[mask]):
                    yield float(row['start']), float(row['end']), float(score)

        try:
            for index, label, peak in self.ranked:
                if (label_id is not None and index != label_id) or not self.qualifies(index, peak, threshold):
                    continue
                span = None
                for start, end, score in heapq.merge(*(active(data, index) for data in records)):
                    if span is not None and start > span[1] + 1e-5:
                        yield (index, label, *span) if include_id else (label, *span)
                        span = None
                    span = (start, end, score) if span is None else (
                        span[0], max(span[1], end), max(span[2], score))
                if span is not None:
                    yield (index, label, *span) if include_id else (label, *span)
        finally:
            records.clear()


class Preview:
    """Keep the first 30 seconds and a bounded envelope for the full recording."""
    def __init__(self):
        self.samples = []
        self.count = 0
        self.peaks = np.empty((0, 4), dtype=np.float64)

    def add(self, block):
        remaining = max(0, PREVIEW_SECONDS * RATE - self.count)
        if remaining:
            self.samples.append(block[:remaining].copy())
        # Summarize short slices; merge pairs if the number of slices grows.
        step = RATE // 10
        whole = len(block) // step
        starts = np.arange(whole, dtype=np.float64) * step + self.count
        if whole:
            bins = block[:whole * step].reshape(whole, step)
            rows = np.column_stack((starts, starts + step, bins.min(axis=1), bins.max(axis=1)))
            self.peaks = np.concatenate((self.peaks, rows))
        tail = block[whole * step:]
        if tail.size:
            self.peaks = np.vstack((self.peaks, [self.count + whole * step,
                                                self.count + len(block), tail.min(), tail.max()]))
        self.count += len(block)
        if len(self.peaks) > 3200:
            even = len(self.peaks) // 2 * 2
            a, b = self.peaks[:even:2], self.peaks[1:even:2]
            self.peaks = np.concatenate((np.column_stack((a[:, 0], b[:, 1],
                                         np.minimum(a[:, 2], b[:, 2]), np.maximum(a[:, 3], b[:, 3]))),
                                         self.peaks[even:]))

    def clip(self):
        return AudioClip(np.concatenate(self.samples), self.count / RATE, self.peaks)


def audio_blocks(filepath):
    """Yield 16 kHz mono PCM with bounded memory, until the file ends."""
    if not filepath:
        raise AudioInputError('Chọn một tệp âm thanh hoặc ghi âm trước.')
    source = Path(filepath)
    try:
        size = source.stat().st_size
        if not size or size > MAX_BYTES:
            raise AudioInputError('Tệp rỗng hoặc vượt giới hạn 32 MB.')
        if source.suffix.lower() == '.mp4':
            yield from mp4_blocks(source)
            return
        with sf.SoundFile(source) as reader:
            rate, channels = reader.samplerate, reader.channels
            if not 8000 <= rate <= 192000 or not 1 <= channels <= 8:
                raise AudioInputError('Cần âm thanh 8–192 kHz, tối đa 8 kênh.')
            resampler = None if rate == RATE else soxr.ResampleStream(rate, RATE, 1, dtype='float32')
            for data in reader.blocks(blocksize=min(rate, 65536), dtype='float32', always_2d=True):
                mono = data.mean(axis=1)
                yield mono if resampler is None else resampler.resample_chunk(mono)
            if resampler is not None:
                yield resampler.resample_chunk(np.empty(0, np.float32), last=True)
    except (OSError, sf.SoundFileError) as error:
        raise AudioInputError('Không đọc được tệp âm thanh hoặc thiếu bộ giải mã.') from error


def mp4_blocks(source):
    ffmpeg = shutil.which('ffmpeg')
    if not ffmpeg:
        raise AudioInputError('Cần FFmpeg trong PATH để đọc MP4.')
    command = [ffmpeg, '-nostdin', '-hide_banner', '-loglevel', 'error',
               '-protocol_whitelist', 'file,pipe', '-f', 'mov', '-threads', '1',
               '-i', str(source.resolve()), '-map', '0:a:0', '-vn', '-sn', '-dn',
               '-ac', '1', '-ar', str(RATE), '-c:a', 'pcm_s16le', '-f', 's16le', 'pipe:1']
    with tempfile.TemporaryFile() as errors, subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=errors,
        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
    ) as proc:
        try:
            for raw in iter(lambda: proc.stdout.read(2 * RATE * HOP_SECONDS), b''):
                yield np.frombuffer(raw, dtype='<i2').astype(np.float32) / 32768
            if proc.wait(timeout=20):
                errors.seek(0)
                message = errors.read(4096).lower()
                if b'matches no streams' in message or b'cannot find a matching stream' in message:
                    raise AudioInputError('Video MP4 không có luồng âm thanh.')
                raise AudioInputError('Không giải mã được âm thanh trong video MP4.')
        except subprocess.TimeoutExpired as error:
            raise AudioInputError('Trình giải mã MP4 không phản hồi.') from error
        finally:
            if proc.poll() is None:
                proc.kill()


def sliding_windows(blocks, preview):
    width, hop = WINDOW_SECONDS * RATE, HOP_SECONDS * RATE
    buffer = np.empty(0, dtype=np.float32)
    start = covered = 0
    for block in blocks:
        if not block.size:
            continue
        if not np.isfinite(block).all():
            raise AudioInputError('Tệp chứa mẫu âm thanh không hợp lệ.')
        preview.add(block)
        buffer = np.concatenate((buffer, block))
        while len(buffer) >= width:
            yield buffer[:width]
            covered = start + width
            start += hop
            buffer = buffer[hop:]
    if preview.count < RATE * MIN_SECONDS:
        raise AudioInputError('Âm thanh quá ngắn. Hãy dùng đoạn dài ít nhất 0,25 giây.')
    if preview.count > covered:
        yield buffer


def multiscale_windows(blocks, preview, enhance_fn=None):
    widths = (MACRO_SECONDS * RATE, MICRO_SECONDS * RATE)
    buffers = [np.empty(0, np.float32), np.empty(0, np.float32)]
    fg_buffer = np.empty(0, np.float32)
    starts, covered = [0, 0], [0, 0]
    # The micro stream keeps at most its last two seconds, including a misaligned tail.
    tail = np.empty(0, np.float32)
    fg_tail = np.empty(0, np.float32)
    chunk_limit = FG_CHUNK_SECONDS * RATE
    chunk_parts = []
    chunk_len = 0
    has_fg = False

    def flush_chunk(chunk_wave):
        nonlocal fg_buffer, tail, fg_tail, has_fg
        fg_wave = enhance_fn(chunk_wave) if enhance_fn is not None else None
        if fg_wave is not None:
            has_fg = True
        tail = np.concatenate((tail, chunk_wave))[-widths[1]:].copy()
        if fg_wave is not None:
            fg_tail = np.concatenate((fg_tail, fg_wave))[-widths[1]:].copy()
        elif has_fg:
            fg_tail = np.concatenate((fg_tail, chunk_wave))[-widths[1]:].copy()

        # Scale 0: Macro (4.0s / 2.0s) on original audio
        buf0 = np.concatenate((buffers[0], chunk_wave))
        while len(buf0) >= widths[0]:
            start = starts[0]
            yield 0, start / RATE, (start + widths[0]) / RATE, buf0[:widths[0]], None
            covered[0] = start + widths[0]
            starts[0] += widths[0] // 2
            buf0 = buf0[widths[0] // 2:]
        buffers[0] = buf0

        # Scale 1: Micro (2.0s / 1.0s) on original + optional foreground-enhanced audio
        buf1 = np.concatenate((buffers[1], chunk_wave))
        if fg_wave is not None or has_fg:
            fg_in = fg_wave if fg_wave is not None else chunk_wave
            fg_buffer = np.concatenate((fg_buffer, fg_in))
            while len(buf1) >= widths[1]:
                start = starts[1]
                yield 1, start / RATE, (start + widths[1]) / RATE, buf1[:widths[1]], fg_buffer[:widths[1]]
                covered[1] = start + widths[1]
                starts[1] += widths[1] // 2
                buf1 = buf1[widths[1] // 2:]
                fg_buffer = fg_buffer[widths[1] // 2:]
        else:
            while len(buf1) >= widths[1]:
                start = starts[1]
                yield 1, start / RATE, (start + widths[1]) / RATE, buf1[:widths[1]], None
                covered[1] = start + widths[1]
                starts[1] += widths[1] // 2
                buf1 = buf1[widths[1] // 2:]
        buffers[1] = buf1

    for block in blocks:
        if not block.size:
            continue
        if not np.isfinite(block).all():
            raise AudioInputError('Tệp chứa mẫu âm thanh không hợp lệ.')
        preview.add(block)
        chunk_parts.append(block)
        chunk_len += len(block)
        if chunk_len >= chunk_limit:
            yield from flush_chunk(np.concatenate(chunk_parts))
            chunk_parts.clear()
            chunk_len = 0
    if chunk_parts:
        yield from flush_chunk(np.concatenate(chunk_parts))
    if preview.count < RATE * MIN_SECONDS:
        raise AudioInputError('Âm thanh quá ngắn. Hãy dùng đoạn dài ít nhất 0,25 giây.')
    if preview.count > covered[0]:
        yield 0, starts[0] / RATE, preview.count / RATE, buffers[0], None
    if preview.count > covered[1]:
        yield 1, (preview.count - len(tail)) / RATE, preview.count / RATE, tail, (fg_tail if has_fg else None)


def vietnamese_labels(expected_ids: set[int]) -> dict[int, str]:
    labels = {}
    for line in LABEL_FILE.read_text(encoding='utf-8').splitlines():
        raw_id, label = line.split('	', 1)
        label_id = int(raw_id)
        if label_id in labels or not label.strip():
            raise RuntimeError(f'Nhãn tiếng Việt trống hoặc trùng mã {label_id}.')
        labels[label_id] = label.strip()
    if labels.keys() != expected_ids:
        raise RuntimeError('Bảng nhãn tiếng Việt không khớp mã nhãn của mô hình.')
    return labels


def read_audio(filepath: str | Path) -> AudioClip:
    """Read a short sample for verify_demo; inference uses audio_blocks directly."""
    samples = []
    remaining = RATE * MAX_SECONDS
    with closing(audio_blocks(filepath)) as blocks:
        for block in blocks:
            samples.append(block[:remaining])
            remaining -= len(samples[-1])
            if not remaining:
                break
    mono = np.concatenate(samples) if samples else np.empty(0, dtype=np.float32)
    if len(mono) < RATE * MIN_SECONDS:
        raise AudioInputError('Âm thanh quá ngắn. Hãy dùng đoạn dài ít nhất 0,25 giây.')
    if not np.isfinite(mono).all():
        raise AudioInputError('Tệp chứa mẫu âm thanh không hợp lệ.')
    if np.max(np.abs(mono)) < 1e-5:
        raise AudioInputError('Đoạn âm thanh gần như im lặng.')
    return AudioClip(mono, None)


def model_location() -> tuple[str, dict]:
    local = ROOT / 'model'
    if all((local / name).is_file() for name in MODEL_FILES):
        return str(local), {'local_files_only': True}
    return MODEL_ID, {
        'revision': MODEL_REVISION,
        'cache_dir': str(ROOT / '.cache' / 'huggingface'),
        'local_files_only': os.getenv('HF_HUB_OFFLINE') == '1',
    }


class ASTHandler:
    def __init__(self, force_cpu: bool = False, ensemble: bool = False, short_tokens: bool = True):
        cuda = torch.cuda.is_available() and not force_cpu
        self.device = torch.device('cuda:0' if cuda else 'cpu')
        self.dtype = torch.float16 if cuda else torch.float32
        self.device_name = f'CUDA · {torch.cuda.get_device_name(0)} · FP16' if cuda else 'CPU · FP32'
        self.lock = Lock()
        self.batch_size = 4 if cuda else 1
        self.timeline_dir = tempfile.TemporaryDirectory(prefix='ast-timeline-')
        torch.set_num_threads(2)
        source, options = model_location()
        self.extractor = ASTFeatureExtractor.from_pretrained(source, **options)
        self.model = ASTForAudioClassification.from_pretrained(
            source, **options, dtype=self.dtype, low_cpu_mem_usage=True,
            use_safetensors=True, device_map={'': str(self.device)},
            attn_implementation='sdpa',
        ).eval()
        if self.model.config.num_labels != 527:
            raise RuntimeError('Checkpoint không khớp 527 nhãn AudioSet.')
        self.labels = vietnamese_labels(set(self.model.config.id2label))
        self.panns = None
        self.short_tokens = short_tokens
        self._stft_window = None
        self._fbank_window = None
        self._mel_banks = None
        if ensemble:
            import torchaudio.compliance.kaldi as ta_kaldi
            from panns_model import PannsInference
            self.panns = PannsInference(ROOT / 'model', self.model.config.id2label, self.device, self.dtype)
            self._stft_window = torch.hann_window(1024, device=self.device)
            mel_banks, _ = ta_kaldi.get_mel_banks(
                num_bins=self.extractor.num_mel_bins, window_length_padded=512,
                sample_freq=float(RATE), low_freq=20.0, high_freq=0.0,
                vtln_low=100.0, vtln_high=-500.0, vtln_warp_factor=1.0,
            )
            self._mel_banks = torch.nn.functional.pad(
                mel_banks, (0, 1), mode='constant', value=0.0
            ).T.contiguous().to(self.device)
            self._fbank_window = ta_kaldi._feature_window_function(
                'hanning', 400, 0.0, self.device, torch.float32
            )
            self.device_name += ' · AST + CNN14'
            self.batch_size = 16 if cuda else 1
            if cuda:
                torch.set_float32_matmul_precision('high')
                # Prime CUDA kernels once at load time so the first clip has steady latency.
                self.ensemble_batch([np.zeros(MICRO_SECONDS * RATE, dtype=np.float32)])
                torch.cuda.empty_cache()

    def _classify(self, input_values: torch.Tensor) -> tuple[torch.Tensor, float]:
        values = input_values.to(device=self.device, dtype=self.dtype)
        cuda = self.device.type == 'cuda'
        if cuda:
            torch.cuda.synchronize(self.device)
        started = time.perf_counter()
        with torch.no_grad(), torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=cuda):
            logits = self.model(input_values=values).logits
        if cuda:
            torch.cuda.synchronize(self.device)
        elapsed = (time.perf_counter() - started) * 1000
        # Compute scores in FP32 independently, since several labels may be true.
        return torch.sigmoid(logits.float()).cpu(), elapsed

    def _batch(self, windows):
        features = self.extractor(windows, sampling_rate=RATE, return_tensors='pt')['input_values']
        try:
            return self._classify(features)
        except torch.OutOfMemoryError:
            if self.device.type != 'cuda':
                raise
        torch.cuda.empty_cache()
        if len(windows) == 1:
            raise InferenceCapacityError('GPU hết VRAM ngay cả với một cửa sổ.')
        half = len(windows) // 2
        self.batch_size = max(1, half)
        first, first_ms = self._batch(windows[:half])
        second, second_ms = self._batch(windows[half:])
        return torch.cat((first, second)), first_ms + second_ms

    def predict(self, filepath: str | Path) -> Prediction:
        if self.panns is not None:
            return self.predict_multiscale(filepath)
        started = time.perf_counter()
        preview = Preview()
        maxima = np.zeros(len(self.labels), dtype=np.float32)
        count = 0
        elapsed = 0.
        batch = []
        with tempfile.NamedTemporaryFile(suffix='.f32', dir=self.timeline_dir.name, delete=False) as rows:
            path = Path(rows.name)
            try:
                def consume():
                    nonlocal count, elapsed
                    scores, forward = self._batch(batch)
                    scores = scores.numpy()
                    np.maximum(maxima, scores.max(axis=0), out=maxima)
                    rows.write(scores.tobytes())
                    count += len(batch)
                    elapsed += forward
                    batch.clear()

                with self.lock, closing(audio_blocks(filepath)) as blocks:
                    for window in sliding_windows(blocks, preview):
                        batch.append(window)
                        if len(batch) >= self.batch_size:
                            consume()
                    if batch:
                        consume()
                clip = preview.clip()
                if not np.any(np.abs(clip.peaks[:, 2:]) >= 1e-5):
                    raise AudioInputError('Đoạn âm thanh gần như im lặng.')
            except BaseException:
                rows.close()
                path.unlink(missing_ok=True)
                raise
        ordered = np.argsort(-maxima, kind='stable').tolist()
        ranked = tuple((i, self.labels[i], float(maxima[i])) for i in ordered)
        timeline = Timeline(path, count, preview.count / RATE, ranked)
        return Prediction(tuple((label, score) for _, label, score in ranked), elapsed,
                          (time.perf_counter() - started) * 1000, self.device_name, clip, timeline)

    def short_ast(self, features):
        # Remove the all-padding time patches, preserving their learned frequency/time positions.
        base = self.model.audio_spectrogram_transformer
        embedding = base.embeddings
        freq, full_steps = embedding.get_shape(self.model.config)
        patches = embedding.patch_embeddings(features)
        steps = patches.shape[1] // freq
        positions = embedding.position_embeddings
        prefix = torch.cat((embedding.cls_token, embedding.distillation_token), dim=1)
        x = torch.cat((prefix.expand(len(features), -1, -1), patches), dim=1)
        selected = positions[:, 2:].reshape(1, freq, full_steps, -1)[:, :, :steps].flatten(1, 2)
        data = base.encoder(x + torch.cat((positions[:, :2], selected), dim=1)).last_hidden_state
        data = base.layernorm(data)
        return self.model.classifier((data[:, 0] + data[:, 1]) / 2)

    def _gpu_fbank(self, raw: torch.Tensor, valid_lengths: list[int], target_frames: int) -> torch.Tensor:
        """Vectorized Kaldi log-Mel filterbank matching ASTFeatureExtractor on GPU/CPU."""
        frames = raw.float().unfold(1, 400, 160)
        frames = frames - frames.mean(dim=-1, keepdim=True)
        pre = torch.empty_like(frames)
        pre[:, :, 0] = frames[:, :, 0] * 0.03
        pre[:, :, 1:] = frames[:, :, 1:] - 0.97 * frames[:, :, :-1]
        pre.mul_(self._fbank_window)
        spec = torch.fft.rfft(pre, n=512)
        power = spec.real.square() + spec.imag.square()
        mel = torch.matmul(power, self._mel_banks).clamp_min(torch.finfo(torch.float32).eps).log()
        n_frames = mel.shape[1]
        for idx, length in enumerate(valid_lengths):
            valid_f = (length - 400) // 160 + 1
            if valid_f < n_frames:
                mel[idx, valid_f:, :] = 0.0
        if n_frames < target_frames:
            mel = torch.nn.functional.pad(mel, (0, 0, 0, target_frames - n_frames), value=0.0)
        elif n_frames > target_frames:
            mel = mel[:, :target_frames, :]
        return (mel - self.extractor.mean) / (self.extractor.std * 2.0)

    def ensemble_batch(self, waves):
        # Within a batch, padding is small and is only applied to the shortest final clip.
        valid = [max(400, len(wave)) for wave in waves]
        fft_frames = max((length - 400) // 160 + 1 for length in valid)
        if self.short_tokens:
            patch = self.model.config.patch_size
            stride = self.model.config.time_stride
            # Round up to include the last active frame in a patch.
            target_frames = max(patch, patch + max(0, (fft_frames - patch + stride - 1) // stride) * stride)
        else:
            target_frames = self.extractor.max_length
        cuda = self.device.type == 'cuda'
        try:
            pad_len = max(5200, max(valid))
            needed = [wave if len(wave) == pad_len else np.pad(wave, (0, pad_len - len(wave))) for wave in waves]
            raw = torch.from_numpy(np.stack(needed)).to(self.device)
            if cuda:
                torch.cuda.synchronize(self.device)
            start = time.perf_counter()
            with torch.no_grad():
                spec = self._gpu_fbank(raw, valid, target_frames).to(dtype=self.dtype)
                with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=cuda):
                    logits = self.short_ast(spec) if self.short_tokens else self.model(input_values=spec).logits
                    ast = torch.sigmoid(logits.float())
                    cnn = self.panns(raw)
                    mixed = ast.mul(.65).add(cnn, alpha=.35)
            if cuda:
                torch.cuda.synchronize(self.device)
            scores = mixed.cpu().numpy()
            if not np.isfinite(scores).all():
                raise RuntimeError('Ensemble trả điểm không hữu hạn.')
            return scores, (time.perf_counter() - start) * 1000
        except torch.OutOfMemoryError:
            if not cuda:
                raise
        torch.cuda.empty_cache()
        if len(waves) == 1:
            raise InferenceCapacityError('GPU hết VRAM ngay cả với một cửa sổ.')
        num = len(waves) // 2
        self.batch_size = max(1, num)
        first, first_ms = self.ensemble_batch(waves[:num])
        second, second_ms = self.ensemble_batch(waves[num:])
        return np.concatenate((first, second)), first_ms + second_ms

    def _enhance_foreground(self, wave: np.ndarray) -> np.ndarray | None:
        """Attenuate stationary background spectrum on GPU/CPU to reveal transient foreground events."""
        if len(wave) < RATE * FG_MIN_SECONDS:
            return None
        w = torch.from_numpy(wave).to(device=self.device, dtype=torch.float32)
        with torch.no_grad():
            spec = torch.stft(w, n_fft=1024, hop_length=256, window=self._stft_window, return_complex=True)
            mag = spec.abs()
            bg = torch.quantile(mag, .35, dim=1, keepdim=True)
            gain = torch.clamp(1. - .90 * (bg / (mag + 1e-8)), min=.05, max=1.)
            fg = torch.istft(spec * gain, n_fft=1024, hop_length=256, window=self._stft_window, length=len(wave))
            peak = fg.abs().max().clamp_min(1e-6)
            fg = fg * (w.abs().max() / peak)
        return fg.cpu().numpy()

    def predict_multiscale(self, filepath):
        started = time.perf_counter()
        preview = Preview()
        maxima = np.zeros(527, dtype=np.float32)
        scale_weights = np.full((2, 527), 1., dtype=np.float32)
        scale_weights[0, :] = .90
        scale_weights[0, BG_MASK] = 1.
        scale_weights[1, BG_MASK] = .80
        queues = [[], []]
        counts = [0, 0]
        elapsed = 0.
        outputs = [tempfile.NamedTemporaryFile(suffix='.scale', dir=self.timeline_dir.name, delete=False)
                   for _ in range(2)]
        paths = [Path(file.name) for file in outputs]
        macro_batch = max(1, self.batch_size // 2) if self.device.type == 'cuda' else 1
        micro_batch = max(1, self.batch_size // 2) if self.device.type == 'cuda' else 1
        try:
            def consume(scale):
                nonlocal elapsed
                batch = queues[scale]
                if not batch:
                    return
                raw_waves = [wave for _, _, wave, _ in batch]
                fg_pairs = [(i, fg) for i, (_, _, _, fg) in enumerate(batch) if fg is not None]
                if fg_pairs:
                    # Run raw and foreground-enhanced micro views together in a single GPU batch.
                    combined = raw_waves + [fg for _, fg in fg_pairs]
                    all_scores, forward = self.ensemble_batch(combined)
                    scores = all_scores[:len(batch)]
                    fg_scores = all_scores[len(batch):]
                    fg_scores[:, BG_MASK] = 0.
                    for offset, (idx, _) in enumerate(fg_pairs):
                        np.maximum(scores[idx], fg_scores[offset], out=scores[idx])
                else:
                    scores, forward = self.ensemble_batch(raw_waves)
                scores *= scale_weights[scale]
                rows = np.empty(len(batch), dtype=SCALE_ROW)
                for index, (start, end, _, _) in enumerate(batch):
                    rows[index]['start'], rows[index]['end'] = start, end
                rows['p'] = scores
                outputs[scale].write(rows.tobytes())
                np.maximum(maxima, scores.max(axis=0), out=maxima)
                counts[scale] += len(batch)
                elapsed += forward
                batch.clear()

            with self.lock, closing(audio_blocks(filepath)) as blocks:
                for scale, start, end, wave, fg_wave in multiscale_windows(blocks, preview, self._enhance_foreground):
                    queues[scale].append((start, end, wave, fg_wave))
                    limit = macro_batch if scale == 0 else micro_batch
                    if len(queues[scale]) >= limit:
                        consume(scale)
                for scale in range(2):
                    consume(scale)
            clip = preview.clip()
            if not np.any(np.abs(clip.peaks[:, 2:]) >= 1e-5):
                raise AudioInputError('Đoạn âm thanh gần như im lặng.')
            for output in outputs:
                output.close()
            files = tuple(zip(paths, counts))
            records = [np.memmap(path, mode='r', dtype=SCALE_ROW, shape=(count,)) for path, count in files if count]
            try:
                medians = tuple(float(np.median(np.concatenate([record['p'][:, i] for record in records])))
                                if maxima[i] > PROMINENCE and i not in BACKGROUND_IDS else 0. for i in range(527))
            finally:
                records.clear()
            ranked = tuple((i, self.labels[i], float(maxima[i])) for i in np.argsort(-maxima, kind='stable').tolist())
            timeline = AdaptiveTimeline(files, preview.count / RATE, ranked, medians)
            return Prediction(tuple((label, score) for _, label, score in ranked), elapsed,
                              (time.perf_counter() - started) * 1000, self.device_name, clip, timeline)
        except BaseException:
            for output in outputs:
                output.close()
            for path in paths:
                path.unlink(missing_ok=True)
            raise
