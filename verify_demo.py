"""Exercise real inference, file handling and rendering without a browser."""
import argparse
import json
import os
import statistics
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '2'

import numpy as np
import psutil
import soundfile as sf
import torch

from model_handler import ASTHandler, AudioInputError, RATE, read_audio
from visualizer import mel_spectrogram, waveform


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('audio', type=Path)
    parser.add_argument('--mix-with', type=Path)
    parser.add_argument('--cpu', action='store_true')
    parser.add_argument('--runs', type=int, default=12)
    parser.add_argument('--output', type=Path, default=Path('verification.json'))
    args = parser.parse_args()
    if args.runs < 2:
        parser.error('--runs must be at least 2')
    clip = read_audio(args.audio)
    samples = clip.samples
    if args.mix_with:
        other = read_audio(args.mix_with).samples
        duration = min(len(samples), len(other))
        # Equal peak amplitudes reduce the chance of one source masking the other.
        samples = (.45 * samples[:duration] / np.max(np.abs(samples)) +
                   .45 * other[:duration] / np.max(np.abs(other)))

    handler = ASTHandler(force_cpu=args.cpu)
    if handler.device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    with TemporaryDirectory(prefix='ast-verify-') as temp:
        root = Path(temp)
        prepared = root / 'comparison.wav'
        sf.write(prepared, samples, RATE)
        result = handler.predict(prepared)
        assert len(result.scores) == 527
        assert all(0 <= p <= 1 for _, p in result.scores)
        assert all(result.scores[i][1] >= result.scores[i + 1][1] for i in range(526))
        warm = [handler.predict(prepared) for _ in range(args.runs)]
        codecs = {}
        for suffix, format in [('wav', 'WAV'), ('flac', 'FLAC'), ('ogg', 'OGG'), ('mp3', 'MP3')]:
            file = root / f'test.{suffix}'
            sf.write(file, samples, RATE, format=format)
            decoded = read_audio(file)
            assert abs(decoded.seconds - result.clip.seconds) < .1
            codecs[suffix] = round(decoded.seconds, 3)
        empty = root / 'empty.wav'
        empty.touch()
        short = root / 'short.wav'
        sf.write(short, samples[:1000], RATE)
        bad = root / 'unsupported.wav'
        bad.write_text('invalid audio', encoding='utf-8')
        long = root / 'long.wav'
        sf.write(long, np.tile(samples, 4), RATE)
        assert read_audio(long).seconds == 10
        for file in [empty, short, bad]:
            try:
                read_audio(file)
                raise AssertionError(f'Invalid audio passed: {file.name}')
            except AudioInputError:
                pass
        image_sizes = [waveform(result.clip).size, mel_spectrogram(result.clip).size]
        assert all(width > 0 and height > 0 for width, height in image_sizes)

    durations = sorted(r.inference_ms for r in warm)
    report = {
        'source_audio': [p.name for p in (args.audio, args.mix_with) if p],
        'prepared_input': 'mix of two real clips' if args.mix_with else 'single clip',
        'device': result.device,
        'torch': str(torch.__version__),
        'model_dtype': str(next(handler.model.parameters()).dtype),
        'class_count': len(result.scores),
        'first_forward_ms': round(result.inference_ms, 2),
        'warm_forward_ms': {'runs': len(warm), 'mean': round(statistics.mean(durations), 2),
                            'p50': round(statistics.median(durations), 2),
                            'p95': round(durations[int(np.ceil(.95 * len(durations))) - 1], 2)},
        'warm_processing_ms_mean': round(statistics.mean(r.processing_ms for r in warm), 2),
        'top5': result.scores[:5],
        'scores_at_default_threshold': sum(p >= .20 for _, p in result.scores),
        'total_sigmoid_score': round(sum(p for _, p in result.scores), 4),
        'codecs_seconds': codecs,
        'invalid_cases': ['empty', 'too short', 'unsupported codec'],
        'plots_size': image_sizes,
        'peak_process_rss_mib': round(getattr(psutil.Process().memory_info(), 'peak_wset',
                                             psutil.Process().memory_info().rss) / 2**20, 1),
    }
    if handler.device.type == 'cuda':
        report.update(peak_torch_allocated_vram_mib=round(torch.cuda.max_memory_allocated() / 2**20, 1))
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(args.output.read_text(encoding='utf-8'), flush=True)


if __name__ == '__main__':
    main()
