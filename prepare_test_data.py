"""Tạo bộ kiểm thử có đáp án từ đúng 15 clip WAV lẻ của ESC-50."""
import csv
import hashlib
import io
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

import librosa
import numpy as np
import requests
import soundfile as sf
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parent
BASE = 'https://raw.githubusercontent.com/karolpiczak/ESC-50/master'
RATE = 16_000
PEAK = .9

# ID và tên chính thức trong checkpoint AudioSet đang dùng.
LABELS = {
    'rain': ('Mưa', '289 Rain; 290 Raindrop; 291 Rain on surface'),
    'thunderstorm': ('Giông sấm', '286 Thunderstorm; 287 Thunder'),
    'pouring_water': ('Rót nước', '449 Pour; 445 Splash, splatter'),
    'wind': ('Gió', '283 Wind; 285 Wind noise (microphone)'),
    'keyboard_typing': ('Gõ bàn phím', '386 Computer keyboard; 384 Typing'),
    'dog': ('Chó sủa', '74 Dog; 75 Bark; 78 Bow-wow'),
    'cat': ('Mèo kêu', '81 Cat; 83 Meow'),
    'chirping_birds': ('Chim hót', '112 Bird vocalization, bird call, bird song; 113 Chirp, tweet'),
    'siren': ('Còi hú', '396 Siren'),
    'car_horn': ('Còi ô tô', '308 Vehicle horn, car horn, honking'),
    'glass_breaking': ('Kính vỡ', '443 Shatter; 441 Glass'),
    'clock_alarm': ('Chuông báo thức', '395 Alarm clock'),
    'clapping': ('Vỗ tay', '63 Clapping; 67 Applause'),
    'crying_baby': ('Em bé khóc', '23 Baby cry, infant cry; 22 Crying, sobbing'),
    'footsteps': ('Bước chân', '53 Walk, footsteps'),
}
SIMPLE = tuple(zip(
    ('dog', 'siren', 'rain', 'glass_breaking', 'keyboard_typing'),
    ('dog', 'siren', 'rain', 'glass_breaking', 'keyboard'),
))
# Hai nguồn đã nghe/đo trong demo hiện có. Các nguồn khác chọn xác định từ metadata.
PREFERRED = {'dog': '5-203128-A-0.wav', 'rain': '5-181766-A-10.wav'}


@dataclass(frozen=True)
class Track:
    label: str
    start: float
    end: float
    gain: float
    role: str
    fade: float


def scene(kind, seconds, beds, events):
    background = [Track(label, 0, seconds, gain, 'Nền', .08) for label, gain in beds]
    foreground = []
    for label, start, length, gain in events:
        end = start + length
        overlap = any(start < t.end and end > t.start for t in foreground)
        foreground.append(Track(label, start, end, gain,
                                'Sự kiện đè' if overlap else 'Sự kiện chính',
                                min(.75, length * .3) if kind == 'B' else .08))
    return kind, seconds, [*background, *foreground]


RECIPES = (
    scene('A', 22, [('rain', .42), ('wind', .37)], [
        ('dog', 4, 3, .80), ('car_horn', 11, 2, .68), ('footsteps', 19, 2.5, .70)]),
    scene('A', 24, [('keyboard_typing', .38), ('pouring_water', .44)], [
        ('siren', 5.5, 3, .72), ('glass_breaking', 15.5, 2, .76), ('clapping', 21, 2, .70)]),
    scene('A', 21, [('thunderstorm', .40), ('rain', .36)], [
        ('cat', 3, 2, .70), ('chirping_birds', 9.5, 2.5, .66), ('crying_baby', 16, 3, .74)]),
    scene('A', 23, [('pouring_water', .39), ('wind', .43)], [
        ('clock_alarm', 5, 3, .70), ('footsteps', 12, 2.5, .72), ('dog', 19.5, 2.5, .78)]),
    scene('A', 25, [('keyboard_typing', .36), ('thunderstorm', .45)], [
        ('clapping', 4, 2.5, .69), ('siren', 11.5, 4, .74), ('glass_breaking', 22, 2, .72)]),
    scene('B', 20, [('rain', .39), ('wind', .32)], [
        ('dog', 6, 4, .76), ('siren', 7, 4.5, .83), ('car_horn', 8, 2, .86)]),
    scene('B', 20, [('wind', .47)], [
        ('cat', 6, 3, .77), ('crying_baby', 7, 4, .86), ('glass_breaking', 8, 2, .81)]),
    scene('B', 20, [('pouring_water', .42), ('keyboard_typing', .33)], [
        ('clock_alarm', 7, 4, .78), ('clapping', 8, 3, .75), ('footsteps', 9.5, 3.5, .71)]),
    scene('B', 20, [('thunderstorm', .48)], [
        ('chirping_birds', 6, 3.5, .73), ('glass_breaking', 8, 2, .84), ('car_horn', 9, 2, .86)]),
    scene('B', 20, [('rain', .44), ('keyboard_typing', .32)], [
        ('siren', 6, 5, .68), ('dog', 8, 3.5, .80), ('crying_baby', 10, 4, .77)]),
    scene('C', 19, [('rain', .60)], [
        ('cat', .5, 1.5, .65), ('dog', 9.5, 2, .65), ('glass_breaking', 16.5, 2.5, .65)]),
    scene('C', 22, [('thunderstorm', .60)], [
        ('clapping', 1, 1.5, .65), ('chirping_birds', 10, 2, .65), ('car_horn', 19, 2.5, .65)]),
    scene('C', 24, [('pouring_water', .60)], [
        ('crying_baby', 2, 1.5, .65), ('clock_alarm', 11.5, 2, .65), ('footsteps', 21, 2.5, .65)]),
    scene('C', 24, [('wind', .60)], [
        ('glass_breaking', .5, 1.5, .65), ('siren', 10.5, 2, .65), ('dog', 21, 2, .65)]),
    scene('C', 25, [('keyboard_typing', .60)], [
        ('cat', 1.5, 1.5, .65), ('footsteps', 12, 2, .65), ('chirping_birds', 22.5, 2.5, .65)]),
)


def fetch(session, suffix, limit=600_000):
    with session.get(f'{BASE}/{suffix}', timeout=(15, 35), stream=True) as response:
        response.raise_for_status()
        result = bytearray()
        for block in response.iter_content(65536):
            result.extend(block)
            if len(result) > limit:
                raise ValueError(f'Tệp vượt giới hạn tải: {suffix}')
    return bytes(result)


def select_source(rows, label):
    candidates = [r for r in rows if r['category'] == label and Path(r['filename']).name == r['filename']
                  and r['filename'].endswith('.wav')]
    if not candidates:
        raise ValueError(f'Thiếu nguồn chính thức cho {label}')
    return min(candidates, key=lambda r: (
        r['filename'] != PREFERRED.get(label), r['esc10'].lower() != 'true',
        r['fold'] != '5', r['filename'],
    ))


def decode_source(path):
    with sf.SoundFile(path) as handle:
        rate = handle.samplerate
        if not 8000 <= rate <= 96000 or not 1 <= handle.channels <= 2 or handle.frames != rate * 5:
            raise ValueError(f'Nguồn không khớp WAV 5 giây: {path.name}')
        x = handle.read(dtype='float32', always_2d=True).mean(axis=1)
    if rate != RATE:
        x = librosa.resample(x, orig_sr=rate, target_sr=RATE, res_type='soxr_hq')
    if len(x) != 5 * RATE or not np.isfinite(x).all() or np.max(np.abs(x)) < .001:
        raise ValueError(f'Nguồn không hợp lệ hoặc quá nhỏ: {path.name}')
    return np.asarray(x / np.max(np.abs(x)), dtype=np.float32)


def samples(seconds):
    return round(seconds * RATE)


def strongest_segment(x, length):
    """Giữ một đoạn liền nhau, chọn theo năng lượng trung bình có bước 20 ms."""
    stride = RATE // 50
    starts = np.arange(0, len(x) - length + 1, stride)
    starts = np.append(starts, len(x) - length)
    energy = np.concatenate(([0.], np.cumsum(x * x, dtype=np.float64)))
    best = int(starts[np.argmax(energy[starts + length] - energy[starts])])
    return x[best:best + length].copy()


def loop_bed(x, length):
    # Nối chồng 120 ms để tránh tiếng bật nhân tạo tại mối nối.
    join = samples(.12)
    blend = np.linspace(0, 1, join, dtype=np.float32)
    out = np.empty(length, dtype=np.float32)
    offset = min(len(x), length)
    out[:offset] = x[:offset]
    while offset < length:
        out[offset - join:offset] *= 1 - blend
        out[offset - join:offset] += x[:join] * blend
        count = min(len(x) - join, length - offset)
        out[offset:offset + count] = x[join:join + count]
        offset += count
    return out


def render_track(track, raw):
    length = samples(track.end) - samples(track.start)
    x = loop_bed(raw, length) if track.role == 'Nền' else strongest_segment(raw, length)
    ramp_size = min(samples(track.fade), length // 2)
    ramp = np.linspace(0, 1, ramp_size, dtype=np.float32)
    x[:ramp_size] *= ramp
    x[-ramp_size:] *= ramp[::-1]
    x *= track.gain
    return x


def export_wave(path, x):
    peak = float(np.max(np.abs(x)))
    if not np.isfinite(peak) or peak <= 0:
        raise ValueError(f'Tín hiệu rỗng hoặc không hữu hạn: {path.name}')
    factor = PEAK / peak
    sf.write(path, x * factor, RATE, subtype='PCM_24')
    return factor


def validate_recipes():
    kinds = [kind for kind, _, _ in RECIPES]
    assert kinds.count('A') == kinds.count('B') == kinds.count('C') == 5
    assert {t.label for _, _, tracks in RECIPES for t in tracks} == set(LABELS)
    for kind, seconds, tracks in RECIPES:
        assert 18 <= seconds <= 25 and all(0 <= t.start < t.end <= seconds for t in tracks)
        beds = [t for t in tracks if t.role == 'Nền']
        events = [t for t in tracks if t.role != 'Nền']
        assert all(t.start == 0 and t.end == seconds for t in beds)
        if kind == 'A':
            assert len(beds) == 2 and all(.35 <= t.gain <= .45 for t in beds) and 2 <= len(events) <= 3
        elif kind == 'B':
            assert seconds == 20 and 4 <= len({t.label for t in tracks}) <= 5
            assert any(t.role == 'Sự kiện đè' for t in events)
        else:
            assert len(beds) == 1 and beds[0].gain == .60 and 2 <= len(events) <= 3
            assert all(1.5 <= t.end - t.start <= 2.5 and t.gain == .65 for t in events)


def timestamp(seconds):
    whole, fractional = divmod(round(seconds * 1000), 1000)
    minutes, second = divmod(whole, 60)
    suffix = (f'.{fractional:03d}').rstrip('0') if fractional else ''
    return f'{minutes:02d}:{second:02d}{suffix}'


def ground_truth(entries, sources, metadata_hash):
    labels = ['| Tệp | Độ khó | Thời lượng | Nhãn nguồn và nhãn đối chiếu AudioSet |',
              '|---|---|---:|---|']
    timeline = ['| Tệp | Nhãn | Khoảng chèn | Mức độ | Biên độ trước chuẩn hóa | Lên/xuống tiếng mỗi đầu |',
                '|---|---|---|---|---:|---:|']
    factors = ['| Tệp phức tạp | Hệ số chuẩn hóa toàn bản trộn |', '|---|---:|']
    for relative, kind, seconds, tracks, factor in entries:
        categories = list(dict.fromkeys(t.label for t in tracks))
        expected = '<br>'.join(f'**{LABELS[k][0]}** ({k}) → {LABELS[k][1]}' for k in categories)
        labels.append(f'| [{relative.name}]({relative.as_posix()}) | {kind} | {seconds} giây | {expected} |')
        if kind == 'Simple':
            continue
        factors.append(f'| {relative.name} | {factor:.5f} |')
        for track in tracks:
            interval = f'{timestamp(track.start)} – {timestamp(track.end)}'
            timeline.append(f'| {relative.name} | {LABELS[track.label][0]} ({track.label}) | {interval} | '
                            f'{track.role} | {track.gain:.2f} | {track.fade:.2f} giây |')
    lines = [
        '# Đáp án đối chiếu bộ kiểm thử âm thanh', '',
        'Bộ gồm **5 tệp đơn giản + 15 tệp phức tạp**. Tất cả là WAV PCM 24 bit, một kênh, 16 kHz. '
        'Mức đỉnh đích là 0,90, khoảng −0,92 dBFS.', '',
        'Bảng ghi **nhãn nguồn đã trộn**, không khẳng định bản thu ESC-50 không chứa âm phụ. '
        'Các nhãn AudioSet liệt kê là nhãn chính hoặc nhãn liên quan dùng để đối chiếu, không yêu cầu mô hình đoán tất cả. '
        'Khoảng ghi theo trục thời gian của tệp đầu ra, tính từ lúc vào đến hết đoạn giảm âm. '
        'Mốc có phần thập phân khi sự kiện bắt đầu hoặc kết thúc giữa giây. '
        'Dòng thời gian mô hình dùng cửa sổ 4 giây và bước 2 giây, có thể bao rộng hơn khoảng chèn.', '',
        '## 20 tệp và nhãn đối chiếu', '', *labels, '',
        '## Dòng thời gian của 15 bản trộn', '',
        'Biên độ là hệ số tuyến tính áp dụng sau khi chuẩn hóa đỉnh từng nguồn và trước khi chuẩn hóa toàn bản trộn. '
        'Đây không phải SNR hoặc số đo độ to cảm nhận. Nguồn nền lặp với mối nối chồng 120 ms. '
        'Sự kiện dùng đoạn liền nhau có năng lượng cao rồi làm mềm hai đầu. '
        '“Sự kiện đè” là sự kiện chèn sau và chồng thời gian với ít nhất một sự kiện trước đó.', '',
        *timeline, '', '## Hệ số đỉnh sau khi cộng bản trộn', '', *factors, '',
        '## 15 nguồn và khả năng tái lập', '',
        'Nguồn chính thức: [ESC-50 của Karol J. Piczak](https://github.com/karolpiczak/ESC-50) và '
        '[ghi công cho từng bản thu](https://github.com/karolpiczak/ESC-50/blob/master/LICENSE). '
        'ESC-50 dùng CC BY-NC 3.0; các clip thuộc ESC-10 dùng CC BY theo tài liệu kho dữ liệu. '
        'Vì bộ kiểm thử có cả hai loại clip, hãy dùng các bản trộn cho học tập và demo phi thương mại.', '',
        f'Mã SHA-256 metadata: `{metadata_hash}`.', '',
        '| Nhóm | WAV đã tải từ ESC-50 | Nguồn Freesound | Thuộc ESC-10 | SHA-256 của WAV gốc |',
        '|---|---|---|---|---|',
    ]
    for label, row in sources.items():
        name, source_id = row['filename'], row['src_file']
        lines.append(f'| {label} | [{name}]({BASE}/audio/{name}) | '
                     f'[{source_id}](https://freesound.org/s/{source_id}/) | '
                     f'{"Có" if row["esc10"].lower() == "true" else "Không"} | `{row["sha256"]}` |')
    return '\n'.join(lines) + '\n'


def verify_output(stage, entries):
    for relative, _, seconds, _, _ in entries:
        path = stage / relative
        info = sf.info(path)
        x, rate = sf.read(path, dtype='float32')
        assert (info.channels, rate, info.frames, info.subtype) == (1, RATE, samples(seconds), 'PCM_24'), path
        assert np.isfinite(x).all() and abs(float(np.max(np.abs(x))) - PEAK) < 2e-6, path


def main():
    validate_recipes()
    output = ROOT / 'test_samples'
    with tempfile.TemporaryDirectory(prefix='.prepare-test-', dir=ROOT) as temporary:
        stage = Path(temporary).resolve(strict=True)
        if stage.parent != ROOT or not stage.name.startswith('.prepare-test-'):
            raise RuntimeError('Thư mục tạm nằm ngoài dự án.')
        raw = stage / '_raw_temp'
        raw.mkdir()
        (stage / '01_simple').mkdir()
        (stage / '02_complex').mkdir()
        originals, provenance = {}, {}
        with requests.Session() as session:
            session.mount('https://', HTTPAdapter(max_retries=Retry(
                total=3, backoff_factor=.7, status_forcelist=(429, 500, 502, 503, 504))))
            metadata = fetch(session, 'meta/esc50.csv', limit=500_000)
            rows = list(csv.DictReader(io.StringIO(metadata.decode('utf-8-sig'))))
            for label in LABELS:
                row = select_source(rows, label)
                data = fetch(session, 'audio/' + row['filename'])
                local = raw / row['filename']
                local.write_bytes(data)
                originals[label] = decode_source(local)
                provenance[label] = {**row, 'sha256': hashlib.sha256(data).hexdigest()}
                print(f'Đã xác minh {len(originals):02d}/15: {label}', flush=True)
        entries = []
        for index, (label, suffix) in enumerate(SIMPLE, 1):
            relative = Path('01_simple') / f'simple_{index:02d}_{suffix}.wav'
            factor = export_wave(stage / relative, originals[label])
            entries.append((relative, 'Simple', 5, [Track(label, 0, 5, 1, 'Sự kiện chính', 0)], factor))
        for index, (kind, seconds, tracks) in enumerate(RECIPES, 1):
            relative = Path('02_complex') / f'complex_{index:02d}.wav'
            mix = np.zeros(samples(seconds), dtype=np.float32)
            for track in tracks:
                x = render_track(track, originals[track.label])
                mix[samples(track.start):samples(track.end)] += x
            factor = export_wave(stage / relative, mix)
            entries.append((relative, f'Complex - Kịch bản {kind}', seconds, tracks, factor))
        verify_output(stage, entries)
        (stage / 'GROUND_TRUTH.md').write_text(
            ground_truth(entries, provenance, hashlib.sha256(metadata).hexdigest()), encoding='utf-8')
        for name in ('01_simple', '02_complex'):
            (output / name).mkdir(parents=True, exist_ok=True)
            expected = {rel.name for rel, *_ in entries if rel.parent.name == name}
            extra = {p.name for p in (output / name).glob('*.wav')} - expected
            if extra:
                raise RuntimeError(f'Có WAV ngoài bộ kiểm thử trong {name}: {sorted(extra)}')
        for relative, *_ in entries:
            (stage / relative).replace(output / relative)
        (stage / 'GROUND_TRUTH.md').replace(output / 'GROUND_TRUTH.md')
        verify_output(output, entries)
    assert not stage.exists()
    print('Hoàn tất: 5 Simple, 15 Complex (5 A, 5 B, 5 C), 15 nguồn, đã dọn _raw_temp.', flush=True)


if __name__ == '__main__':
    main()
