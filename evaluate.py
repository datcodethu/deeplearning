"""Đánh giá AST trên đáp án công khai của 20 tệp kiểm thử tổng hợp."""
import argparse
import gc
import json
import os
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean

os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '2'
os.environ.setdefault('HF_HUB_OFFLINE', '1')

import numpy as np
import psutil
import torch

from model_handler import (ASTHandler, HOP_SECONDS, WINDOW_SECONDS, SCALE_ROW,
                           BACKGROUND_IDS, PROMINENCE, HYSTERESIS)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'test_samples'
ALIASES = {
    'dog': (74, 75, 76, 77, 78, 79, 80), 'cat': (81, 82, 83, 84, 85),
    'chirping_birds': (111, 112, 113), 'rain': (289, 290, 291),
    'thunderstorm': (286, 287), 'pouring_water': (445, 449),
    'wind': (283, 285), 'keyboard_typing': (384, 386), 'siren': (323, 324, 325, 396, 397),
    'car_horn': (308, 309), 'glass_breaking': (441, 442, 443),
    'clock_alarm': (395,), 'clapping': (63, 67), 'crying_baby': (22, 23), 'footsteps': (53,),
}
GROUPS = ('Simple', 'A', 'B', 'C')
GRID = tuple(i / 200 for i in range(1, 21)) + (.125, .15, .175, .20, .25, .30, .40, .50)
ENSEMBLE_GRID = tuple(i / 200 for i in range(5, 25))
ALIAS_IDS = sorted({i for ids in ALIASES.values() for i in ids})
POSITIONS = {i: j for j, i in enumerate(ALIAS_IDS)}
FILE_ROW = re.compile(r'^\| \[([^]]+\.wav)\]\(([^)]+)\) \| (Simple|Complex - Kịch bản [ABC]) \| \d+ giây \| (.+) \|$')
EVENT_ROW = re.compile(r'^\| (complex_\d+\.wav) \| .+ \(([a-z_]+)\) \| ([\d:.]+) – ([\d:.]+) \|')


def seconds(stamp):
    minutes, value = stamp.split(':', 1)
    return int(minutes) * 60 + float(value)


def truth():
    cases = {}
    for line in (DATA / 'GROUND_TRUTH.md').read_text(encoding='utf-8').splitlines():
        if match := FILE_ROW.match(line):
            filename, relative, kind, labels = match.groups()
            file = (DATA / relative).resolve(strict=True)
            if not file.is_relative_to(DATA.resolve()) or file.name != filename or filename in cases:
                raise ValueError(f'Đường dẫn hoặc tên trong đáp án không hợp lệ: {filename}')
            cases[filename] = {'file': file, 'group': kind if kind == 'Simple' else kind[-1],
                               'expected': set(re.findall(r'\(([a-z_]+)\) →', labels)), 'events': []}
        if match := EVENT_ROW.match(line):
            name, group, start, end = match.groups()
            cases[name]['events'].append((group, seconds(start), seconds(end)))
    files = {p.resolve() for folder in ('01_simple', '02_complex') for p in (DATA / folder).glob('*.wav')}
    if len(cases) != 20 or len(files) != 20 or {c['file'] for c in cases.values()} != files:
        raise ValueError('Danh sách WAV không khớp đúng 20 dòng đáp án.')
    if sum(len(c['events']) for c in cases.values()) != 68:
        raise ValueError('Đáp án không khớp 68 khoảng thời gian.')
    mapped_ids = set()
    for ids in ALIASES.values():
        if max(ids) >= 527 or mapped_ids.intersection(ids):
            raise ValueError('Ánh xạ chứa ID sai hoặc trùng giữa hai nhóm.')
        mapped_ids.update(ids)
    for group in GROUPS:
        items = sorted(n for n, c in cases.items() if c['group'] == group)
        if len(items) != 5:
            raise ValueError(f'Nhóm {group} không có đúng 5 tệp.')
        for i, name in enumerate(items):
            case = cases[name]
            events = case['events']
            if not case['expected'] <= ALIASES.keys() or (events and {e[0] for e in events} != case['expected']):
                raise ValueError(f'Không ánh xạ được đáp án {name}.')
            case['split'] = 'tune' if i < 3 else 'holdout'
    return cases


def decode_intervals(starts, ends, active):
    first = last = None
    for i in np.flatnonzero(active):
        if last is not None and i != last + 1:
            yield float(starts[first]), float(ends[last])
            first = None
        if first is None:
            first = i
        last = i
    if last is not None:
        yield float(starts[first]), float(ends[last])


def match(event, detected):
    start, end = event
    best_iou = max_coverage = 0.
    for a, b in detected:
        overlap = max(0., min(end, b) - max(start, a))
        coverage = overlap / (end - start)
        iou = overlap / (max(end, b) - min(start, a))
        max_coverage = max(max_coverage, coverage)
        if coverage >= .5:
            best_iou = max(best_iou, iou)
    return best_iou >= .15, max_coverage, best_iou


def ensemble_intervals(record, threshold):
    medians = np.asarray(record['medians'], dtype=np.float32)
    background = np.array([i in BACKGROUND_IDS for i in ALIAS_IDS])
    thresholds = threshold * np.where(background, 2.5, 1.)
    sustained = (~background) & (medians >= threshold * 1.5)
    scales = [(starts, ends, np.asarray(probability, dtype=np.float32))
              for starts, ends, probability in record['scales'] if starts]
    if not scales:
        return {}
    peaks = np.max([p.max(axis=0) for _, _, p in scales], axis=0)
    qualified = (peaks >= thresholds) & (background | sustained | (peaks > medians + PROMINENCE))
    win_thresholds = thresholds * HYSTERESIS
    win_prominence = medians + PROMINENCE * HYSTERESIS
    found = defaultdict(list)
    for starts, ends, p in scales:
        active = qualified & (p >= win_thresholds) & (background | sustained | (p > win_prominence))
        for label, ids in ALIASES.items():
            rows = np.flatnonzero(active[:, [POSITIONS[i] for i in ids]].any(axis=1))
            found[label].extend((starts[row], ends[row]) for row in rows)
    merged = {}
    for name, intervals in found.items():
        if not intervals:
            continue
        merged[name] = []
        for start, end in sorted(intervals):
            last = merged[name]
            if last and last[-1][1] >= start - 1e-5:
                last[-1] = (last[-1][0], max(end, last[-1][1]))
            else:
                last.append((start, end))
    return merged


def evaluate_at(cases, records, threshold, names):
    summary = []
    for name in names:
        case, record = cases[name], records[name]
        gold = case['expected']
        if 'scales' in record:
            intervals = ensemble_intervals(record, threshold)
        else:
            starts = np.asarray(record['starts'])
            ends = np.asarray(record['ends'])
            scores = np.asarray(record['scores'], dtype=np.float32)
            intervals = {label: list(decode_intervals(starts, ends, scores[:, i] >= threshold))
                         for i, label in enumerate(ALIASES) if scores[:, i].max() >= threshold}
        active = set(intervals)
        events = []
        for label, start, end in case['events']:
            detected = intervals.get(label, [])
            hit, coverage, iou = match((start, end), detected)
            events.append({'label': label, 'start': start, 'end': end, 'hit': hit, 'iou': iou,
                           'coverage': coverage, 'detected': detected})
        summary.append({'name': name, 'group': case['group'], 'split': case['split'],
                        'tp': sorted(gold & active), 'fp': sorted(active - gold),
                        'fn': sorted(gold - active), 'events': events})
    return summary


def metrics(rows):
    tp = sum(len(r['tp']) for r in rows)
    fp = sum(len(r['fp']) for r in rows)
    fn = sum(len(r['fn']) for r in rows)
    events = [e for r in rows for e in r['events']]
    return {'precision': tp / (tp + fp) if tp + fp else 0.,
            'recall': tp / (tp + fn) if tp + fn else 0.,
            'f1': 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.,
            'tp': tp, 'fp': fp, 'fn': fn, 'hits': sum(e['hit'] for e in events), 'events': len(events)}


def infer(cases, ensemble=False, short_tokens=True):
    handler = ASTHandler(ensemble=ensemble, short_tokens=short_tokens)
    if handler.device.type != 'cuda':
        raise RuntimeError('Benchmark này yêu cầu bản PyTorch CUDA chạy FP16 trên GPU.')
    records = {}
    torch.cuda.reset_peak_memory_stats()
    mem = psutil.Process()
    for name, case in cases.items():
        result = handler.predict(case['file'])
        timeline = result.timeline
        try:
            record = {'duration': timeline.duration, 'windows': timeline.windows,
                      'ms': result.inference_ms, 'processing_ms': result.processing_ms}
            if ensemble:
                record['scales'] = []
                for path, count in timeline.files:
                    if not count:
                        continue
                    store = np.memmap(path, mode='r', dtype=SCALE_ROW, shape=(count,))
                    record['scales'].append([store['start'].tolist(), store['end'].tolist(),
                                             store['p'][:, ALIAS_IDS].tolist()])
                    del store
                record['medians'] = [timeline.medians[i] for i in ALIAS_IDS]
                record['raw_top8'] = [(handler.model.config.id2label[i], score)
                                      for i, _, score in timeline.ranked[:8]]
            else:
                store = np.memmap(timeline.path, mode='r', dtype=np.float32, shape=(timeline.windows, 527))
                grouped = np.column_stack([np.max(store[:, ids], axis=1) for ids in ALIASES.values()])
                late = np.argsort(-store.max(axis=0))[:8].tolist()
                record['raw_top8'] = [(handler.model.config.id2label[i], float(store[:, i].max())) for i in late]
                del store
                starts = (np.arange(timeline.windows) * HOP_SECONDS).tolist()
                record.update(starts=starts, ends=[min(x + WINDOW_SECONDS, timeline.duration) for x in starts],
                              scores=grouped.tolist())
            records[name] = record
        finally:
            timeline.delete()
            del result
        gc.collect()
        torch.cuda.empty_cache()
        print(f'{name}: {records[name]["windows"]} cửa sổ / {records[name]["ms"]:.0f} ms', flush=True)
    info = mem.memory_info()
    return {'device': handler.device_name, 'torch': str(torch.__version__), 'ensemble': ensemble,
            'short_tokens': short_tokens if ensemble else False,
            'dtype': str(handler.dtype), 'windows': [WINDOW_SECONDS, HOP_SECONDS],
            'peak_vram_mib': torch.cuda.max_memory_allocated() / 2**20,
            'peak_reserved_mib': torch.cuda.max_memory_reserved() / 2**20,
            'peak_rss_mib': getattr(info, 'peak_wset', info.rss) / 2**20, 'records': records}


def percent(value):
    return f'{value * 100:.1f}%'


def cutoff(cases, records, ensemble=False):
    names = [name for name, c in cases.items() if c['split'] == 'tune']
    sweep = {t: metrics(evaluate_at(cases, records, t, names)) for t in (ENSEMBLE_GRID if ensemble else GRID)}
    acceptable = [t for t in sweep if sweep[t]['precision'] > .85] if ensemble else []
    best = max(acceptable or sweep.keys(), key=lambda t: (sweep[t]['f1'], sweep[t]['hits'], t))
    return best, sweep


def tail_evidence(records):
    row = records['complex_15.wav']
    if 'scales' in row:
        columns = [POSITIONS[i] for i in ALIASES['chirping_birds']]
        return sorted(
            (a, b, max(s[j] for j in columns)) for starts, ends, scores in row['scales']
            for a, b, s in zip(starts, ends, scores) if a < 25 and b > 22.5)
    col = list(ALIASES).index('chirping_birds')
    evidence = [(a, b, s[col]) for a, b, s in zip(row['starts'], row['ends'], row['scores'])
                if a < 25 and b > 22.5]
    return evidence


def render_report(cases, result, threshold, sweep):
    records = result['records']
    lines = ['# Đánh giá định lượng mô hình nhận diện âm thanh', '',
             '## Cách tính', '',
             '- Phân loại **15 nhóm đã gán nhãn**. Mỗi nhóm lấy max của các ID AudioSet trong bảng ánh xạ, '
             'rồi lấy max theo thời gian và áp ngưỡng. Không giới hạn 8 nhãn để không trộn hiệu quả đầu ra '
             'với lựa chọn hiển thị. Nhãn ngoài 15 nhóm không tính vào Precision/Recall/F1 vì nguồn chưa được '
             'gán nhãn đầy đủ cho 527 lớp. Mỗi ô điểm là micro-average trên cặp tệp/nhóm.',
             '- Một khoảng chèn được tính phát hiện nếu có một khoảng dự đoán cùng nhóm phủ ít nhất 50% '
             'đáp án và có IoU thời gian ≥ 0,15. Khoảng dự đoán gộp các cửa sổ liền nhau vượt ngưỡng.',
             '- Quét ngưỡng theo F1 trên 12 tệp (3 tệp đầu mỗi nhóm theo tên). 8 tệp còn lại dùng để đối chiếu '
             'ngưỡng; toàn bộ 20 tệp được báo cáo. Các bản trộn tái sử dụng nguồn, nên đây không phải đánh giá '
             'độc lập về nguồn thu hay bằng chứng khả năng khái quát ngoài phòng thử nghiệm.', '',
             ('Ứng viên hai tỷ lệ: macro 4/2 giây (âm thanh gốc) và micro 2/1 giây (gộp cực đại '
              'âm thanh gốc và lọc nổi bật sự kiện bằng giảm nền phổ theo khối 30 giây). '
              'CNN14 pha với AST theo tỷ lệ 35/65. Macro ưu tiên nhãn nền; micro ưu tiên nhãn ngắn. '
              'Nhãn nền dùng 2,5 lần ngưỡng; nhãn sự kiện phải vượt trung vị của chính nhãn đó thêm 0,04 '
              '(trừ tín hiệu kéo dài có trung vị ≥ 1,5 lần ngưỡng), và dòng thời gian dùng ngưỡng duy trì 0,5 lần. '
              f'Ngưỡng thử: **{threshold:.3f}**.'
              if result.get('ensemble') else
              f'Cửa sổ {result["windows"][0]} giây, bước {result["windows"][1]} giây. '
              f'Cửa sổ cuối chưa đủ 4 giây vẫn chạy qua bộ tiền xử lý của AST. Ngưỡng: **{threshold:.3f}**.'), '',
             '## Precision, Recall, F1 và tỷ lệ phát hiện sự kiện', '',
             '| Phạm vi | Ngưỡng | TP/FP/FN | Precision | Recall | F1 | Khoảng phát hiện |',
             '|---|---:|---:|---:|---:|---:|---:|']
    all_rows = evaluate_at(cases, records, threshold, cases)
    def add_metrics(name, value, rows):
        m = metrics(rows)
        hit = f'{m["hits"]}/{m["events"]} ({percent(m["hits"] / m["events"])})' if m['events'] else '—'
        lines.append(f'| {name} | {value:.3f} | {m["tp"]}/{m["fp"]}/{m["fn"]} | {percent(m["precision"])} | '
                     f'{percent(m["recall"])} | {percent(m["f1"])} | {hit} |')
    if not result.get('ensemble'):
        add_metrics('Cửa sổ hiện tại, ngưỡng cũ · 20 tệp', .15, evaluate_at(cases, records, .15, cases))
    add_metrics('Toàn bộ', threshold, all_rows)
    for group in GROUPS:
        add_metrics(group, threshold, [r for r in all_rows if r['group'] == group])
    for split in ('tune', 'holdout'):
        add_metrics(split, threshold, [r for r in all_rows if r['split'] == split])
    lines += ['', '## Quét ngưỡng (12 tệp dùng để chọn)', '',
              '| Ngưỡng | F1 | Khoảng phát hiện |', '|---:|---:|---:|']
    for t, m in sweep.items():
        lines.append(f'| {t:.3f} | {percent(m["f1"])} | {m["hits"]}/{m["events"]} |')
    lines += ['', '## Đối chiếu từng tệp', '',
              '| Tệp | Nhóm | Đúng | Thừa trong 15 nhóm | Thiếu | Khoảng phát hiện | Cửa sổ | Forward ms |',
              '|---|---|---|---|---|---:|---:|---:|']
    for r in all_rows:
        timing = records[r['name']]
        labels = ['; '.join(r[key]) or '—' for key in ('tp', 'fp', 'fn')]
        hit = f'{sum(e["hit"] for e in r["events"])}/{len(r["events"])}' if r['events'] else '—'
        lines.append(f'| {r["name"]} | {r["group"]} | {" | ".join(labels)} | {hit} | '
                     f'{timing["windows"]} | {timing["ms"]:.1f} |')
    lines += ['', '## Sự kiện sát cuối complex_15.wav', '',
              'Chim hót được chèn tại **00:22,5–00:25,0**.', '',
              '| Bắt đầu (s) | Kết thúc (s) | Điểm nhóm chim |', '|---:|---:|---:|']
    for start, end, score in tail_evidence(records):
        lines.append(f'| {start:.2f} | {end:.2f} | {percent(score)} |')
    target = next(e for r in all_rows if r['name'] == 'complex_15.wav'
                  for e in r['events'] if e['label'] == 'chirping_birds')
    detected = ', '.join(f'{a:.2f}–{b:.2f}s' for a, b in target['detected']) or 'không có'
    lines += ['', f'Ở ngưỡng {threshold:.3f}: **{"phát hiện" if target["hit"] else "bỏ sót"}**. '
              f'Khoảng dự đoán nhóm chim: {detected}.', '',
              '## Hiệu năng Windows', '',
              '| Thiết bị | Số cửa sổ | Forward TB ms/tệp | Forward TB ms/cửa sổ | Xử lý TB ms/tệp | VRAM tensor đỉnh | VRAM dành riêng đỉnh | RAM tiến trình đỉnh |',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
    windows = sum(r['windows'] for r in records.values())
    lines.append(f'| {result["device"]} | {windows} | {mean(r["ms"] for r in records.values()):.1f} | '
                 f'{sum(r["ms"] for r in records.values()) / windows:.1f} | '
                 f'{mean(r["processing_ms"] for r in records.values()):.1f} | {result["peak_vram_mib"]:.1f} MiB | '
                 f'{result["peak_reserved_mib"]:.1f} MiB | {result["peak_rss_mib"]:.1f} MiB |')
    lines += ['', f'PyTorch {result["torch"]}; trọng số {result["dtype"]}. Forward đồng bộ CUDA, gồm cả lần đầu, '
              'chưa gồm vẽ biểu đồ hoặc truyền qua giao diện. VRAM là thống kê bộ cấp phát PyTorch; '
              'RAM là peak working set của tiến trình, không phải tổng RAM máy.', '',
              '## Mã nhãn AudioSet được chấm', '']
    lines += [f'- `{name}`: {", ".join(map(str, ids))}.' for name, ids in ALIASES.items()]
    lines += ['', '## Đối chiếu 68 khoảng chèn', '',
              '| Tệp | Nhóm | Đáp án (s) | Khoảng dự đoán giao nhau (s) | Phủ nhiều nhất | IoU đủ nửa mốc | Kết quả |',
              '|---|---|---|---|---:|---:|---|']
    for row in all_rows:
        for event in row['events']:
            start, end = event['start'], event['end']
            intervals = ', '.join(f'{a:g}–{b:g}' for a, b in event['detected'] if a < end and b > start) or '—'
            lines.append(f'| {row["name"]} | {event["label"]} | {start:g}–{end:g} | {intervals} | '
                         f'{percent(event["coverage"])} | {event["iou"]:.2f} | {"Đúng" if event["hit"] else "Hụt"} |')
    return '\n'.join(lines) + '\n'


def comparison_report(cases, baseline, candidate, accepted):
    rows = ['# Đối chiếu AST và AST + CNN14 trên 20 tệp', '',
            'Cùng đáp án, 15 nhóm AudioSet và phép tính micro-average. Chọn ngưỡng trên 12 tệp, '
            '8 tệp còn lại chỉ để đối chiếu. Ứng viên ưu tiên ngưỡng có precision >85% trên tập chọn '
            'nếu có, rồi chọn F1 cao nhất. Đây là bộ kiểm thử nội bộ với nguồn thu tái sử dụng.', '',
            '| Cấu hình | Ngưỡng | Precision | Recall | F1 | Khoảng đúng | Forward ms/tệp | Xử lý ms/tệp | VRAM tensor đỉnh | RAM đỉnh |',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    outcomes = []
    for name, data in [('AST 4/2 (trước)', baseline), ('AST + CNN14, 4/2 và 2/1 (thử)', candidate)]:
        checks = evaluate_at(cases, data['records'], data['threshold'], cases)
        m = metrics(checks)
        times = data['records'].values()
        rows.append(f'| {name} | {data["threshold"]:.3f} | {percent(m["precision"])} | '
                    f'{percent(m["recall"])} | {percent(m["f1"])} | {m["hits"]}/{m["events"]} | '
                    f'{mean(r["ms"] for r in times):.1f} | {mean(r["processing_ms"] for r in times):.1f} | '
                    f'{data["peak_vram_mib"]:.1f} MiB | {data["peak_rss_mib"]:.1f} MiB |')
        holdout = metrics([row for row in checks if row['split'] == 'holdout'])
        outcomes.append((name, holdout, next(r for r in checks if r['name'] == 'complex_15.wav')))
    rows += ['', 'Thời gian xử lý gồm đọc, đặc trưng và suy luận, chưa gồm vẽ biểu đồ. '
              'Forward gồm lượt đầu; cả hai đo trên RTX 4050 FP16.', '',
              '**Quyết định:** ' + ('Đặt ensemble làm mặc định.' if accepted else
                                    'Giữ AST và ngưỡng của bản trước làm mặc định. Ứng viên chưa qua cổng chất lượng và tốc độ.'), '',
              'Cổng triển khai yêu cầu Precision >85%, F1 >78%, cả hai tăng tối thiểu 0,5 điểm % so với '
              'bản trước, và thời gian xử lý trung bình <600 ms/tệp.', '',
              '## Kiểm tra riêng complex_15.wav và tập đối chiếu', '',
              '| Cấu hình | F1 trên 8 tệp | Mèo kêu | Bước chân | Chim hót |',
              '|---|---:|---|---|---|']
    for name, holdout, sample in outcomes:
        markers = ['Có' if next(e for e in sample['events'] if e['label'] == key)['hit'] else 'Hụt'
                   for key in ('cat', 'footsteps', 'chirping_birds')]
        rows.append(f'| {name} | {percent(holdout["f1"])} | {" | ".join(markers)} |')
    return '\n'.join(rows) + '\n'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--scores', type=Path, default=ROOT / 'evaluation-scores.json')
    parser.add_argument('--baseline-only', action='store_true')
    parser.add_argument('--full-ast-tokens', action='store_true', help='Giữ mọi token đệm của AST khi thử ensemble.')
    parser.add_argument('--report', type=Path, default=ROOT / 'EVALUATION_REPORT.md')
    args = parser.parse_args()
    cases = truth()
    available = (ROOT / 'model' / 'Cnn14_16k_mAP=0.438.pth').is_file()
    if args.baseline_only or not available:
        result = infer(cases)
        target, values = cutoff(cases, result['records'])
        result['threshold'] = target
        args.scores.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
        args.report.write_text(render_report(cases, result, target, values), encoding='utf-8')
        settings = {'threshold': target, 'ensemble': False}
    else:
        if args.scores.is_file():
            baseline = json.loads(args.scores.read_text(encoding='utf-8'))
            if baseline.get('ensemble') or set(baseline['records']) != set(cases):
                raise ValueError('Kết quả đối chiếu AST không khớp bộ 20 tệp.')
        else:
            baseline = infer(cases)
            baseline['threshold'], _ = cutoff(cases, baseline['records'])
            args.scores.write_text(json.dumps(baseline, ensure_ascii=False, indent=2), encoding='utf-8')
            gc.collect()
            torch.cuda.empty_cache()
        result = infer(cases, ensemble=True, short_tokens=not args.full_ast_tokens)
        target, values = cutoff(cases, result['records'], ensemble=True)
        result['threshold'] = target
        (args.report.parent / 'evaluation-ensemble.json').write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
        before = metrics(evaluate_at(cases, baseline['records'], baseline['threshold'], cases))
        after = metrics(evaluate_at(cases, result['records'], target, cases))
        latency = mean(r['processing_ms'] for r in result['records'].values())
        accepted = (after['precision'] > .85 and after['f1'] > .78 and latency < 600 and
                    all(after[m] - before[m] >= .005 for m in ('precision', 'f1')))
        overview = comparison_report(cases, baseline, result, accepted)
        detail = render_report(cases, result, target, values)
        args.report.write_text(overview + '\n' + detail.replace('# Đánh giá', '## Chi tiết ứng viên · Đánh giá', 1),
                               encoding='utf-8')
        settings = {'threshold': target if accepted else baseline['threshold'], 'ensemble': accepted,
                    'trial_threshold': target, 'short_tokens': result['short_tokens']}
        print(f'Trước: P={before["precision"]:.3f} F1={before["f1"]:.3f}. '
              f'Sau: P={after["precision"]:.3f} F1={after["f1"]:.3f} latency={latency:.1f} ms. '
              f'Áp dụng={accepted}', flush=True)
    if args.report.resolve() == ROOT / 'EVALUATION_REPORT.md':
        (ROOT / 'evaluation-settings.json').write_text(
            json.dumps(settings, indent=2) + '\n', encoding='utf-8')
    print(f'Ngưỡng: {target:.3f}; điểm chim ở đuôi: {tail_evidence(result["records"])}', flush=True)
    print(f'Đã lưu {args.report}', flush=True)


if __name__ == '__main__':
    main()
