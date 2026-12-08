"""Multimodal Fall Detection & Phone Alert Module (Audio-Triggered Vision).

Combines AST + PANNs CNN14 audio events with lazy-loaded YOLOv8n-pose posture
verification and zero-dependency ntfy.sh mobile push notifications.
"""
from __future__ import annotations

import gc
import html
import json
import math
import re
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from threading import Lock
from typing import Any

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
POSE_WEIGHTS_PATH = ROOT / 'model' / 'yolov8n-pose.pt'
NTFY_ENDPOINT = 'https://ntfy.sh'
NTFY_TIMEOUT = 5
FALLBACK_STRIDE_SEC = 0.8
MAX_FALLBACK_FRAMES = 90

# Keywords matching both consolidated Vietnamese labels and raw Vietnamese/English AudioSet tags.
FALL_AUDIO_KEYWORDS: tuple[str, ...] = (
    'va đập',
    'tiếng gõ',
    'té ngã',
    'rơi',
    'đập',
    'nổ',
    'la hét',
    'hét',
    'kêu cứu',
    'khóc',
    'rên',
    'kính vỡ',
    'vỡ tan',
    'gãy vỡ',
    'đổ vỡ',
    'sập mạnh',
    'cộc trầm',
    'thump',
    'thud',
    'bang',
    'smash',
    'crash',
    'slam',
    'knock',
    'screaming',
    'shout',
    'yell',
    'groan',
    'grunt',
    'crying',
    'shatter',
    'breaking',
)

# Phrases that contain a substring like "rơi" but are clearly ambient rain, not a fall impact.
_NON_FALL_EXCLUSIONS: tuple[str, ...] = (
    'mưa rơi',
    'giọt mưa',
    'raindrop',
    'rain on surface',
)

_POSE_LOCK = Lock()
_POSE_MODEL = None


@dataclass(frozen=True)
class FallDetectionResult:
    level: str  # 'danger' | 'warning' | 'info' | 'safe'
    title: str
    reason: str
    video_time_sec: float | None
    audio_triggers: tuple[tuple[str, float, float | None], ...]  # (label, score, time_sec)
    mode_used: str  # 'audio_triggered' | 'fallback_scan' | 'audio_plus_fallback'
    frames_checked: int
    person_detected: bool
    is_fallen: bool
    upright_before_fall: bool
    aspect_ratio: float | None
    torso_angle_deg: float | None
    vision_ms: float
    evidence_rgb: np.ndarray | None
    evidence_jpeg: bytes | None


def _matches_fall_audio(label: str) -> bool:
    text = label.casefold().strip()
    if not text:
        return False
    if any(excl in text for excl in _NON_FALL_EXCLUSIONS):
        return False
    return any(keyword in text for keyword in FALL_AUDIO_KEYWORDS)


def _classify_posture_metrics(
    width: float,
    height: float,
    torso_angle_deg: float | None,
) -> tuple[bool, bool, float]:
    """Classify a person bounding box + torso tilt angle into (is_fallen, is_upright, aspect_ratio)."""
    aspect_ratio = float(width) / max(float(height), 1.0)
    is_fallen = (aspect_ratio >= 1.15) or (
        torso_angle_deg is not None and torso_angle_deg >= 55.0 and aspect_ratio >= 0.90
    )
    is_upright = aspect_ratio <= 0.80
    return is_fallen, is_upright, aspect_ratio


def _get_pose_model():
    """Lazy-load YOLOv8n-pose once on demand to conserve VRAM and RAM."""
    global _POSE_MODEL
    if _POSE_MODEL is not None:
        return _POSE_MODEL
    with _POSE_LOCK:
        if _POSE_MODEL is not None:
            return _POSE_MODEL
        from ultralytics import YOLO

        POSE_WEIGHTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        if POSE_WEIGHTS_PATH.is_file():
            model = YOLO(str(POSE_WEIGHTS_PATH))
        else:
            # Let Ultralytics download yolov8n-pose.pt into model/ so it stays inside the project.
            model = YOLO(str(POSE_WEIGHTS_PATH))
        _POSE_MODEL = model
        return _POSE_MODEL


def _analyze_person_posture(frame_bgr: np.ndarray, model=None) -> dict[str, Any]:
    """Run YOLOv8n-pose on a single BGR frame and analyze person bounding box & COCO keypoints."""
    if model is None:
        model = _get_pose_model()

    use_cuda = torch.cuda.is_available()
    device = 0 if use_cuda else 'cpu'
    with torch.no_grad():
        results = model.predict(
            frame_bgr,
            verbose=False,
            conf=0.35,
            imgsz=640,
            device=device,
        )

    res = results[0]
    boxes = res.boxes.xyxy.cpu().numpy() if res.boxes is not None and len(res.boxes) else np.empty((0, 4))
    kpts = (
        res.keypoints.data.cpu().numpy()
        if res.keypoints is not None and res.keypoints.data is not None and len(res.keypoints.data)
        else None
    )

    has_fallen = False
    has_upright = False
    best_ar: float | None = None
    best_angle: float | None = None
    best_fallen_score = -1.0

    for idx, box in enumerate(boxes):
        x1, y1, x2, y2 = [float(v) for v in box[:4]]
        width = max(1.0, x2 - x1)
        height = max(1.0, y2 - y1)

        torso_angle: float | None = None
        if kpts is not None and idx < len(kpts) and kpts.shape[1] >= 13:
            person_kp = kpts[idx]
            shoulders = [
                person_kp[k, :2]
                for k in (5, 6)
                if person_kp[k, 2] >= 0.25 and (person_kp[k, 0] > 0 or person_kp[k, 1] > 0)
            ]
            hips = [
                person_kp[k, :2]
                for k in (11, 12)
                if person_kp[k, 2] >= 0.25 and (person_kp[k, 0] > 0 or person_kp[k, 1] > 0)
            ]
            if shoulders and hips:
                sh_mid = np.mean(shoulders, axis=0)
                hip_mid = np.mean(hips, axis=0)
                dx = abs(float(hip_mid[0] - sh_mid[0]))
                dy = abs(float(hip_mid[1] - sh_mid[1]))
                if dx > 1.0 or dy > 1.0:
                    torso_angle = math.degrees(math.atan2(dx, max(dy, 1e-6)))

        is_fallen, is_upright, aspect_ratio = _classify_posture_metrics(width, height, torso_angle)
        if is_fallen:
            has_fallen = True
            score = aspect_ratio + ((torso_angle or 0.0) / 90.0)
            if score > best_fallen_score:
                best_fallen_score = score
                best_ar = aspect_ratio
                best_angle = torso_angle
        else:
            if is_upright:
                has_upright = True
            if not has_fallen and (best_ar is None or aspect_ratio > best_ar):
                best_ar = aspect_ratio
                best_angle = torso_angle

    annotated_bgr = res.plot()
    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
    return {
        'person_count': int(len(boxes)),
        'has_fallen': has_fallen,
        'has_upright': has_upright,
        'aspect_ratio': best_ar,
        'torso_angle_deg': best_angle,
        'annotated_bgr': annotated_bgr,
        'annotated_rgb': annotated_rgb,
    }


def _encode_jpeg(frame_bgr: np.ndarray | None) -> bytes | None:
    if frame_bgr is None:
        return None
    ok, buf = cv2.imencode('.jpg', frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    return buf.tobytes() if ok else None


def _read_frame_at(cap: cv2.VideoCapture, ts_sec: float, duration: float) -> tuple[float, np.ndarray] | None:
    clamped = max(0.0, min(ts_sec, max(0.0, duration - 0.04)))
    cap.set(cv2.CAP_PROP_POS_MSEC, clamped * 1000.0)
    ok, frame = cap.read()
    if not ok or frame is None:
        return None
    actual = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
    return (actual if actual > 0 else clamped), frame


def _extract_audio_triggers(
    audio_scores: list[Any] | tuple[Any, ...] | None,
    audio_timeline: list[Any] | tuple[Any, ...] | None,
    min_audio_score: float,
) -> tuple[list[tuple[str, float, float]], list[tuple[str, float, float | None]]]:
    """Return (timeline_hits, all_matched_triggers) for fall-related audio events."""
    timeline_hits: list[tuple[str, float, float]] = []  # (label, score, t_hit)
    matched_summary: dict[str, tuple[float, float | None]] = {}

    if audio_timeline:
        for row in audio_timeline:
            if len(row) < 4:
                continue
            label, start, end, score = str(row[0]), float(row[1]), float(row[2]), float(row[3])
            if score < min_audio_score or not _matches_fall_audio(label):
                continue
            t_hit = start if (end - start) <= 2.5 else (start + 0.5)
            timeline_hits.append((label, score, t_hit))
            prev = matched_summary.get(label)
            if prev is None or score > prev[0]:
                matched_summary[label] = (score, t_hit)

    if audio_scores:
        for item in audio_scores:
            if hasattr(item, 'label') and hasattr(item, 'score'):
                label, score = str(item.label), float(item.score)
                members = getattr(item, 'members', ())
            elif isinstance(item, (tuple, list)) and len(item) >= 2:
                label, score = str(item[0]), float(item[1])
                members = ()
            else:
                continue
            if score < min_audio_score:
                continue
            if _matches_fall_audio(label) or any(_matches_fall_audio(str(m)) for m in members):
                prev = matched_summary.get(label)
                if prev is None or score > prev[0]:
                    matched_summary[label] = (score, prev[1] if prev else None)

    timeline_hits.sort(key=lambda item: -item[1])
    # Deduplicate nearby timestamps (within 2.5s) and keep top 3 triggers for bounded latency.
    selected_hits: list[tuple[str, float, float]] = []
    for hit in timeline_hits:
        if all(abs(hit[2] - prev[2]) >= 2.5 for prev in selected_hits):
            selected_hits.append(hit)
        if len(selected_hits) >= 3:
            break

    summary_list = sorted(
        [(lbl, sc, ts) for lbl, (sc, ts) in matched_summary.items()],
        key=lambda item: -item[1],
    )
    return selected_hits, summary_list


@contextmanager
def prepare_audio_source(video_path: str | Path):
    """Yield a path readable by ASTHandler.predict() for mp4/avi/mov/mkv videos."""
    source = Path(video_path)
    if source.suffix.lower() == '.mp4':
        yield source
        return

    ffmpeg = shutil.which('ffmpeg')
    if not ffmpeg:
        raise RuntimeError('Cần FFmpeg trong PATH để trích xuất âm thanh từ video.')

    tmp_file = tempfile.NamedTemporaryFile(suffix='.wav', prefix='fall-audio-', delete=False)
    tmp_path = Path(tmp_file.name)
    tmp_file.close()
    try:
        command = [
            ffmpeg, '-nostdin', '-y', '-hide_banner', '-loglevel', 'error',
            '-i', str(source.resolve()),
            '-map', '0:a:0', '-vn', '-sn', '-dn',
            '-ac', '1', '-ar', '16000', '-c:a', 'pcm_s16le',
            str(tmp_path),
        ]
        proc = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding='utf-8',
            errors='replace',
            timeout=30,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
        )
        if proc.returncode != 0 or not tmp_path.is_file() or tmp_path.stat().st_size <= 44:
            raise ValueError('Video không có luồng âm thanh hoặc không giải mã được.')
        yield tmp_path
    finally:
        tmp_path.unlink(missing_ok=True)


def detect_fall_multimodal(
    video_path: str | Path,
    audio_scores: list[Any] | tuple[Any, ...] | None,
    audio_timeline: list[Any] | tuple[Any, ...] | None,
    min_audio_score: float = 0.08,
    pose_model=None,
) -> FallDetectionResult:
    """Audio-triggered YOLOv8n-pose verification with silent-fall fallback scanning."""
    started = time.perf_counter()
    source = Path(video_path)
    if not source.is_file():
        raise FileNotFoundError(f'Không tìm thấy tệp video: {source}')

    timeline_hits, matched_triggers = _extract_audio_triggers(audio_scores, audio_timeline, min_audio_score)
    has_fall_audio = bool(matched_triggers)

    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise RuntimeError('Không mở được tệp video bằng OpenCV. Hãy kiểm tra định dạng tệp.')

    frames_checked = 0
    person_detected = False
    fallen_found = False
    upright_before_fall = False
    fall_time_sec: float | None = None
    best_ar: float | None = None
    best_angle: float | None = None
    best_evidence_bgr: np.ndarray | None = None
    best_evidence_rgb: np.ndarray | None = None
    fallback_frame_bgr: np.ndarray | None = None
    fallback_frame_rgb: np.ndarray | None = None
    fallback_time_sec: float | None = None
    mode_used = 'audio_triggered'

    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
        duration = frame_count / fps if (fps > 0 and frame_count > 0) else 0.0
        model = pose_model if pose_model is not None else _get_pose_model()

        def inspect_at(ts: float) -> tuple[float, dict[str, Any]] | None:
            nonlocal frames_checked, person_detected, fallback_frame_bgr, fallback_frame_rgb, fallback_time_sec
            got = _read_frame_at(cap, ts, duration if duration > 0 else ts + 0.1)
            if got is None:
                return None
            actual_t, frame = got
            posture = _analyze_person_posture(frame, model=model)
            frames_checked += 1
            if posture['person_count'] > 0:
                person_detected = True
                if fallback_frame_bgr is None:
                    fallback_frame_bgr = posture['annotated_bgr']
                    fallback_frame_rgb = posture['annotated_rgb']
                    fallback_time_sec = actual_t
            elif fallback_frame_bgr is None:
                fallback_frame_bgr = posture['annotated_bgr']
                fallback_frame_rgb = posture['annotated_rgb']
                fallback_time_sec = actual_t
            return actual_t, posture

        # 1. Primary Audio-Triggered Vision path
        if timeline_hits:
            for _, _, t_hit in timeline_hits:
                saw_upright_pre = False
                for delta in (-2.0, -1.0):
                    if t_hit + delta < 0:
                        continue
                    checked = inspect_at(t_hit + delta)
                    if checked and checked[1]['has_upright']:
                        saw_upright_pre = True

                for delta in (0.0, 0.5, 1.0, 1.5):
                    target_t = t_hit + delta
                    if duration > 0 and target_t > duration:
                        continue
                    checked = inspect_at(target_t)
                    if not checked:
                        continue
                    actual_t, posture = checked
                    if posture['has_fallen']:
                        fallen_found = True
                        fall_time_sec = actual_t
                        upright_before_fall = saw_upright_pre
                        best_ar = posture['aspect_ratio']
                        best_angle = posture['torso_angle_deg']
                        best_evidence_bgr = posture['annotated_bgr']
                        best_evidence_rgb = posture['annotated_rgb']
                        break
                if fallen_found:
                    break

        # 2. Fallback light scan (silent falls or missed audio timestamps)
        if not fallen_found:
            mode_used = 'audio_plus_fallback' if timeline_hits else 'fallback_scan'
            if duration <= 0:
                # Stream sequentially if container omits duration metadata
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                idx = 0
                step = max(1, int(round(fps * FALLBACK_STRIDE_SEC)))
                saw_upright_so_far = False
                while frames_checked < MAX_FALLBACK_FRAMES:
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        break
                    if idx % step == 0:
                        actual_t = idx / max(fps, 1.0)
                        posture = _analyze_person_posture(frame, model=model)
                        frames_checked += 1
                        if posture['person_count'] > 0:
                            person_detected = True
                        if fallback_frame_bgr is None or (posture['person_count'] > 0 and not fallen_found):
                            fallback_frame_bgr = posture['annotated_bgr']
                            fallback_frame_rgb = posture['annotated_rgb']
                            fallback_time_sec = actual_t
                        if posture['has_fallen']:
                            fallen_found = True
                            fall_time_sec = actual_t
                            upright_before_fall = saw_upright_so_far
                            best_ar = posture['aspect_ratio']
                            best_angle = posture['torso_angle_deg']
                            best_evidence_bgr = posture['annotated_bgr']
                            best_evidence_rgb = posture['annotated_rgb']
                            break
                        if posture['has_upright']:
                            saw_upright_so_far = True
                    idx += 1
            else:
                n_steps = max(1, int(math.floor(duration / FALLBACK_STRIDE_SEC)) + 1)
                stride = FALLBACK_STRIDE_SEC if n_steps <= MAX_FALLBACK_FRAMES else (duration / MAX_FALLBACK_FRAMES)
                timestamps = [min(duration - 0.04, i * stride) for i in range(min(n_steps, MAX_FALLBACK_FRAMES))]
                saw_upright_so_far = False
                for ts in timestamps:
                    checked = inspect_at(ts)
                    if not checked:
                        continue
                    actual_t, posture = checked
                    if posture['has_fallen']:
                        fallen_found = True
                        fall_time_sec = actual_t
                        upright_before_fall = saw_upright_so_far
                        best_ar = posture['aspect_ratio']
                        best_angle = posture['torso_angle_deg']
                        best_evidence_bgr = posture['annotated_bgr']
                        best_evidence_rgb = posture['annotated_rgb']
                        break
                    if posture['has_upright']:
                        saw_upright_so_far = True
    finally:
        cap.release()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    vision_ms = (time.perf_counter() - started) * 1000.0
    evidence_bgr = best_evidence_bgr if best_evidence_bgr is not None else fallback_frame_bgr
    evidence_rgb = best_evidence_rgb if best_evidence_rgb is not None else fallback_frame_rgb
    evidence_jpeg = _encode_jpeg(evidence_bgr)

    audio_desc = ', '.join(f'{lbl} ({sc * 100:.1f}%)' for lbl, sc, _ in matched_triggers[:3])

    # 3. 4-Level Cross-Verification
    if fallen_found and (has_fall_audio or upright_before_fall):
        level = 'danger'
        title = 'KHẨN CẤP: PHÁT HIỆN NGƯỜI TÉ NGÃ'
        reasons = []
        if has_fall_audio:
            reasons.append(f'Âm thanh phát hiện dấu hiệu va đập/cầu cứu ({audio_desc})')
        if upright_before_fall:
            reasons.append('YOLO-Pose xác nhận chuyển trạng thái rõ từ đứng sang nằm ngang')
        else:
            reasons.append('YOLO-Pose xác nhận tư thế nằm ngang bất thường')
        reason = '; '.join(reasons) + '.'
    elif fallen_found:
        level = 'warning'
        title = 'CẢNH BÁO: PHÁT HIỆN NGƯỜI NẰM NGANG'
        reason = (
            'YOLO-Pose phát hiện người ở tư thế nằm ngang nhưng không ghi nhận âm thanh va đập rõ '
            '(có thể là té ngã im lặng hoặc người đang nằm nghỉ).'
        )
    elif has_fall_audio:
        level = 'info'
        title = 'LOẠI BỎ BÁO ĐỘNG GIẢ (KHÔNG CÓ NGƯỜI NGÃ)'
        reason = (
            f'Âm thanh ghi nhận {audio_desc}, nhưng YOLOv8n-pose đã kiểm tra khung hình liên quan '
            'và xác minh không có người bị té ngã (nhiều khả năng là rơi đồ vật hoặc thú cưng).'
        )
        fall_time_sec = matched_triggers[0][2] if matched_triggers else fallback_time_sec
    else:
        level = 'safe'
        title = 'AN TOÀN: HOẠT ĐỘNG BÌNH THƯỜNG'
        reason = 'Cả luồng âm thanh (AST + CNN14) và khung xương tư thế (YOLOv8n-pose) đều không ghi nhận dấu hiệu té ngã.'
        fall_time_sec = fallback_time_sec

    return FallDetectionResult(
        level=level,
        title=title,
        reason=reason,
        video_time_sec=fall_time_sec,
        audio_triggers=tuple(matched_triggers),
        mode_used=mode_used,
        frames_checked=frames_checked,
        person_detected=person_detected,
        is_fallen=fallen_found,
        upright_before_fall=upright_before_fall,
        aspect_ratio=best_ar,
        torso_angle_deg=best_angle,
        vision_ms=vision_ms,
        evidence_rgb=evidence_rgb,
        evidence_jpeg=evidence_jpeg,
    )


def _clean_topic(topic: str) -> str:
    cleaned = re.sub(r'[^A-Za-z0-9_-]', '', (topic or '').strip())
    return cleaned


def _format_sec(seconds: float | None) -> str:
    if seconds is None:
        return '—'
    whole = max(0, int(round(seconds)))
    return f'{whole // 60:02d}:{whole % 60:02d} ({seconds:.1f}s)'


def send_ntfy_fall_alert(topic: str, result: FallDetectionResult) -> dict[str, Any]:
    """Send UTF-8 JSON alert + optional YOLO JPEG evidence to ntfy.sh (timeout=5s, never crashes)."""
    if result.level not in ('danger', 'warning'):
        return {'sent': False, 'ok': True, 'message': 'Không cần đẩy cảnh báo điện thoại ở mức an toàn/báo động giả.'}

    clean = _clean_topic(topic)
    if not clean:
        return {'sent': False, 'ok': False, 'message': 'Tên kênh ntfy trống hoặc không hợp lệ (chỉ gồm chữ, số, _, -).'}

    now_str = datetime.now().strftime('%H:%M:%S %d/%m/%Y')
    priority = 5 if result.level == 'danger' else 4
    tags = ['rotating_light', 'warning'] if result.level == 'danger' else ['warning']
    lines = [
        f'Mức độ: {"KHẨN CẤP (ĐỎ)" if result.level == "danger" else "CẢNH BÁO (VÀNG)"}',
        f'Thời gian thực: {now_str}',
        f'Mốc trong video: {_format_sec(result.video_time_sec)}',
        f'Xác thực Audio + YOLO: {result.reason}',
    ]
    if result.aspect_ratio is not None:
        angle_txt = f', góc nghiêng {result.torso_angle_deg:.0f}°' if result.torso_angle_deg is not None else ''
        lines.append(f'Tư thế YOLO-Pose: tỉ lệ W/H = {result.aspect_ratio:.2f}{angle_txt}')

    payload = json.dumps({
        'topic': clean,
        'title': result.title,
        'message': '\n'.join(lines),
        'priority': priority,
        'tags': tags,
    }, ensure_ascii=False).encode('utf-8')

    try:
        req = urllib.request.Request(
            NTFY_ENDPOINT,
            data=payload,
            headers={'Content-Type': 'application/json; charset=utf-8'},
            method='POST',
        )
        with urllib.request.urlopen(req, timeout=NTFY_TIMEOUT) as resp:
            if resp.status >= 400:
                return {'sent': False, 'ok': False, 'message': f'ntfy.sh trả mã lỗi HTTP {resp.status}.'}

        image_note = ''
        if result.evidence_jpeg:
            img_url = f'{NTFY_ENDPOINT}/{urllib.parse.quote(clean)}'
            img_req = urllib.request.Request(
                img_url,
                data=result.evidence_jpeg,
                headers={
                    'Filename': 'bang_chung_te_nga.jpg',
                    'Title': 'Anh bang chung khung xuong YOLO-Pose',
                    'Priority': str(priority),
                    'Content-Type': 'image/jpeg',
                },
                method='PUT',
            )
            with urllib.request.urlopen(img_req, timeout=NTFY_TIMEOUT) as img_resp:
                if img_resp.status < 400:
                    image_note = ' kèm ảnh bằng chứng khung xương'
        return {
            'sent': True,
            'ok': True,
            'message': f'Đã đẩy cảnh báo về kênh ntfy.sh/{clean}{image_note} lúc {now_str}.',
        }
    except (urllib.error.URLError, TimeoutError, OSError) as err:
        return {
            'sent': False,
            'ok': False,
            'message': f'Không gửi được ntfy.sh (mất mạng hoặc quá thời gian {NTFY_TIMEOUT}s): {err}',
        }


def send_ntfy_test(topic: str) -> str:
    """Send a quick test push notification to verify phone subscription before live demo."""
    clean = _clean_topic(topic)
    if not clean:
        return '⚠️ Tên kênh ntfy không hợp lệ. Chỉ dùng chữ cái không dấu, số, dấu `-` hoặc `_`.'

    now_str = datetime.now().strftime('%H:%M:%S %d/%m/%Y')
    payload = json.dumps({
        'topic': clean,
        'title': 'Kiểm tra kết nối Hệ thống Giám sát Té ngã',
        'message': (
            f'Kết nối thành công tới kênh ntfy.sh/{clean} lúc {now_str}.\n'
            'Hệ thống Audio-Triggered Vision (AST + CNN14 + YOLOv8n-pose) đã sẵn sàng.'
        ),
        'priority': 3,
        'tags': ['white_check_mark', 'bell'],
    }, ensure_ascii=False).encode('utf-8')

    try:
        req = urllib.request.Request(
            NTFY_ENDPOINT,
            data=payload,
            headers={'Content-Type': 'application/json; charset=utf-8'},
            method='POST',
        )
        with urllib.request.urlopen(req, timeout=NTFY_TIMEOUT) as resp:
            if resp.status < 400:
                return f'✅ Đã gửi thông báo thử tới **ntfy.sh/{clean}** lúc {now_str}. Kiểm tra điện thoại của bạn!'
            return f'⚠️ ntfy.sh phản hồi mã HTTP {resp.status}.'
    except (urllib.error.URLError, TimeoutError, OSError) as err:
        return f'⚠️ Không kết nối được ntfy.sh (kiểm tra mạng, timeout {NTFY_TIMEOUT}s): {err}'


def render_fall_banner(
    result: FallDetectionResult,
    ntfy_status: dict[str, Any] | None = None,
) -> str:
    """Render dark-mode status alert banner synchronized with the Gradio teal theme."""
    styles = {
        'danger': ('#ff5a5f', 'rgba(255, 90, 95, 0.14)', 'KHẨN CẤP', '🚨'),
        'warning': ('#f5b041', 'rgba(245, 176, 65, 0.14)', 'CẢNH BÁO', '⚠️'),
        'info': ('#38bdf8', 'rgba(56, 189, 248, 0.14)', 'BÁO ĐỘNG GIẢ', '🛡️'),
        'safe': ('#34d399', 'rgba(52, 211, 153, 0.14)', 'AN TOÀN', '✅'),
    }
    accent, tint, badge_text, icon = styles.get(result.level, styles['safe'])
    mode_label = {
        'audio_triggered': 'Âm thanh kích hoạt Thị giác (Audio-Triggered)',
        'fallback_scan': 'Quét thị giác dự phòng (0,8s/khung)',
        'audio_plus_fallback': 'Âm thanh kích hoạt + Quét dự phòng (0,8s/khung)',
    }.get(result.mode_used, result.mode_used)

    ar_text = f'{result.aspect_ratio:.2f}' if result.aspect_ratio is not None else '—'
    angle_text = f'{result.torso_angle_deg:.0f}°' if result.torso_angle_deg is not None else '—'
    transition_text = 'Có (Đứng → Nằm)' if result.upright_before_fall else ('Nằm ngang' if result.is_fallen else 'Không')

    if ntfy_status is None:
        ntfy_html = '<span class="fall-ntfy muted">Thông báo điện thoại (ntfy): Chưa bật tự động gửi.</span>'
    elif ntfy_status.get('sent'):
        ntfy_html = f'<span class="fall-ntfy ok">📲 {html.escape(ntfy_status["message"])}</span>'
    elif ntfy_status.get('ok'):
        ntfy_html = f'<span class="fall-ntfy muted">ℹ️ {html.escape(ntfy_status["message"])}</span>'
    else:
        ntfy_html = f'<span class="fall-ntfy err">⚠️ {html.escape(ntfy_status["message"])}</span>'

    return (
        f'<div class="fall-banner" style="border-color:{accent};background:linear-gradient(135deg,{tint},#0d1d24 72%);">'
        '<div class="fall-head">'
        f'<span class="fall-badge" style="background:{accent};color:#071217;">{icon} {badge_text}</span>'
        f'<span class="fall-mode">{html.escape(mode_label)}</span>'
        '</div>'
        f'<div class="fall-title" style="color:{accent};">{html.escape(result.title)}</div>'
        f'<p class="fall-reason">{html.escape(result.reason)}</p>'
        '<div class="fall-stats">'
        f'<div><span>Mốc video</span><b>{html.escape(_format_sec(result.video_time_sec))}</b></div>'
        f'<div><span>Tỉ lệ W/H · Góc thân</span><b>{ar_text} · {angle_text}</b></div>'
        f'<div><span>Chuyển tư thế</span><b>{transition_text}</b></div>'
        f'<div><span>YOLO-Pose</span><b>{result.frames_checked} khung · {result.vision_ms:.0f} ms</b></div>'
        '</div>'
        f'<div class="fall-foot">{ntfy_html}</div>'
        '</div>'
    )
