"""Launch the offline-capable Gradio demo on localhost."""
import os
from pathlib import Path

os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['MKL_NUM_THREADS'] = '2'
os.environ.setdefault('GRADIO_ANALYTICS_ENABLED', 'False')
os.environ.setdefault('GRADIO_TEMP_DIR', str(Path(__file__).resolve().parent / '.cache' / 'gradio'))

import argparse
import html
import json
import logging
import math
from contextlib import closing
from itertools import islice

import gradio as gr

from fall_monitor import (
    detect_fall_multimodal,
    prepare_audio_source,
    render_fall_banner,
    send_ntfy_fall_alert,
    send_ntfy_test,
)
from label_consolidation import ConsolidatedScore, consolidate_intervals, consolidate_scores
from model_handler import ASTHandler, AudioInputError, InferenceCapacityError
from visualizer import mel_spectrogram, waveform

LOG = logging.getLogger('ast_demo')
EMPTY = (
    '<div class="empty-state">'
    '<div class="empty-title">Chưa có dữ liệu phân tích</div>'
    '<p class="empty">Chọn một mẫu thử nhanh bên trái, tải tệp âm thanh / video MP4, hoặc thu âm trực tiếp từ micrô.</p>'
    '</div>'
)
EMPTY_TIMELINE = (
    '<div class="empty-state">'
    '<div class="empty-title">Dòng thời gian sự kiện</div>'
    '<p class="empty">Biểu đồ khoảng thời gian và bảng chi tiết sẽ hiển thị sau khi phân tích.</p>'
    '</div>'
)
EMPTY_FALL_BANNER = (
    '<div class="empty-state">'
    '<div class="empty-title">Hệ thống giám sát té ngã đa phương thức sẵn sàng</div>'
    '<p class="empty">Tải video (.mp4, .avi, .mov, .mkv) và bấm <b>Phân tích Video &amp; Kiểm tra té ngã</b> để chạy AST+CNN14 kết hợp YOLOv8n-pose.</p>'
    '</div>'
)
PAGE_SIZE = 24
EXAMPLES = (
    ('01_simple/simple_01_dog.wav', 'Đơn nhãn · Chó sủa', 'Chó sủa (kiểm chứng gộp 8 → 1 nhãn).'),
    ('02_complex/complex_01.wav', 'Kịch bản A · Mưa & sự kiện', 'Nền mưa/gió; chèn chó sủa, còi ô tô, bước chân.'),
    ('02_complex/complex_08.wav', 'Kịch bản B · Chồng nhiều âm', 'Nền rót nước, gõ phím; báo thức & vỗ tay chồng nhau.'),
    ('02_complex/complex_15.wav', 'Kịch bản C · Chim cuối tệp', 'Nền bàn phím; mèo kêu, bước chân và chim hót ở 00:22,5–00:25,0.'),
)
GANTT_COLORS = (
    'linear-gradient(90deg, #f46b53, #ff9676)',
    'linear-gradient(90deg, #0b928b, #56e5cd)',
    'linear-gradient(90deg, #2596be, #76d7f5)',
    'linear-gradient(90deg, #d9822b, #f7c36a)',
    'linear-gradient(90deg, #7c6cf0, #b5a6ff)',
    'linear-gradient(90deg, #2ba86c, #7be6ad)',
)
VI_SCRIPT = Path(__file__).with_name('giao_dien_vi.js').read_text(encoding='utf-8')
EVALUATION_SETTINGS = Path(__file__).with_name('evaluation-settings.json')

CSS = """
:root, html, body, gradio-app, .gradio-container {
  --body-background-fill: #071217 !important;
  --background-fill-primary: #071217 !important;
  --background-fill-secondary: #0d1d24 !important;
  --body-text-color: #eef6f6 !important;
  --body-text-color-subdued: #9cb6c0 !important;
  --block-background-fill: #0d1d24 !important;
  --block-border-color: #1f3944 !important;
  --block-label-background-fill: #11252e !important;
  --block-label-text-color: #cde6ea !important;
  --block-title-text-color: #eef8f8 !important;
  --border-color-primary: #1f3944 !important;
  --border-color-accent: #27c2b3 !important;
  --panel-background-fill: #0d1d24 !important;
  --input-background-fill: #09171d !important;
  --input-border-color: #264856 !important;
  --input-placeholder-color: #7c9ca8 !important;
  --checkbox-background-color: #09171d !important;
  --checkbox-border-color: #2f5a6b !important;
  --checkbox-label-text-color: #eef6f6 !important;
  --checkbox-label-background-fill: #11252e !important;
  --button-secondary-background-fill: #11252e !important;
  --button-secondary-background-fill-hover: #173340 !important;
  --button-secondary-text-color: #e8f6f6 !important;
  --button-secondary-border-color: #264856 !important;
  --color-accent: #14b8a6 !important;
  background-color: #071217 !important;
  color: #eef6f6 !important;
}
.gradio-container {
  max-width: 1340px !important;
  margin: auto !important;
  padding: 20px 24px 32px !important;
}
footer { display: none !important; }
.tabs > .tab-nav button {
  color: #9bb8c3 !important;
  font-weight: 650 !important;
}
.tabs > .tab-nav button.selected {
  color: #79f0d8 !important;
  border-color: #27c2b3 !important;
  background: rgba(20, 184, 166, 0.12) !important;
}
label span, .accordion .label-wrap span { color: #e2f2f3 !important; }
input[type="text"], input[type="number"], textarea {
  background: #09171d !important;
  color: #eef8f8 !important;
  border-color: #264856 !important;
}
.gradio-container code {
  background: #132c37 !important;
  color: #79f0d8 !important;
  border: 1px solid #254b5a !important;
  border-radius: 6px !important;
  padding: 1px 6px !important;
}

/* Hero banner matched to presentation deck (Teal + Coral) */
#hero {
  position: relative;
  overflow: hidden;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 24px;
  border: 1px solid #214552;
  border-radius: 22px;
  padding: 26px 32px;
  margin-bottom: 14px;
  background:
    radial-gradient(ellipse 60% 110% at 88% 15%, rgba(20, 160, 152, 0.32), transparent 65%),
    radial-gradient(ellipse 40% 80% at 72% 95%, rgba(244, 107, 83, 0.16), transparent 65%),
    linear-gradient(135deg, #0b1c23 0%, #0d232b 100%);
  box-shadow: 0 18px 44px rgba(0, 0, 0, 0.35);
}
#hero .hero-copy { position: relative; z-index: 2; max-width: 820px; }
#hero .hero-top { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; margin-bottom: 10px; }
#hero .eyebrow {
  color: #79f0d8;
  font: 700 11.5px ui-monospace, SFMono-Regular, Consolas, monospace;
  letter-spacing: .11em;
  text-transform: uppercase;
}
#hero .live-pill {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  padding: 4px 11px;
  border-radius: 999px;
  background: rgba(15, 48, 56, 0.85);
  border: 1px solid rgba(105, 234, 212, 0.32);
  color: #ccf7ee;
  font-size: 12px;
  font-weight: 600;
}
#hero .live-dot {
  width: 8px; height: 8px; border-radius: 50%;
  background: #4ef0c8;
  box-shadow: 0 0 8px rgba(78, 240, 200, 0.9);
}
#hero h1 {
  color: #f4fbfb;
  font-size: clamp(28px, 3.6vw, 44px);
  font-weight: 800;
  letter-spacing: -0.025em;
  line-height: 1.08;
  margin: 0 0 10px;
}
#hero .subtitle { color: #b5d2d6; font-size: 15px; line-height: 1.48; margin: 0 0 14px; }
#hero .kpi-pills { display: flex; flex-wrap: wrap; gap: 8px; }
#hero .kpi-pill {
  padding: 5px 12px;
  border-radius: 10px;
  background: rgba(8, 22, 28, 0.72);
  border: 1px solid #224450;
  color: #d7ecec;
  font-size: 12.5px;
  font-weight: 600;
}
#hero .kpi-pill b { color: #ff846d; font-weight: 750; }
#hero .kpi-pill.mint b { color: #74f2d6; }
#hero .hero-art {
  flex: 0 0 260px;
  display: flex;
  align-items: center;
  justify-content: center;
  opacity: 0.95;
}

/* Panels & section headers */
#input-panel, #result-panel { min-width: 0; }
.section-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  margin: 4px 0 8px;
}
.section-head h3 {
  margin: 0;
  font-size: 16px;
  font-weight: 750;
  color: #eef8f8;
  letter-spacing: -0.01em;
  display: inline-flex;
  align-items: center;
  gap: 8px;
}
.section-head h3::before {
  content: "";
  width: 4px;
  height: 16px;
  border-radius: 3px;
  background: linear-gradient(180deg, #f46b53, #17b8a6);
}
.section-head span { color: #8fb0bb; font-size: 12px; }

/* Buttons & example cards */
#input-panel button:not([role="tab"]) {
  border-radius: 12px !important;
  transition: transform 0.14s ease, box-shadow 0.16s ease, border-color 0.16s ease;
}
#analyze, #analyze-mp4, #analyze-fall {
  background: linear-gradient(135deg, #16a89d 0%, #6cecd2 100%) !important;
  color: #07201c !important;
  border: none !important;
  font-weight: 800 !important;
  font-size: 15px !important;
  letter-spacing: 0.01em;
  padding: 12px 18px !important;
  box-shadow: 0 8px 22px rgba(22, 168, 157, 0.28);
}
#analyze:hover, #analyze-mp4:hover, #analyze-fall:hover {
  transform: translateY(-1px);
  box-shadow: 0 12px 26px rgba(108, 236, 210, 0.34);
}
.example-btn button {
  background: #11242d !important;
  border: 1px solid #244553 !important;
  color: #e6f5f5 !important;
  font-weight: 650 !important;
  text-align: left !important;
  justify-content: flex-start !important;
  padding: 10px 14px !important;
}
.example-btn button:hover {
  background: #16303c !important;
  border-color: #46c8b9 !important;
  transform: translateY(-1px);
}
.example-note p {
  margin: -4px 0 8px 4px !important;
  color: #8daab4 !important;
  font-size: 12px !important;
  line-height: 1.35 !important;
}
.control-card {
  background: #0d1d24;
  border: 1px solid #1f3944;
  border-radius: 16px;
  padding: 12px 14px !important;
  margin-top: 6px;
}

/* Metrics 4-card strip */
#metrics { margin-bottom: 4px; }
.metrics-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 10px;
}
.metric-card {
  background: #0d1d24;
  border: 1px solid #1f3944;
  border-radius: 14px;
  padding: 11px 14px;
}
.metric-card span {
  display: block;
  color: #8caab5;
  font-size: 11.5px;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  margin-bottom: 4px;
}
.metric-card b {
  color: #f0f9f9;
  font-size: 19px;
  font-weight: 800;
  font-variant-numeric: tabular-nums;
}
.metric-card.accent b { color: #ff846d; }
.metric-card.mint b { color: #70eed3; }
.metric-foot {
  margin-top: 8px;
  color: #8eaab5;
  font-size: 12px;
  display: flex;
  justify-content: space-between;
  gap: 8px;
  flex-wrap: wrap;
}

/* Detected sound cards */
#result-box, #timeline-box, #fall-banner-box, #fall-audio-box, #fall-timeline-box {
  background: #0d1d24;
  border: 1px solid #1f3944;
  border-radius: 18px;
  padding: 18px 20px;
  min-height: 92px;
}
/* Fall Monitor Alert Banner */
.fall-banner {
  border: 1.5px solid #244553;
  border-radius: 16px;
  padding: 18px 20px;
}
.fall-head {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  margin-bottom: 10px;
}
.fall-badge {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 4px 12px;
  border-radius: 999px;
  font-size: 12px;
  font-weight: 800;
  letter-spacing: 0.05em;
}
.fall-mode { color: #9cb9c4; font-size: 12px; font-weight: 600; }
.fall-title { font-size: 20px; font-weight: 800; margin-bottom: 6px; letter-spacing: -0.01em; }
.fall-reason { color: #e2f2f2; font-size: 14px; line-height: 1.5; margin: 0 0 14px; }
.fall-stats {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 8px;
  margin-bottom: 12px;
}
.fall-stats div {
  background: rgba(7, 18, 23, 0.72);
  border: 1px solid #1f3b47;
  border-radius: 11px;
  padding: 8px 10px;
}
.fall-stats span {
  display: block;
  color: #8caab5;
  font-size: 11px;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  margin-bottom: 3px;
}
.fall-stats b { color: #f0f9f9; font-size: 13.5px; font-variant-numeric: tabular-nums; }
.fall-foot {
  padding-top: 10px;
  border-top: 1px solid rgba(36, 70, 84, 0.7);
  font-size: 12.5px;
}
.fall-ntfy.ok { color: #74f2d6; font-weight: 650; }
.fall-ntfy.muted { color: #9cb6c0; }
.fall-ntfy.err { color: #ff9c87; font-weight: 600; }
.score-row {
  padding: 10px 12px;
  border-radius: 12px;
  background: rgba(17, 37, 46, 0.55);
  border: 1px solid rgba(36, 70, 84, 0.55);
  margin-bottom: 10px;
}
.score-row:last-child { margin-bottom: 0; }
.score-row.top-hit {
  background: linear-gradient(135deg, rgba(244, 107, 83, 0.11), rgba(17, 37, 46, 0.78));
  border-color: rgba(244, 107, 83, 0.36);
}
.score-row .score-copy {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  color: #eef9f9;
}
.score-title { display: inline-flex; align-items: center; gap: 9px; font-size: 15px; }
.rank-badge {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  min-width: 24px;
  height: 22px;
  padding: 0 6px;
  border-radius: 7px;
  background: #173440;
  color: #7debd3;
  font: 700 11.5px ui-monospace, monospace;
}
.score-row.top-hit .rank-badge { background: rgba(244, 107, 83, 0.24); color: #ff9a85; }
.score-row .score-value {
  color: #7df0d6;
  font: 700 14px ui-monospace, monospace;
  font-variant-numeric: tabular-nums;
}
.score-row.top-hit .score-value { color: #ff947f; }
.track {
  height: 9px;
  overflow: hidden;
  border-radius: 999px;
  background: #18313c;
  margin-top: 8px;
}
.fill {
  height: 100%;
  background: linear-gradient(90deg, #0b928b, #6deed2);
  border-radius: 999px;
}
.score-row.top-hit .fill {
  background: linear-gradient(90deg, #f46b53, #ffa07a);
}
.score-tags {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  margin-top: 7px;
}
.score-tag {
  font-size: 11px;
  color: #9ec0ca;
  background: rgba(9, 25, 32, 0.72);
  border: 1px solid #21404d;
  border-radius: 999px;
  padding: 2px 8px;
}

/* Visual Gantt Timeline */
.gantt-wrap {
  margin-bottom: 16px;
  padding-bottom: 14px;
  border-bottom: 1px solid #1e3844;
}
.gantt-axis {
  display: flex;
  justify-content: space-between;
  color: #7fa0ac;
  font: 600 11px ui-monospace, monospace;
  margin-bottom: 8px;
  padding-left: 168px;
}
.gantt-row {
  display: grid;
  grid-template-columns: 160px 1fr;
  align-items: center;
  gap: 10px;
  margin-bottom: 7px;
}
.gantt-label {
  color: #d9efef;
  font-size: 12.5px;
  font-weight: 600;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.gantt-track {
  position: relative;
  height: 20px;
  border-radius: 7px;
  background: repeating-linear-gradient(
    90deg,
    rgba(24, 52, 64, 0.7) 0,
    rgba(24, 52, 64, 0.7) calc(25% - 1px),
    rgba(65, 114, 130, 0.35) calc(25% - 1px),
    rgba(65, 114, 130, 0.35) 25%
  );
  overflow: hidden;
}
.gantt-bar {
  position: absolute;
  top: 3px;
  bottom: 3px;
  border-radius: 5px;
  min-width: 6px;
  box-shadow: 0 0 10px rgba(0, 0, 0, 0.3);
}

/* Event table */
.event-table { width: 100%; border-collapse: collapse; font-size: 13px; }
.event-table th {
  color: #8eb0bc;
  font-size: 11.5px;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  font-weight: 700;
  text-align: left;
  padding: 8px 10px;
  border-bottom: 1px solid #244553;
}
.event-table td {
  text-align: left;
  padding: 8px 10px;
  border-bottom: 1px solid rgba(36, 69, 83, 0.55);
  color: #e4f3f3;
}
.event-table tbody tr:hover { background: rgba(24, 58, 70, 0.45); }
.event-table td:nth-child(2) {
  font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
  color: #9beadb;
}
.event-table td:nth-child(3) {
  font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
  font-weight: 700;
  color: #ff9c87;
}
.empty-state { text-align: center; padding: 18px 10px; }
.empty-title { color: #d8efef; font-weight: 700; font-size: 14.5px; margin-bottom: 4px; }
.empty { color: #8daab5; margin: 6px 0 0; font-size: 13px; }
.plot-card {
  border-radius: 16px !important;
  overflow: hidden;
  border: 1px solid #1f3944 !important;
  background: #0d1d24 !important;
}
.status-banner p {
  margin: 8px 2px 0 !important;
  color: #8be8d2 !important;
  font-size: 13px !important;
  font-weight: 600;
}

@media (max-width: 960px) {
  #hero { flex-direction: column; align-items: flex-start; }
  #hero .hero-art { display: none; }
  .metrics-grid, .fall-stats { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
@media (max-width: 600px) {
  .gradio-container { padding: 10px !important; }
  #hero { padding: 18px; }
  .gantt-axis { padding-left: 118px; }
  .gantt-row { grid-template-columns: 110px 1fr; }
}
"""

HERO_WAVE_SVG = """
<svg viewBox="0 0 260 120" width="250" height="115" aria-hidden="true">
  <defs>
    <linearGradient id="tealBar" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#7ef2d4"/>
      <stop offset="100%" stop-color="#0b8c85"/>
    </linearGradient>
    <linearGradient id="coralBar" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#ff997e"/>
      <stop offset="100%" stop-color="#e85842"/>
    </linearGradient>
  </defs>
  <rect x="8" y="48" width="9" height="24" rx="4.5" fill="url(#tealBar)" opacity="0.55"/>
  <rect x="24" y="34" width="9" height="52" rx="4.5" fill="url(#tealBar)" opacity="0.75"/>
  <rect x="40" y="20" width="9" height="80" rx="4.5" fill="url(#tealBar)"/>
  <rect x="56" y="40" width="9" height="40" rx="4.5" fill="url(#coralBar)" opacity="0.9"/>
  <rect x="72" y="10" width="10" height="100" rx="5" fill="url(#tealBar)"/>
  <rect x="89" y="26" width="10" height="68" rx="5" fill="url(#coralBar)"/>
  <rect x="106" y="6" width="10" height="108" rx="5" fill="url(#coralBar)"/>
  <rect x="123" y="22" width="10" height="76" rx="5" fill="url(#tealBar)"/>
  <rect x="140" y="36" width="9" height="48" rx="4.5" fill="url(#tealBar)" opacity="0.85"/>
  <rect x="156" y="14" width="10" height="92" rx="5" fill="url(#coralBar)"/>
  <rect x="173" y="28" width="9" height="64" rx="4.5" fill="url(#tealBar)"/>
  <rect x="189" y="42" width="9" height="36" rx="4.5" fill="url(#tealBar)" opacity="0.75"/>
  <rect x="205" y="24" width="9" height="72" rx="4.5" fill="url(#coralBar)" opacity="0.88"/>
  <rect x="221" y="38" width="9" height="44" rx="4.5" fill="url(#tealBar)" opacity="0.65"/>
  <rect x="237" y="50" width="9" height="20" rx="4.5" fill="url(#tealBar)" opacity="0.45"/>
</svg>
"""


def qualified_labels(timeline, threshold):
    value = float(threshold)
    if hasattr(timeline, 'qualifies'):
        return [(index, label, score) for index, label, score in timeline.ranked
                if timeline.qualifies(index, score, value)]
    return [(index, label, score) for index, label, score in timeline.ranked if score >= value]


def output_labels(items, top_k):
    if items is None:
        return EMPTY
    hits = items[:int(top_k)]
    if not hits:
        return (
            '<div class="empty-state">'
            '<div class="empty-title">Không có nhãn nào đạt ngưỡng</div>'
            '<p class="empty">Hãy giảm nhẹ ngưỡng điểm dự đoán để xem các âm thanh có xác suất thấp hơn.</p>'
            '</div>'
        )
    rows = []
    for rank, item in enumerate(hits, 1):
        name = html.escape(item.label)
        percent = min(100.0, max(0.0, item.score * 100))
        score_text = f'{percent:.1f}'.replace('.', ',')
        row_cls = 'score-row top-hit' if rank == 1 else 'score-row'
        tags = ''
        if item.members:
            pills = ''.join(f'<span class="score-tag">{html.escape(m)}</span>' for m in item.members)
            tags = f'<div class="score-tags">{pills}</div>'
        rows.append(
            f'<div class="{row_cls}">'
            f'<div class="score-copy">'
            f'<span class="score-title"><span class="rank-badge">#{rank}</span><strong>{name}</strong></span>'
            f'<span class="score-value">{score_text}%</span></div>'
            f'<div class="track" role="meter" aria-label="{name}" aria-valuemin="0" '
            f'aria-valuemax="100" aria-valuenow="{percent:.1f}">'
            f'<div class="fill" style="width:{percent:.2f}%"></div></div>'
            f'{tags}</div>'
        )
    return ''.join(rows)


def ready_metrics_html(device_name):
    return (
        '<div class="metrics-grid">'
        '<div class="metric-card accent"><span>Tổng xử lý</span><b>—</b></div>'
        '<div class="metric-card mint"><span>Suy luận mô hình</span><b>—</b></div>'
        '<div class="metric-card"><span>Độ dài âm thanh</span><b>—</b></div>'
        '<div class="metric-card"><span>Số cửa sổ</span><b>—</b></div>'
        '</div>'
        f'<div class="metric-foot"><span>Thiết bị sẵn sàng: {html.escape(device_name)}</span>'
        '<span>Quét đa tỷ lệ 4s/2s &amp; 2s/1s</span></div>'
    )


def metrics_html(prediction):
    proc = f'{prediction.processing_ms:.0f}'.replace('.', ',') + ' ms'
    inf = f'{prediction.inference_ms:.0f}'.replace('.', ',') + ' ms'
    length = f'{prediction.timeline.duration:.1f}'.replace('.', ',') + ' giây'
    windows = str(prediction.timeline.windows)
    return (
        '<div class="metrics-grid">'
        f'<div class="metric-card accent"><span>Tổng xử lý</span><b>{html.escape(proc)}</b></div>'
        f'<div class="metric-card mint"><span>Suy luận GPU/CPU</span><b>{html.escape(inf)}</b></div>'
        f'<div class="metric-card"><span>Độ dài âm thanh</span><b>{html.escape(length)}</b></div>'
        f'<div class="metric-card"><span>Số cửa sổ quét</span><b>{html.escape(windows)}</b></div>'
        '</div>'
        f'<div class="metric-foot"><span>Thiết bị: {html.escape(prediction.device)}</span>'
        '<span>Gồm giải mã, đặc trưng &amp; suy luận</span></div>'
    )


def time_label(seconds, finish=False):
    whole = math.ceil(seconds) if finish else math.floor(seconds)
    minutes, second = divmod(whole, 60)
    return f'{minutes:02d}:{second:02d}'


def _gantt_html(items, duration):
    if not items or duration <= 0:
        return ''
    grouped = {}
    for label, start, end, score, _ in items:
        if label not in grouped:
            if len(grouped) >= 6:
                continue
            grouped[label] = []
        grouped[label].append((start, end, score))
    if not grouped:
        return ''
    ticks = [time_label(duration * frac, finish=(frac == 1.0)) for frac in (0.0, 0.25, 0.5, 0.75, 1.0)]
    axis = '<div class="gantt-axis">' + ''.join(f'<span>{t}</span>' for t in ticks) + '</div>'
    rows = []
    for idx, (label, spans) in enumerate(grouped.items()):
        color = GANTT_COLORS[idx % len(GANTT_COLORS)]
        bars = []
        for start, end, score in spans:
            left_pct = max(0.0, min(100.0, (start / duration) * 100.0))
            width_pct = max(1.5, min(100.0 - left_pct, ((end - start) / duration) * 100.0))
            tip = f'{label}: {time_label(start)} – {time_label(end, finish=True)} ({score * 100:.1f}%)'
            bars.append(
                f'<div class="gantt-bar" title="{html.escape(tip)}" '
                f'style="left:{left_pct:.2f}%;width:{width_pct:.2f}%;background:{color};"></div>'
            )
        rows.append(
            f'<div class="gantt-row">'
            f'<div class="gantt-label" title="{html.escape(label)}">{html.escape(label)}</div>'
            f'<div class="gantt-track">{"".join(bars)}</div></div>'
        )
    return f'<div class="gantt-wrap">{axis}{"".join(rows)}</div>'


def timeline_html(timeline, threshold, page, consolidate=True):
    if timeline is None:
        return EMPTY_TIMELINE
    page = max(1, min(100_000, int(page or 1)))
    offset = (page - 1) * PAGE_SIZE
    try:
        if consolidate:
            qualified = qualified_labels(timeline, threshold)
            with closing(timeline.intervals(float(threshold), include_id=True)) as raw_events:
                items = list(islice(consolidate_intervals(qualified, raw_events), offset, offset + PAGE_SIZE + 1))
        else:
            with closing(timeline.intervals(float(threshold))) as events:
                items = [(label, start, end, score, ())
                         for label, start, end, score in islice(events, offset, offset + PAGE_SIZE + 1)]
    except FileNotFoundError:
        return '<p class="empty">Kết quả đã hết hạn. Hãy phân tích lại tệp.</p>'
    if not items:
        return (
            '<div class="empty-state">'
            '<div class="empty-title">Không có khoảng sự kiện đạt ngưỡng</div>'
            '<p class="empty">Thử giảm ngưỡng điểm dự đoán hoặc chọn trang 1.</p>'
            '</div>'
        )
    page_items = items[:PAGE_SIZE]
    gantt = _gantt_html(page_items, timeline.duration) if page == 1 else ''
    rows = []
    for label, start, end, score, members in page_items:
        percent = f'{score * 100:.1f}'.replace('.', ',')
        title_attr = f' title="{html.escape(", ".join(members))}"' if members else ''
        rows.append(f'<tr><td{title_attr}><strong>{html.escape(label)}</strong></td>'
                    f'<td>{time_label(start)} – {time_label(end, finish=True)}</td>'
                    f'<td>{percent}%</td></tr>')
    next_note = ' · có trang tiếp theo' if len(items) > PAGE_SIZE else ''
    return (
        gantt +
        '<table class="event-table"><thead><tr><th>Âm thanh</th><th>Khoảng thời gian</th>'
        '<th>Điểm cao nhất</th></tr></thead><tbody>' + ''.join(rows) +
        f'</tbody></table><p class="empty">Trang {page}{next_note}. Xếp theo độ tin cậy cao nhất của từng nhãn.</p>'
    )


def build_demo(handler, default_threshold):
    if not 0 <= default_threshold <= 1:
        raise ValueError('Ngưỡng mặc định ngoài khoảng 0–1.')
    ready_metrics = ready_metrics_html(handler.device_name)

    def visible_scores(timeline, threshold, consolidate):
        if timeline is None:
            return None
        qualified = qualified_labels(timeline, threshold)
        if consolidate:
            return consolidate_scores(qualified)
        return [ConsolidatedScore(label, score) for _, label, score in qualified]

    def clear_timeline(old):
        if old is not None:
            old.delete()

    def reset(old):
        clear_timeline(old)
        return None, EMPTY, ready_metrics, EMPTY_TIMELINE, 1, None, None, 'Bấm **Phân tích âm thanh** để xem kết quả.'

    def analyze(filepath, threshold, top_k, consolidate, old):
        clear_timeline(old)
        result = None
        try:
            result = handler.predict(filepath)
            return (result.timeline, output_labels(visible_scores(result.timeline, threshold, consolidate), top_k),
                    metrics_html(result), timeline_html(result.timeline, threshold, 1, consolidate), 1,
                    waveform(result.clip), mel_spectrogram(result.clip),
                    f'Hoàn tất phân tích {result.timeline.duration:.1f} giây ({result.processing_ms:.0f} ms).')
        except (AudioInputError, InferenceCapacityError) as error:
            return None, EMPTY, ready_metrics, EMPTY_TIMELINE, 1, None, None, str(error)
        except Exception:
            if result is not None:
                result.timeline.delete()
            LOG.exception('Audio inference failed')
            return None, EMPTY, ready_metrics, EMPTY_TIMELINE, 1, None, None, 'Không thể phân tích. Kiểm tra VRAM và nhật ký rồi thử lại.'

    def filter_results(timeline, threshold, top_k, consolidate):
        return (output_labels(visible_scores(timeline, threshold, consolidate), top_k),
                timeline_html(timeline, threshold, 1, consolidate), 1)

    def select_example(path):
        def run(threshold, top_k, consolidate, old):
            return (str(path), *analyze(path, threshold, top_k, consolidate, old))
        return run

    def analyze_fall_video(video_path, audio_threshold, auto_ntfy, ntfy_topic):
        if not video_path:
            return (EMPTY_FALL_BANNER, None, EMPTY, EMPTY_TIMELINE,
                    '⚠️ Vui lòng tải lên một tệp video (.mp4, .avi, .mov, .mkv) trước khi kiểm tra.')
        thr = float(audio_threshold)
        audio_scores = []
        audio_timeline_rows = []
        audio_labels_out = (
            '<div class="empty-state">'
            '<div class="empty-title">Video không có âm thanh rõ</div>'
            '<p class="empty">Đã tự động chuyển sang luồng quét thị giác dự phòng YOLOv8n-pose (0,8s/khung).</p>'
            '</div>'
        )
        audio_timeline_out = EMPTY_TIMELINE
        audio_note = 'không có luồng âm thanh'

        audio_result = None
        try:
            with prepare_audio_source(video_path) as audio_src:
                audio_result = handler.predict(audio_src)
                qualified = qualified_labels(audio_result.timeline, thr)
                audio_scores = consolidate_scores(qualified)
                with closing(audio_result.timeline.intervals(thr, include_id=True)) as raw_events:
                    audio_timeline_rows = list(consolidate_intervals(qualified, raw_events))
                audio_labels_out = output_labels(audio_scores, 8)
                audio_timeline_out = timeline_html(audio_result.timeline, thr, 1, consolidate=True)
                audio_note = f'âm thanh {audio_result.processing_ms:.0f} ms'
        except (AudioInputError, ValueError) as err:
            audio_note = f'bỏ qua âm thanh ({err})'
        except Exception:
            LOG.exception('Audio extraction failed in fall monitor; proceeding with vision fallback')
            audio_note = 'lỗi đọc âm thanh, dùng quét hình ảnh dự phòng'
        finally:
            if audio_result is not None:
                audio_result.timeline.delete()

        try:
            fall_res = detect_fall_multimodal(
                video_path=video_path,
                audio_scores=audio_scores,
                audio_timeline=audio_timeline_rows,
                min_audio_score=thr,
            )
            ntfy_status = send_ntfy_fall_alert(ntfy_topic, fall_res) if auto_ntfy else None
            banner_html = render_fall_banner(fall_res, ntfy_status)
            status_msg = (
                f'Hoàn tất kiểm tra đa phương thức ({audio_note} · '
                f'YOLO-Pose {fall_res.frames_checked} khung / {fall_res.vision_ms:.0f} ms).'
            )
            return banner_html, fall_res.evidence_rgb, audio_labels_out, audio_timeline_out, status_msg
        except Exception as err:
            LOG.exception('Multimodal fall detection failed')
            return EMPTY_FALL_BANNER, None, audio_labels_out, audio_timeline_out, f'⚠️ Lỗi xử lý video: {err}'

    hero_html = (
        '<header id="hero">'
        '<div class="hero-copy">'
        '<div class="hero-top">'
        '<span class="eyebrow">AST + PANNs CNN14 · AUDIOSET 527 NHÃN</span>'
        f'<span class="live-pill"><span class="live-dot"></span>{html.escape(handler.device_name)}</span>'
        '</div>'
        '<h1>Phân loại âm thanh môi trường đa nhãn</h1>'
        '<p class="subtitle">Kết hợp Transformer (AST) và CNN14 đa tỷ lệ cửa sổ theo thời gian thực, lọc ngưỡng thích ứng và gom nhóm ngữ nghĩa trực quan trên phổ Mel.</p>'
        '<div class="kpi-pills">'
        '<span class="kpi-pill">Precision <b>96,0%</b></span>'
        '<span class="kpi-pill">Holdout F1 <b>84,6%</b></span>'
        '<span class="kpi-pill mint">Đa tỷ lệ <b>4s/2s &amp; 2s/1s</b></span>'
        '<span class="kpi-pill mint">Hợp nhất <b>30 cụm ngữ nghĩa</b></span>'
        '</div>'
        '</div>'
        f'<div class="hero-art">{HERO_WAVE_SVG}</div>'
        '</header>'
    )

    theme = gr.themes.Base(primary_hue='teal', neutral_hue='slate',
                           font=['Segoe UI', 'Arial', 'sans-serif'])
    with gr.Blocks(theme=theme, css=CSS, head=f'<script>{VI_SCRIPT}</script>',
                   title='AST + CNN14 · Phân loại âm thanh đa nhãn',
                   delete_cache=(3600, 3600), analytics_enabled=False) as demo:
        gr.HTML(hero_html)
        session_timeline = gr.State(None, time_to_live=900, delete_callback=clear_timeline)
        examples = []
        with gr.Tabs():
            with gr.Tab('🎵 Phân tích Âm thanh & Video (AST + CNN14)'):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=4, elem_id='input-panel'):
                        gr.HTML('<div class="section-head"><h3>Âm thanh đầu vào</h3><span>Tối đa 32 MB · 16 kHz Mono</span></div>')
                        with gr.Tab('Tệp âm thanh / Micrô'):
                            audio = gr.Audio(sources=['upload', 'microphone'], type='filepath', format=None,
                                             label='Tải tệp hoặc ghi âm trực tiếp', waveform_options=gr.WaveformOptions())
                            submit = gr.Button('Phân tích âm thanh', variant='primary', elem_id='analyze')
                            with gr.Accordion('Mẫu thử nhanh cho Demo', open=True):
                                gr.Markdown('Bấm chọn để nạp và phân tích ngay một chạm:')
                                for relative, title, expected in EXAMPLES:
                                    path = Path(__file__).resolve().parent / 'test_samples' / relative
                                    if path.is_file():
                                        examples.append((gr.Button(title, elem_classes=['example-btn']), path))
                                        gr.Markdown(expected, elem_classes=['example-note'])
                        with gr.Tab('Video MP4'):
                            video = gr.File(label='Tải video MP4', file_types=['.mp4'], type='filepath')
                            gr.Markdown('Tự động tách luồng âm thanh đầu tiên bằng FFmpeg và phân tích toàn bộ tệp.')
                            submit_mp4 = gr.Button('Phân tích âm thanh trong video', variant='primary', elem_id='analyze-mp4')

                        with gr.Group(elem_classes=['control-card']):
                            gr.HTML('<div class="section-head" style="margin-top:0"><h3>Tùy chỉnh hiển thị</h3><span>Lọc tức thì không cần chạy lại GPU</span></div>')
                            threshold = gr.Slider(0, 1, value=default_threshold, step=.005, label='Ngưỡng điểm dự đoán')
                            top_k = gr.Slider(3, 10, value=8, step=1, label='Số nhãn hiển thị tối đa')
                            consolidate = gr.Checkbox(value=True, label='Gộp nhãn trùng lặp theo ngữ nghĩa')
                        status = gr.Markdown('Chọn mẫu thử nhanh hoặc tải tệp âm thanh để bắt đầu.', elem_classes=['status-banner'])

                    with gr.Column(scale=7, elem_id='result-panel'):
                        metrics = gr.HTML(ready_metrics, elem_id='metrics')
                        gr.HTML('<div class="section-head"><h3>Âm thanh nhận diện</h3><span>Điểm xác suất cao nhất theo nhãn</span></div>')
                        labels = gr.HTML(EMPTY, elem_id='result-box')
                        gr.HTML('<div class="section-head"><h3>Dòng thời gian sự kiện</h3><span>Biểu đồ Gantt &amp; bảng mốc thời gian</span></div>')
                        timeline_view = gr.HTML(EMPTY_TIMELINE, elem_id='timeline-box')
                        with gr.Row():
                            page = gr.Number(value=1, minimum=1, maximum=100_000, precision=0,
                                             label='Trang dòng thời gian (nhấn Enter để xem)')
                        gr.HTML('<div class="section-head"><h3>Dạng sóng &amp; Phổ tần số Mel</h3><span>Tối đa 30 giây đầu cho phổ Mel</span></div>')
                        with gr.Row():
                            wave_plot = gr.Image(label='Dạng sóng âm thanh', interactive=False, show_label=False,
                                                 show_download_button=False, elem_classes=['plot-card'])
                            mel_plot = gr.Image(label='Phổ tần số Mel', interactive=False, show_label=False,
                                                show_download_button=False, elem_classes=['plot-card'])

            with gr.Tab('🚨 Giám sát Video (Té ngã - Audio + YOLO)'):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=4):
                        gr.HTML('<div class="section-head"><h3>Video giám sát &amp; Cảnh báo</h3><span>Audio-Triggered Vision · YOLOv8n-pose</span></div>')
                        fall_video = gr.Video(label='Tải video giám sát (.mp4, .avi, .mov, .mkv)')
                        with gr.Group(elem_classes=['control-card']):
                            gr.HTML('<div class="section-head" style="margin-top:0"><h3>Cấu hình phát hiện &amp; Điện thoại</h3><span>Đẩy cảnh báo miễn phí qua ntfy.sh</span></div>')
                            fall_threshold = gr.Slider(0, 1, value=default_threshold, step=.005,
                                                       label='Ngưỡng điểm âm thanh')
                            fall_auto_ntfy = gr.Checkbox(value=True, label='Tự động gửi cảnh báo về điện thoại (ntfy)')
                            fall_topic = gr.Textbox(value='canhbao_tenga_2026', label='Tên kênh ntfy (Topic)',
                                                    placeholder='Nhập tên kênh ntfy trên app điện thoại')
                            with gr.Row():
                                fall_test_btn = gr.Button('📲 Gửi thử thông báo', variant='secondary')
                        fall_run_btn = gr.Button('🔍 Phân tích Video & Kiểm tra té ngã',
                                                 variant='primary', elem_id='analyze-fall')
                        fall_status = gr.Markdown(
                            'Mở ứng dụng **ntfy** trên điện thoại, đăng ký kênh `canhbao_tenga_2026` và bấm **Gửi thử thông báo** để kiểm tra kết nối.',
                            elem_classes=['status-banner'],
                        )

                    with gr.Column(scale=7):
                        gr.HTML('<div class="section-head"><h3>Trạng thái cảnh báo đa phương thức</h3><span>Đối chiếu chéo Audio + YOLO-Pose (4 mức)</span></div>')
                        fall_banner = gr.HTML(EMPTY_FALL_BANNER, elem_id='fall-banner-box')
                        gr.HTML('<div class="section-head"><h3>Ảnh bằng chứng khung xương (YOLOv8n-pose)</h3><span>Khung hình xác minh tư thế tại thời điểm sự cố</span></div>')
                        fall_evidence = gr.Image(label='Ảnh bằng chứng khung xương YOLO-Pose', interactive=False,
                                                 show_label=False, elem_classes=['plot-card'])
                        gr.HTML('<div class="section-head"><h3>Âm thanh trích xuất từ Video (AST + CNN14)</h3><span>Nhãn gộp ngữ nghĩa &amp; mốc thời gian kích hoạt</span></div>')
                        fall_audio_labels = gr.HTML(EMPTY, elem_id='fall-audio-box')
                        fall_audio_timeline = gr.HTML(EMPTY_TIMELINE, elem_id='fall-timeline-box')

        outputs = [session_timeline, labels, metrics, timeline_view, page, wave_plot, mel_plot, status]
        audio.input(reset, [session_timeline], outputs, api_name=False, concurrency_id='ast')
        video.change(reset, [session_timeline], outputs, api_name=False, concurrency_id='ast')
        for button, path in examples:
            button.click(select_example(path), [threshold, top_k, consolidate, session_timeline], [audio, *outputs],
                         concurrency_limit=1, concurrency_id='ast', api_name=False)
        submit.click(analyze, [audio, threshold, top_k, consolidate, session_timeline], outputs,
                     api_name='analyze', concurrency_limit=1, concurrency_id='ast')
        submit_mp4.click(analyze, [video, threshold, top_k, consolidate, session_timeline], outputs,
                         api_name='analyze_mp4', concurrency_limit=1, concurrency_id='ast')
        for slider in (threshold, top_k):
            slider.release(filter_results, [session_timeline, threshold, top_k, consolidate],
                           [labels, timeline_view, page], concurrency_id='ast', api_name=False)
        consolidate.change(filter_results, [session_timeline, threshold, top_k, consolidate],
                           [labels, timeline_view, page], concurrency_id='ast', api_name=False)
        page.submit(timeline_html, [session_timeline, threshold, page, consolidate], timeline_view,
                    concurrency_id='ast', api_name=False)

        fall_test_btn.click(send_ntfy_test, [fall_topic], [fall_status], api_name=False)
        fall_run_btn.click(
            analyze_fall_video,
            [fall_video, fall_threshold, fall_auto_ntfy, fall_topic],
            [fall_banner, fall_evidence, fall_audio_labels, fall_audio_timeline, fall_status],
            api_name='analyze_fall_video',
            concurrency_limit=1,
            concurrency_id='ast',
        )
    return demo


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=7860)
    parser.add_argument('--cpu', action='store_true', help='Chạy bằng CPU để kiểm tra.')
    parser.add_argument('--ensemble', action='store_true', help='Mở chế độ thử nghiệm AST + CNN14.')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(message)s')
    settings = (json.loads(EVALUATION_SETTINGS.read_text(encoding='utf-8'))
                if EVALUATION_SETTINGS.is_file() else {'threshold': .08, 'ensemble': True, 'short_tokens': True})
    ensemble = args.ensemble or settings.get('ensemble', False)
    default_threshold = float(settings.get('trial_threshold', .08) if args.ensemble else settings['threshold'])
    handler = ASTHandler(force_cpu=args.cpu, ensemble=ensemble, short_tokens=settings.get('short_tokens', True))
    print(f'AST đã sẵn sàng: {handler.device_name}', flush=True)
    build_demo(handler, default_threshold).queue(max_size=4, default_concurrency_limit=1).launch(
        server_name='127.0.0.1', server_port=args.port, share=False,
        max_file_size='32mb', state_session_capacity=16, show_api=False,
    )


if __name__ == '__main__':
    main()
