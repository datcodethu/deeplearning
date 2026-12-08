"""Inference-only PANNs CNN14 16 kHz using the official AudioSet weights.

Architecture adapted from https://github.com/qiuqiangkong/audioset_tagging_cnn.
"""
import csv
import hashlib
import unicodedata
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

WEIGHT_FILE = 'Cnn14_16k_mAP=0.438.pth'
LABEL_FILE = 'panns_class_labels.csv'
WEIGHT_SHA256 = 'e2ee543a27919542c2ea03eabaa70b24dcd4e6c8e05621de6b67a94e4c5058e6'


class ConvBlock(nn.Module):
    def __init__(self, incoming, outgoing):
        super().__init__()
        self.conv1 = nn.Conv2d(incoming, outgoing, 3, padding=1, bias=False)
        self.conv2 = nn.Conv2d(outgoing, outgoing, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(outgoing)
        self.bn2 = nn.BatchNorm2d(outgoing)

    def forward(self, x):
        return F.relu(self.bn2(self.conv2(F.relu(self.bn1(self.conv1(x))))))


class Cnn14(nn.Module):
    def __init__(self):
        super().__init__()
        self.bn0 = nn.BatchNorm2d(64)
        channels = (1, 64, 128, 256, 512, 1024, 2048)
        for index, (a, b) in enumerate(zip(channels, channels[1:]), 1):
            setattr(self, f'conv_block{index}', ConvBlock(a, b))
        self.fc1 = nn.Linear(2048, 2048)
        self.fc_audioset = nn.Linear(2048, 527)

    def forward(self, mel):
        x = self.bn0(mel.transpose(1, 3)).transpose(1, 3).contiguous(memory_format=torch.channels_last)
        for index in range(1, 7):
            x = getattr(self, f'conv_block{index}')(x)
            if index < 6:
                x = F.avg_pool2d(x, 2)
        x = x.mean(dim=3)
        x = F.relu(self.fc1(x.amax(dim=2) + x.mean(dim=2)))
        return self.fc_audioset(x)


def label_order(path, ast_labels):
    def key(label):
        return ' '.join(unicodedata.normalize('NFKC', label).casefold().split())

    with path.open(encoding='utf-8-sig', newline='') as file:
        rows = list(csv.DictReader(file))
    indexes = {key(row['display_name']): int(row['index']) for row in rows}
    if len(rows) != 527 or len(indexes) != 527:
        raise RuntimeError('Bảng nhãn CNN14 phải đủ và không trùng 527 nhãn.')
    keys = [key(ast_labels[i]) for i in range(527)]
    if set(keys) != set(indexes):
        raise RuntimeError(f'Nhãn AudioSet khác nhau, không thể gộp: {set(keys) - set(indexes)}')
    return [indexes[k] for k in keys]


class PannsInference:
    def __init__(self, folder: Path, ast_labels, device, dtype):
        self.device = device
        self.dtype = dtype
        self.order = torch.tensor(label_order(folder / LABEL_FILE, ast_labels), device=device)
        path = folder / WEIGHT_FILE
        with path.open('rb') as file:
            if hashlib.file_digest(file, 'sha256').hexdigest() != WEIGHT_SHA256:
                raise RuntimeError('SHA-256 của checkpoint CNN14 không khớp bản chính thức.')
        # This legacy checkpoint includes NumPy statistics in addition to tensors.
        primitives = [np.core.multiarray._reconstruct, np.ndarray, np.dtype,
                      *(type(np.dtype(k)) for k in ('float32', 'float64', 'int32', 'int64', 'bool'))]
        with torch.serialization.safe_globals(primitives):
            checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        state = checkpoint['model']
        self.mel = state['logmel_extractor.melW'].to(device=device, dtype=torch.float32)
        if self.mel.shape != (257, 64):
            raise RuntimeError('Bộ lọc Mel của CNN14 không đúng thời điểm lấy mẫu 16 kHz.')
        self.window = torch.hann_window(512, device=device)
        with torch.device('meta'):
            model = Cnn14().eval()
        expected = model.state_dict().keys()
        ignored = {'logmel_extractor.melW',
                   'spectrogram_extractor.stft.conv_real.weight',
                   'spectrogram_extractor.stft.conv_imag.weight'}
        if state.keys() - expected - ignored:
            raise RuntimeError('Checkpoint CNN14 chứa tham số ngoài kiến trúc suy luận.')
        model.load_state_dict({k: state[k] for k in expected}, strict=True, assign=True)
        self.model = model.to(device=device, dtype=dtype, memory_format=torch.channels_last)

    def __call__(self, wave):
        # 1e-10 rounds to zero in FP16; keep the log-Mel frontend in FP32.
        with torch.autocast(device_type=self.device.type, enabled=False):
            spec = torch.stft(wave.float(), 512, hop_length=160, window=self.window, center=True,
                              pad_mode='reflect', return_complex=True)
            power = (spec.real.square() + spec.imag.square()).transpose(1, 2)
            logmel = 10 * (power @ self.mel).clamp_min(1e-10).log10()
        logits = self.model(logmel[:, None].to(self.dtype))
        return torch.sigmoid(logits.float()).index_select(1, self.order)
