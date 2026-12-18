"""Sparse RGB clips and frame-aligned log-mel features for AVIS-Mamba."""

import csv
import math
import random
import subprocess
from functools import lru_cache
from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np
import torch
import torchaudio
from decord import VideoReader, cpu
from torch.utils.data import Dataset
from torchvision import transforms as T
from torchvision.transforms import functional as TF

FRAMES = 64
SAMPLE_RATE = 16_000
MELS = 128
SEGMENTS = 4
CROPS = 3
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def _read_manifest(manifest):
    if isinstance(manifest, (str, Path)):
        with open(manifest, newline="", encoding="utf-8-sig") as stream:
            manifest = list(csv.reader(stream))

    rows = []
    seen = set()
    for line, row in enumerate(manifest, 1):
        if not row:
            continue
        if len(row) != 2 or str(row[1]).strip() not in ("0", "1"):
            raise ValueError(f"Row {line}: expected relative/path.mp4,0 or relative/path.mp4,1")
        path = Path(str(row[0]).strip())
        if path.anchor or ".." in path.parts or not path.name:
            raise ValueError(f"Row {line}: expected a path relative to the clip root")
        key = path.as_posix()
        if key in seen:
            raise ValueError(f"Row {line}: duplicate clip {key}")
        rows.append((key, int(row[1])))
        seen.add(key)
    if not rows:
        raise ValueError("Empty clip manifest")
    return rows


def _frame_indices(length, split, segment=0):
    """Sample one frame from each of 64 bins spanning the entire clip."""
    if length < 1:
        raise ValueError("Video contains no frames")
    width = (length - 1) / FRAMES
    edges = [round(width * i) for i in range(FRAMES + 1)]
    if split == "train":
        return [random.randint(a, b) for a, b in pairwise(edges)]
    offset = int(width / (SEGMENTS + 1) * (segment + 1)) if split == "test" else int(width / 2)
    return [min(length - 1, start + offset) for start in edges[:-1]]


def _video_frames(path, split, segment):
    try:
        reader = VideoReader(str(path), ctx=cpu(0), num_threads=1)
        indices = _frame_indices(len(reader), split, segment)
        fps = float(reader.get_avg_fps())
        frames = reader.get_batch(indices).asnumpy()
    except Exception as exc:
        raise RuntimeError(f"Could not decode video {path}: {exc}") from exc
    return frames, indices, fps


def _eval_crop(frames, size, crop):
    """Resize the short side, then crop at the start, middle or end."""
    height, width = frames.shape[1:3]
    short = min(height, width)
    h, w = (size * height // short, size * width // short)
    top, left = (h - size) * crop // 2, (w - size) * crop // 2
    result = np.empty((len(frames), size, size, 3), dtype=np.uint8)
    for i, frame in enumerate(frames):
        if short != size:
            frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_LINEAR)
        result[i] = frame[top : top + size, left : left + size]
    return torch.from_numpy(result).permute(0, 3, 1, 2).float()


def _train_crop(frames, size):
    # Apply the same spatial and photometric decisions to every frame.
    x = torch.from_numpy(frames).permute(0, 3, 1, 2)
    for _ in range(4):
        if random.random() < 0.5:
            magnitude = min(10, max(0, round(random.gauss(7, 0.5))))
            x = T.RandAugment(
                num_ops=1,
                magnitude=magnitude,
                num_magnitude_bins=11,
                interpolation=T.InterpolationMode.BILINEAR,
                fill=(128, 128, 128),
            )(x)
    box = T.RandomResizedCrop.get_params(x, (0.08, 1.0), (0.75, 4 / 3))
    x = TF.resize(TF.crop(x, *box).float(), [size, size], antialias=False)
    return TF.hflip(x) if random.random() < 0.5 else x


def _video_tensor(frames, size, train, crop):
    x = _train_crop(frames, size) if train else _eval_crop(frames, size, crop)
    x = TF.normalize(x.div_(255), MEAN, STD, inplace=True)
    if train:
        # One space-time box with independent random values at each pixel.
        erase = T.RandomErasing(p=0.25, scale=(0.02, 1 / 3), value="random")
        x = erase(x.flatten(0, 1)).reshape_as(x)
    return x.permute(1, 0, 2, 3)


def _waveform(path):
    command = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-xerror",
        "-i",
        str(path),
        "-map",
        "0:a:0",
        "-ac",
        "1",
        "-ar",
        str(SAMPLE_RATE),
        "-f",
        "f32le",
        "pipe:1",
    ]
    try:
        raw = subprocess.run(command, capture_output=True, check=True).stdout
    except FileNotFoundError as exc:
        raise RuntimeError("Install FFmpeg and put ffmpeg on PATH to decode audio") from exc
    except subprocess.CalledProcessError as exc:
        detail = exc.stderr.decode(errors="replace").strip()
        raise RuntimeError(f"Could not decode audio from {path}: {detail}") from exc
    samples = np.frombuffer(raw, dtype="<f4")
    if not samples.size or not np.isfinite(samples).all():
        raise ValueError(f"Empty or non-finite audio in {path}")
    return torch.from_numpy(samples.copy())


def _augment_waveform(wave):
    if random.random() < 0.2:
        wave = wave * random.uniform(0.8, 1.2)
    if random.random() < 0.2:
        wave = wave + torch.randn_like(wave) * (wave.square().mean() + 1e-8).sqrt() / 10
    # Keep the original round trip to preserve frame alignment. Quantized
    # ratios bound the size of the sinc kernels used by torchaudio.
    ratio = random.randint(90, 110)
    wave = torchaudio.functional.resample(wave, 100, ratio)
    return torchaudio.functional.resample(wave, ratio, 100)


@lru_cache(maxsize=1)
def _mel_transform():
    return torch.nn.Sequential(
        torchaudio.transforms.MelSpectrogram(
            sample_rate=SAMPLE_RATE,
            n_fft=1024,
            win_length=640,
            hop_length=160,
            f_min=50.0,
            f_max=8000.0,
            n_mels=MELS,
            power=2.0,
            center=True,
        ),
        torchaudio.transforms.AmplitudeToDB(stype="power"),
    )


def _aligned_mel(wave, indices, fps, train=False):
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError(f"Invalid video frame rate for audio alignment: {fps}")
    # Noise and masking must not manufacture a signal from a silent track.
    # The caller can detect and report a silent clip before using it.
    if not wave.any():
        return wave.new_zeros(MELS, len(indices))
    if train:
        wave = _augment_waveform(wave)
    half = int(SAMPLE_RATE * 0.16)
    windows = wave.new_zeros(len(indices), 2 * half)
    for i, frame in enumerate(indices):
        center = int((frame / fps) * SAMPLE_RATE)
        # The original loader left-aligns clipped windows, even at frame zero.
        part = wave[max(0, center - half) : center + half]
        windows[i, : part.numel()] = part
    mel = _mel_transform()(windows)
    if train:
        for window in mel:
            for axis, limit in ((1, 20), (0, 8)):
                for _ in range(2):
                    length = random.randint(0, limit)
                    start = random.randint(0, window.shape[axis] - length)
                    window.narrow(axis, start, length).zero_()
    features = mel.mean(dim=-1).T.contiguous()
    features = (features - features.mean()) / features.std().clamp_min(1e-6)
    if not torch.isfinite(features).all():
        raise ValueError("Non-finite log-mel features")
    return features


class ClipDataset(Dataset):
    """Read a headerless CSV of relative/path.mp4,label or an iterable of pairs.

    Each row has a unique path under root and label 0 or 1. Test clips have
    12 views, ordered by temporal segment, spatial crop, then manifest row.
    Items are (video, mel, label, clip_id, view_id). For repeated augmentation
    the two tensors gain a leading repeats axis and share the sampled frames
    and audio. With audio=False, the audio decoder is skipped entirely.
    """

    def __init__(self, manifest, root, size, split="test", audio=True, repeats=1):
        if split not in ("train", "val", "test"):
            raise ValueError("split must be train, val or test")
        if repeats < 1 or (split != "train" and repeats != 1):
            raise ValueError("repeats must be positive and can only exceed 1 for training")
        self.rows = _read_manifest(manifest)
        self.root = Path(root).resolve()
        self.size = size
        self.split = split
        self.audio = audio
        self.repeats = repeats

    def __len__(self):
        return len(self.rows) * (SEGMENTS * CROPS if self.split == "test" else 1)

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        view, row = divmod(index, len(self.rows))
        clip_id, label = self.rows[row]
        path = self.root / clip_id
        segment, crop = divmod(view, CROPS)
        train = self.split == "train"
        # The research loader applied random training crops during validation.
        # Use a deterministic center crop here, keeping the same temporal bins.
        if self.split == "val":
            crop = 1
        frames, indices, fps = _video_frames(path, self.split, segment)
        if self.audio:
            mel = _aligned_mel(_waveform(path), indices, fps, train)
        else:
            mel = torch.zeros(MELS, FRAMES)
        if self.repeats > 1:
            video = torch.stack(
                [_video_tensor(frames, self.size, train, crop) for _ in range(self.repeats)]
            )
            mel = mel.expand(self.repeats, -1, -1)
        else:
            video = _video_tensor(frames, self.size, train, crop)
        return video, mel, label, clip_id, view
