"""Load, check or export AViS-Mamba weights without restoring training state."""

import argparse
import hashlib
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .config import PROFILES
from .model import build_model

ARCHIVE_SHA256 = {
    "dvd": "eb6c950d9c6da1d9974a3a2b7b0ea79dd09054e7f51d74ee4514a8817b2158a5",
    "ntu": "92194ec28189796a610e7dc491e93b819eb789a1ebb6c16c02747b18887508f4",
}


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for part in iter(lambda: stream.read(4 << 20), b""):
            digest.update(part)
    return digest.hexdigest()


def read_checkpoint(path):
    """The two training archives use different NumPy scalar module paths."""
    # Only the archived runs need Namespace and float64 learning-rate metadata.
    scalar = np._core.multiarray.scalar if hasattr(np, "_core") else np.core.multiarray.scalar
    allowed = [
        argparse.Namespace,
        np.dtype,
        type(np.dtype("float64")),
        (scalar, "numpy._core.multiarray.scalar"),
        (scalar, "numpy.core.multiarray.scalar"),
    ]
    with torch.serialization.safe_globals(allowed):
        return torch.load(path, map_location="cpu", weights_only=True)


def _tensors(checkpoint):
    for key in ("model", "state_dict", "module"):
        if isinstance(checkpoint.get(key), dict):
            checkpoint = checkpoint[key]
            break
    if not checkpoint or not all(isinstance(v, torch.Tensor) for v in checkpoint.values()):
        raise ValueError("Expected a PyTorch state dict or a checkpoint containing one.")
    if all(k.startswith("module.") for k in checkpoint):
        return {k.removeprefix("module."): v for k, v in checkpoint.items()}
    return checkpoint


def load_weights(model, path):
    """Strict loading for evaluation and for continued fine-tuning."""
    state = _tensors(read_checkpoint(path))
    expected = model.state_dict()
    missing = expected.keys() - state.keys()
    extra = state.keys() - expected.keys()
    wrong = [k for k in expected.keys() & state.keys() if state[k].shape != expected[k].shape]
    if missing or extra or wrong:
        raise ValueError(
            f"Checkpoint does not match this profile. Missing {len(missing)}, "
            f"unexpected {len(extra)}, shape mismatches {len(wrong)}. "
            f"First mismatches: {sorted(missing | extra | set(wrong))[:5]}"
        )
    model.load_state_dict(state, strict=True)


def _resize_positions(value, grid, audio=False):
    # Both formats reserve index zero for the class embedding.
    cls, patches = value[:, :1], value[:, 1:]
    height = grid[0] if audio else math.isqrt(patches.size(1))
    if not height or patches.size(1) % height:
        raise ValueError("Cannot infer the source position grid")
    patches = patches.transpose(1, 2).reshape(1, value.size(-1), height, -1)
    patches = F.interpolate(patches.float(), size=grid, mode="bicubic", align_corners=False)
    return torch.cat((cls, patches.flatten(2).transpose(1, 2).to(value.dtype)), dim=1)


def _backbone_weights(model, path, audio):
    source = _tensors(read_checkpoint(path))
    prefix = "audio_encoder." if audio else ""
    if audio and any(k.startswith(prefix) for k in source):
        source = {k.removeprefix(prefix): v for k, v in source.items() if k.startswith(prefix)}
    source = {k.removeprefix("backbone.").removeprefix("encoder."): v for k, v in source.items()}
    cfg = model.cfg
    grid = (
        (cfg.mel_bins // cfg.patch, cfg.frames // cfg.patch)
        if audio
        else (cfg.size // cfg.patch,) * 2
    )
    target = model.audio_encoder if audio else model
    weights = {}
    for name, dest in target.state_dict().items():
        if not name.startswith(
            (
                "patch_embed.",
                "layers.",
                "norm_f.",
                "cls_token",
                "pos_embed",
                "temporal_pos_embedding",
            )
        ):
            continue
        if ".filmpp_" in name:
            continue
        if name not in source:
            raise ValueError(f"{path} is missing backbone tensor {name}")
        value = source[name]
        if value.shape != dest.shape and name in ("pos_embed", "pos_embed.pos_embed"):
            value = _resize_positions(value, grid, audio)
        if value.shape != dest.shape and name == "temporal_pos_embedding":
            value = F.interpolate(
                value.transpose(1, 2), size=cfg.frames, mode="linear", align_corners=False
            ).transpose(1, 2)
        if value.shape != dest.shape:
            raise ValueError(f"{name} has shape {tuple(value.shape)}, expected {tuple(dest.shape)}")
        weights[prefix + name] = value
    return weights


def initialize_backbones(model, video_path, audio_path=None):
    """Initialize only backbone tensors. Keep new classification and steering layers."""
    weights = _backbone_weights(model, video_path, audio=False)
    if audio_path is not None:
        weights.update(_backbone_weights(model, audio_path, audio=True))
    else:
        print("No audio initializer supplied. Training the audio encoder from scratch.")
    model.load_state_dict(weights, strict=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, choices=PROFILES)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument(
        "--verify-archive", action="store_true", help="Check the original training archive SHA-256"
    )
    parser.add_argument(
        "--export", type=Path, help="Save just the strict model state to a new file"
    )
    args = parser.parse_args()
    if args.verify_archive:
        if args.profile not in ARCHIVE_SHA256:
            parser.error("Only the dvd and ntu archives have published hashes.")
        if sha256(args.weights) != ARCHIVE_SHA256[args.profile]:
            parser.error("SHA-256 differs from the original archive. Check the file and profile.")
        print("Archive SHA-256 matches.")
    model = build_model(args.profile)
    load_weights(model, args.weights)
    n = sum(p.numel() for p in model.parameters())
    print(
        f"Strict load passed for {args.profile}: {len(model.state_dict()):,} tensors, {n:,} parameters."
    )
    if args.export:
        args.export.parent.mkdir(parents=True, exist_ok=True)
        with args.export.open("xb") as stream:
            torch.save(model.state_dict(), stream)
        print(f"Exported model only to {args.export} (SHA-256 {sha256(args.export)}).")


if __name__ == "__main__":
    main()
