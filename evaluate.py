"""Classify one segmented clip or evaluate a manifest using four segments and three crops."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from avismamba import build_model
from avismamba.checkpoints import load_weights
from avismamba.config import PROFILES
from avismamba.data import CROPS, SEGMENTS, ClipDataset

LABELS = ("violent", "non-violent")


def aggregate(views):
    """Average softmax probabilities over all unique views of each relative path."""
    grouped = defaultdict(dict)
    labels = {}
    for clip, view, target, probs in views:
        if labels.setdefault(clip, target) != target:
            raise ValueError(f"Conflicting labels for {clip}")
        if view in grouped[clip]:
            raise ValueError(f"Duplicate view {view} for {clip}")
        grouped[clip][view] = probs
    for clip, values in grouped.items():
        if set(values) != set(range(SEGMENTS * CROPS)):
            raise ValueError(f"Incomplete views for {clip}")
        probs = torch.stack(list(values.values())).mean(0)
        yield clip, labels[clip], int(probs.argmax()), *probs.tolist()


def metrics(rows):
    """Compute accuracy, violent, non-violent and macro F1 percentages."""
    if not rows:
        raise ValueError("No predictions")
    matrix = [[0, 0], [0, 0]]
    for _, target, prediction, *_ in rows:
        matrix[target][prediction] += 1
    correct_v, false_nv = matrix[0]
    false_v, correct_nv = matrix[1]
    errors = false_nv + false_v
    f1 = [200 * tp / max(1, 2 * tp + errors) for tp in (correct_v, correct_nv)]
    return {
        "accuracy": 100 * (correct_v + correct_nv) / len(rows),
        "F1-V": f1[0],
        "F1-NV": f1[1],
        "macro-F1": sum(f1) / 2,
    }


def predict_views(model, loader, device, use_audio, bf16):
    for video, mel, labels, clips, views in loader:
        video = video.to(device, non_blocking=True)
        if use_audio and not mel.flatten(1).any(1).all():
            raise ValueError(
                f"Silent audio features in {clips}. Check tracks or explicitly run --no-audio."
            )
        mel = mel.to(device, non_blocking=True) if use_audio else None
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
            logits, _ = model(video, mel)
        if not torch.isfinite(logits).all():
            raise FloatingPointError(f"Nonfinite logits in {clips}")
        probs = logits.float().softmax(-1).cpu()
        yield from zip(clips, views.tolist(), labels.tolist(), probs, strict=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, choices=PROFILES)
    parser.add_argument("--weights", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--clip", type=Path, help="Single local video")
    source.add_argument("--manifest", type=Path, help="Headerless CSV with clip path and label")
    parser.add_argument("--root", type=Path, help="Directory for paths in the manifest")
    parser.add_argument("--output", type=Path, help="Write per-clip probabilities to a CSV")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--no-audio", action="store_true", help="Bypass audio (learned embedding for archives)"
    )
    modes.add_argument(
        "--force-gate", type=float, help="Set every routing gate to a number in [0,1]"
    )
    args = parser.parse_args(argv)
    if args.manifest and not args.root:
        parser.error("Supply --root with --manifest.")
    if args.clip and args.root:
        parser.error("Use --clip with a direct path. --root applies to manifests only.")
    if args.batch_size <= 0 or args.workers < 0:
        parser.error("Batch size must be positive and workers nonnegative.")
    if args.force_gate is not None and (
        not PROFILES[args.profile].gate or not 0 <= args.force_gate <= 1
    ):
        parser.error("--force-gate requires a gated profile and a value in [0,1].")
    if args.output and args.output.resolve() in {
        p.resolve() for p in (args.weights, args.clip, args.manifest) if p
    }:
        parser.error("Choose an output path distinct from the input files.")
    return args


@torch.inference_mode()
def main(argv=None):
    args = parse_args(argv)
    device = torch.device(args.device)
    bf16 = args.precision == "bf16"
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "No CUDA device found. Use --device cpu --precision fp32 for the slow reference path."
            )
        if bf16 and not torch.cuda.is_bf16_supported():
            raise RuntimeError("Use --precision fp32 on this GPU.")
    if args.clip:
        manifest, root = [(args.clip.name, 0)], args.clip.parent
    else:
        manifest, root = args.manifest, args.root
    use_audio = not args.no_audio
    dataset = ClipDataset(manifest, root, PROFILES[args.profile].size, audio=use_audio)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )
    model = build_model(args.profile)
    load_weights(model, args.weights)
    model.set_gate_override(args.force_gate)
    model.to(device).eval()
    mode = "audio + video" if use_audio else "audio bypassed"
    print(
        f"{args.profile} | {mode} | {len(dataset.rows)} clip(s) | {SEGMENTS * CROPS} views",
        flush=True,
    )
    rows = list(aggregate(predict_views(model, loader, device, use_audio, bf16)))
    if args.clip:
        name, _, prediction, p_v, p_nv = rows[0]
        print(f"{name} | {LABELS[prediction]} | P(violent) {p_v:.5f} | P(non-violent) {p_nv:.5f}")
    else:
        print(" | ".join(f"{key} {value:.2f}%" for key, value in metrics(rows).items()))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(("clip", "label", "prediction", "p_violent", "p_non_violent"))
            for clip, label, pred, pv, pnv in rows:
                writer.writerow((clip, "" if args.clip else label, pred, pv, pnv))


if __name__ == "__main__":
    main()
