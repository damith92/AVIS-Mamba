"""Fine-tune AViSMamba on segmented videos with synchronized audio."""

import argparse
import math
import os
import random
from contextlib import nullcontext
from itertools import islice
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("paper", "dvd", "ntu"), default="paper")
    parser.add_argument("--train", type=Path, required=True, help="Training CSV")
    parser.add_argument("--val", type=Path, required=True, help="Validation CSV")
    parser.add_argument("--root", type=Path, required=True, help="Video directory")
    parser.add_argument("--output", type=Path, required=True)
    init = parser.add_mutually_exclusive_group(required=True)
    init.add_argument("--video-init", type=Path, help="VideoMamba backbone weights")
    init.add_argument("--weights", type=Path, help="Initialize the full model from this profile")
    parser.add_argument("--audio-init", type=Path, help="Optional AudioMamba backbone weights")
    parser.add_argument("--epochs", type=int, default=55)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=4, help="Clips per process")
    parser.add_argument("--repeats", type=int, default=2, help="Augmented views per clip")
    parser.add_argument("--accumulation", type=int, help="Microbatches per optimizer update")
    parser.add_argument("--lr", type=float, default=1e-4, help="Peak LR for 256 views per update")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if args.audio_init and not args.video_init:
        parser.error("--audio-init requires --video-init")
    if min(args.epochs, args.batch_size, args.repeats, args.lr) <= 0:
        parser.error("epochs, batch size, repeats and learning rate must be positive")
    if args.accumulation is not None and args.accumulation < 1:
        parser.error("--accumulation must be positive")
    if min(args.workers, args.warmup_epochs) < 0:
        parser.error("workers and warmup epochs must be nonnegative")
    return args


def parameter_groups(model):
    """Match the two LR scales used in the original VideoMamba experiments."""
    groups = {}
    skip = {"cls_token", "pos_embed", "temporal_pos_embedding", "av_loss_a2v_logit"}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        # The original layer assignment treated all Mamba blocks as the final layer.
        stem = name in {"cls_token", "pos_embed"} or name.startswith("patch_embed.")
        scale = 0.8 ** (len(model.layers) + 1) if stem else 1.0
        no_decay = param.ndim == 1 or name.endswith(".bias") or name in skip
        decay = 0.0 if no_decay else 0.05
        group = groups.setdefault(
            (scale, decay), {"params": [], "lr_scale": scale, "weight_decay": decay}
        )
        group["params"].append(param)
    return list(groups.values())


def learning_rate(step, total, warmup, peak):
    """Linear warmup followed by per-update cosine decay."""
    low = peak * 0.01
    if step < warmup:
        return low + (peak - low) * step / max(1, warmup - 1)
    progress = (step - warmup) / (total - warmup)
    return low + 0.5 * (peak - low) * (1 + math.cos(math.pi * progress))


def mix_batch(video, labels):
    """Mix video and smoothed targets while preserving the original audio batch."""
    targets = F.one_hot(labels, num_classes=2).float() * 0.9 + 0.05
    if random.random() < 0.5:
        # CutMix uses one spatial rectangle across the entire clip.
        ratio = math.sqrt(1 - random.betavariate(1.0, 1.0))
        height, width = video.shape[-2:]
        cy, cx = random.randrange(height), random.randrange(width)
        dy, dx = int(height * ratio) // 2, int(width * ratio) // 2
        y0, y1 = max(cy - dy, 0), min(cy + dy, height)
        x0, x1 = max(cx - dx, 0), min(cx + dx, width)
        patch = video[..., y0:y1, x0:x1]
        patch.copy_(patch.flip(0))
        keep = 1 - (y1 - y0) * (x1 - x0) / (height * width)
    else:
        keep = random.betavariate(0.8, 0.8)
        video.lerp_(video.flip(0), 1 - keep)
    return video, targets.lerp(targets.flip(0), 1 - keep)


def prepare_batch(batch, device):
    video, mel, labels, clip_ids, _ = batch
    if video.ndim == 6:  # flatten [batch, repeats, ...] in clip order
        labels = labels.repeat_interleave(video.shape[1])
        video, mel = video.flatten(0, 1), mel.flatten(0, 1)
    if not torch.isfinite(mel).all() or not mel.flatten(1).any(1).all():
        raise ValueError(f"Silent or nonfinite example in audio batch. Check clips {clip_ids}")
    return tuple(x.to(device, non_blocking=True) for x in (video, mel, labels))


def check_audio_gradients(model):
    """Stop before updating if training silently bypassed the audio branch."""
    encoder = model.audio_encoder
    for component, params in (
        ("audio patch embedding", encoder.patch_embed.parameters()),
        ("visual steering", (p for n, p in encoder.named_parameters() if "filmpp_xproj" in n)),
    ):
        norms = [p.grad.norm() for p in params if p.grad is not None]
        norm = torch.stack(norms).norm() if norms else None
        if norm is None or not torch.isfinite(norm) or norm == 0:
            raise RuntimeError(
                f"No usable gradients for {component}. Check audio and model settings."
            )


def reduce_totals(totals):
    if dist.is_initialized():
        dist.all_reduce(totals)
    return totals.tolist()


def train_epoch(model, loader, optimizer, device, args, epoch, peak):
    model.train()
    steps = len(loader) // args.accumulation
    if not steps:
        raise ValueError(
            "Too few training clips for one update. Reduce batch size or accumulation."
        )
    warmup = min(args.warmup_epochs, args.epochs - 1) * steps
    totals = torch.zeros(2, device=device, dtype=torch.float64)
    optimizer.zero_grad(set_to_none=True)
    # Use complete updates only, as in the original schedule.
    for index, batch in enumerate(islice(loader, steps * args.accumulation)):
        video, mel, labels = prepare_batch(batch, device)
        video, targets = mix_batch(video, labels)
        update = (index + 1) % args.accumulation == 0
        sync = isinstance(model, DistributedDataParallel) and not update
        with model.no_sync() if sync else nullcontext():
            with torch.autocast(
                device.type, dtype=torch.bfloat16, enabled=args.precision == "bf16"
            ):
                logits, av_loss = model(video, mel)
                loss = F.cross_entropy(logits, targets) + 0.4 * av_loss
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss")
            (loss / args.accumulation).backward()
        totals[0] += loss.detach()
        totals[1] += 1
        if update:
            step = epoch * steps + index // args.accumulation
            if step == 0:
                check_audio_gradients(
                    model.module if isinstance(model, DistributedDataParallel) else model
                )
            lr = learning_rate(step, args.epochs * steps, warmup, peak)
            for group in optimizer.param_groups:
                group["lr"] = lr * group["lr_scale"]
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
    loss_sum, count = reduce_totals(totals)
    return loss_sum / count


@torch.inference_mode()
def validate(model, loader, device, precision):
    model.eval()
    totals = torch.zeros(2, device=device, dtype=torch.long)
    for batch in loader:
        video, mel, labels = prepare_batch(batch, device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=precision == "bf16"):
            logits, _ = model(video, mel)
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Nonfinite validation logits")
        totals[0] += (logits.argmax(dim=1) == labels).sum()
        totals[1] += len(labels)
    correct, count = reduce_totals(totals)
    if not count:
        raise ValueError("Validation manifest is empty")
    return 100.0 * correct / count


def save_checkpoint(path, model, profile, epoch, accuracy):
    payload = {
        "model": model.state_dict(),
        "profile": profile,
        "epoch": epoch,
        "val_accuracy": accuracy,
    }
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def fit(args, device, rank, world):
    from avismamba import build_model, get_config
    from avismamba.checkpoints import initialize_backbones, load_weights
    from avismamba.data import ClipDataset

    random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    cfg = get_config(args.profile)
    args.accumulation = args.accumulation or cfg.accumulation
    train = ClipDataset(
        args.train, args.root, cfg.size, split="train", audio=True, repeats=args.repeats
    )
    val = ClipDataset(args.val, args.root, cfg.size, split="val", audio=True)
    sampler = DistributedSampler(train, world, rank, seed=args.seed, drop_last=True)
    options = {
        "batch_size": args.batch_size,
        "num_workers": args.workers,
        "pin_memory": device.type == "cuda",
    }
    train_loader = DataLoader(train, sampler=sampler, drop_last=True, **options)
    # Shard without padding, so each validation example contributes exactly once.
    val_loader = DataLoader(val, sampler=range(rank, len(val), world), **options)

    model = build_model(args.profile)
    if args.weights:
        load_weights(model, args.weights)
    else:
        initialize_backbones(model, args.video_init, args.audio_init)
    model.to(device)
    trainer = model
    if world > 1:
        ids = [device.index] if device.type == "cuda" else None
        trainer = DistributedDataParallel(model, device_ids=ids, find_unused_parameters=cfg.archive)

    views = args.batch_size * world * args.accumulation * args.repeats
    peak = args.lr * views / 256
    optimizer = torch.optim.AdamW(parameter_groups(model), lr=peak)
    best = -1.0
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=True)
        print(f"{args.profile} | {views} views per update | peak LR {peak:g}", flush=True)
    for epoch in range(args.epochs):
        sampler.set_epoch(epoch)
        loss = train_epoch(trainer, train_loader, optimizer, device, args, epoch, peak)
        accuracy = validate(model, val_loader, device, args.precision)
        if rank == 0:
            print(
                f"Epoch {epoch + 1}/{args.epochs} | loss {loss:.4f} | val {accuracy:.2f}%",
                flush=True,
            )
            save_checkpoint(args.output / "latest.pth", model, args.profile, epoch, accuracy)
            if accuracy > best:
                save_checkpoint(args.output / "best.pth", model, args.profile, epoch, accuracy)
                best = accuracy


def main(argv=None):
    args = parse_args(argv)
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    device = torch.device(args.device)
    if device.type == "cuda":
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
        torch.cuda.set_device(device)
        if args.precision == "bf16" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("This GPU does not support bfloat16. Use --precision fp32.")
    if world > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    try:
        fit(args, device, rank, world)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
