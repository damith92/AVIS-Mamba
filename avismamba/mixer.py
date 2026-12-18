"""Selective state-space operators for the two AViS-Mamba streams.

Adapted from Mamba (Copyright (c) 2023, Tri Dao, Albert Gu) and VideoMamba.
This implementation uses the public selective scan, with separate projections
for the reverse visual scan and conditional projections for the audio scan.
"""

import math
from functools import lru_cache

import torch
from torch import nn
from torch.nn import functional as F

from .config import Config


@lru_cache(maxsize=1)
def cuda_scan():
    """Import lazily so metadata checks and small CPU tests need only PyTorch."""
    try:
        import selective_scan_cuda  # noqa: F401
        from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            "CUDA inference needs the Mamba selective_scan_cuda extension. "
            "See the installation section in README.md."
        ) from exc
    return selective_scan_fn


def scan_reference(u, delta, A, B, C, D, z, delta_bias):
    """Real-valued scan for CPU verification. B and C are shared across channels.

    Keep a bounded working set during inference, even for long video sequences.
    The CUDA path uses the same recurrence in a fused kernel.
    """
    dtype = u.dtype
    step = F.softplus(delta.float() + delta_bias.float()[None, :, None])
    batch, channels, length = u.shape
    h = u.new_zeros(batch, channels, A.size(1), dtype=torch.float32)
    outputs = []
    for start in range(0, length, 64):
        sl = slice(start, start + 64)
        dt = step[:, :, sl].permute(2, 0, 1).unsqueeze(-1)
        signal = u[:, :, sl].float().permute(2, 0, 1).unsqueeze(-1)
        decay = torch.exp(dt * A.float())
        drive = dt * signal * B[:, :, sl].float().permute(2, 0, 1).unsqueeze(2)
        readout = C[:, :, sl].float().permute(2, 0, 1).unsqueeze(2)
        states = []
        for a, b in zip(decay.unbind(), drive.unbind()):
            h = torch.addcmul(b, a, h)
            states.append(h)
        outputs.append((torch.stack(states) * readout).sum(-1))
    y = torch.cat(outputs).permute(1, 2, 0) + u.float() * D.float()[None, :, None]
    return (y * F.silu(z.float())).to(dtype)


class Steering(nn.Module):
    """Low-rank update with clip-wise or archived token-wise conditioning."""

    def __init__(self, dim_in, dim_out, rank, cfg):
        super().__init__()
        self.scale = cfg.alpha / rank
        self.V = nn.Linear(dim_in, rank, bias=False)
        self.U = nn.Linear(rank, dim_out, bias=False)
        context_width = (2 if cfg.archive else 1) * cfg.width
        self.s_net = nn.Sequential(
            nn.LayerNorm(context_width) if cfg.archive else nn.Identity(),
            nn.Linear(context_width, cfg.hidden),
            nn.GELU(),
            nn.Linear(cfg.hidden, rank),
        )
        self.g_net = (
            nn.Sequential(
                nn.LayerNorm(context_width) if cfg.archive else nn.Identity(),
                nn.Linear(context_width, 1),
            )
            if cfg.gate
            else None
        )
        self.gate_override = None

    def forward(self, x, context):
        s = self.s_net(context).tanh()
        update = self.U(self.V(x) * s)
        if self.g_net is not None:
            gate = (
                self.g_net(context).sigmoid() if self.gate_override is None else self.gate_override
            )
            update = update * gate
        return update * self.scale


class Mixer(nn.Module):
    """Checkpoint-compatible visual or audio mixer.

    The archived audio path only scans forward. The paper profile applies a
    shared visual controller to the two directions of the audio block.
    """

    def __init__(self, cfg: Config, audio: bool):
        super().__init__()
        dim = cfg.width
        inner = 2 * dim
        self.dt_rank = math.ceil(dim / 16)
        self.state_size = 16
        self.audio = audio
        self.archive = cfg.archive
        joint = self.dt_rank + 2 * self.state_size
        self.in_proj = nn.Linear(dim, 2 * inner, bias=False)
        self.out_proj = nn.Linear(inner, dim, bias=False)
        for suffix in ("", "_b"):
            spectrum = torch.arange(1, self.state_size + 1, dtype=torch.float32)
            setattr(self, "A" + suffix + "_log", nn.Parameter(spectrum.log().repeat(inner, 1)))
            setattr(self, "D" + suffix, nn.Parameter(torch.ones(inner)))
            setattr(self, "conv1d" + suffix, nn.Conv1d(inner, inner, 4, padding=3, groups=inner))
            setattr(self, "x_proj" + suffix, nn.Linear(inner, joint, bias=False))
            setattr(self, "dt_proj" + suffix, nn.Linear(self.dt_rank, inner))
        if audio:
            self.filmpp_xproj = Steering(inner, joint, cfg.rank, cfg)
            self.filmpp_dtproj = (
                Steering(self.dt_rank, inner, max(2, cfg.rank // 2), cfg) if cfg.steer_dt else None
            )

    def _direction(self, xz, context=None, reverse=False):
        if reverse:
            conv, proj, step = self.conv1d_b, self.x_proj_b, self.dt_proj_b
            spectrum, skip = self.A_b_log, self.D_b
        else:
            conv, proj, step = self.conv1d, self.x_proj, self.dt_proj
            spectrum, skip = self.A_log, self.D

        x, z = xz.chunk(2, dim=1)
        x = F.silu(conv(x)[..., : x.size(-1)]).contiguous()
        tokens = x.transpose(1, 2)
        params = proj(tokens)
        if context is not None:
            params = params + self.filmpp_xproj(tokens, context)
        raw, B, C = params.split([self.dt_rank, self.state_size, self.state_size], dim=-1)
        delta = F.linear(raw, step.weight)
        if context is not None and self.filmpp_dtproj is not None:
            delta = delta + self.filmpp_dtproj(raw, context)

        scan = cuda_scan() if x.is_cuda else scan_reference
        kwargs = {"delta_softplus": True} if x.is_cuda else {}
        return scan(
            x,
            delta.transpose(1, 2).contiguous(),
            -spectrum.float().exp(),
            B.transpose(1, 2).contiguous(),
            C.transpose(1, 2).contiguous(),
            skip.float(),
            z=z.contiguous(),
            delta_bias=step.bias.float(),
            **kwargs,
        )

    def forward(self, tokens, visual_cls=None):
        xz = self.in_proj(tokens).transpose(1, 2)
        if self.audio:
            if visual_cls is None:
                raise ValueError("Audio steering requires one visual context per layer.")
            if self.archive:
                visual = visual_cls[:, None].expand_as(tokens)
                context = torch.cat((tokens, visual), dim=-1)
                y = self._direction(xz, context)
            else:
                # Equation 4 has one context per clip. Broadcast the resulting
                # rank vector and gate across tokens in both scan directions.
                context = F.layer_norm(visual_cls.float(), (tokens.size(-1),))[:, None]
                forward = self._direction(xz, context)
                backward = self._direction(xz.flip(-1), context, reverse=True)
                y = (forward + backward.flip(-1)) * 0.5
        else:
            y = self._direction(xz) + self._direction(xz.flip(-1), reverse=True).flip(-1)
        return self.out_proj(y.transpose(1, 2))
