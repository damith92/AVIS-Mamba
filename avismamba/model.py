"""AViS-Mamba model with the tensor names used in the research checkpoints.

The visual token order and residuals follow VideoMamba. Audio uses the AuM
middle class token, with position 0 reserved for it in the position table.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .config import Config, get_config
from .mixer import Mixer, Steering


def drop_path(x, probability, training):
    if not training or not probability:
        return x
    keep = 1 - probability
    mask = x.new_empty(x.size(0), 1, 1).bernoulli_(keep)
    return x * mask / keep


class Block(nn.Module):
    def __init__(self, cfg, audio=False, probability=0.0):
        super().__init__()
        self.mixer = Mixer(cfg, audio)
        self.norm = nn.RMSNorm(cfg.width, eps=1e-5)
        self.probability = probability

    def forward(self, hidden, residual, context=None):
        if residual is None:
            residual = hidden.float()
        else:
            residual = residual + drop_path(hidden, self.probability, self.training)
        hidden = self.mixer(self.norm(residual), context)
        return hidden, residual


class AudioEncoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        count = (cfg.mel_bins // cfg.patch) * (cfg.frames // cfg.patch)
        self.cls_token = nn.Parameter(torch.empty(1, 1, cfg.width))
        self.layers = nn.ModuleList(Block(cfg, audio=True) for _ in range(cfg.depth))
        self.norm_f = nn.RMSNorm(cfg.width, eps=1e-5)
        self.patch_embed = nn.Module()
        self.patch_embed.proj = nn.Conv2d(1, cfg.width, cfg.patch, stride=cfg.patch)
        # AuM uses LeCun initialization truncated at two standard deviations.
        sigma = 1 / (cfg.patch * 0.879625661)
        nn.init.trunc_normal_(self.patch_embed.proj.weight, std=sigma, a=-2 * sigma, b=2 * sigma)
        nn.init.zeros_(self.patch_embed.proj.bias)
        self.pos_embed = nn.Module()
        self.pos_embed.pos_embed = nn.Parameter(torch.empty(1, count + 1, cfg.width))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed.pos_embed, std=0.02)

    def forward(self, mel, contexts):
        patches = self.patch_embed.proj(mel[:, None]).flatten(2).transpose(1, 2)
        middle = patches.size(1) // 2
        pos = self.pos_embed.pos_embed
        patches = patches + pos[:, 1:]
        cls = (self.cls_token + pos[:, :1]).expand(mel.size(0), -1, -1)
        hidden = torch.cat((patches[:, :middle], cls, patches[:, middle:]), dim=1)
        residual = None
        for layer, visual_cls in zip(self.layers, contexts, strict=True):
            hidden, residual = layer(hidden, residual, visual_cls)
        return self.norm_f((residual + hidden)[:, middle])


class AViSMamba(nn.Module):
    """Two-class clip classifier. Pass mel=None to explicitly bypass audio."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.checkpoint_video = True
        d = cfg.width
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d))
        self.pos_embed = nn.Parameter(torch.empty(1, (cfg.size // cfg.patch) ** 2 + 1, d))
        self.temporal_pos_embedding = nn.Parameter(torch.zeros(1, cfg.frames, d))
        if cfg.archive:
            self.no_audio_embed = nn.Parameter(torch.zeros(1, d))
        else:
            self.register_buffer("no_audio_embed", torch.zeros(1, d), persistent=False)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))
        self.av_loss_a2v_logit = nn.Parameter(torch.zeros(())) if cfg.adaptive_loss else None
        self.patch_embed = nn.Module()
        kernel = (1, cfg.patch, cfg.patch)
        self.patch_embed.proj = nn.Conv3d(3, d, kernel, stride=kernel)
        self.head = nn.Linear(d, 2) if cfg.archive else nn.Linear(2 * d, 1)
        self.audio_encoder = AudioEncoder(cfg)
        if cfg.archive:
            self.fusion_proj = nn.Linear(2 * d, d)
        else:
            self.align_video = nn.Linear(d, d)
            self.align_audio = nn.Linear(d, d)
        self.layers = nn.ModuleList(
            Block(cfg, probability=cfg.drop_path * max(0, i - 1) / max(cfg.depth - 1, 1))
            for i in range(cfg.depth)
        )
        self.norm_f = nn.RMSNorm(d, eps=1e-5)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, Mixer):
            nn.init.kaiming_uniform_(module.out_proj.weight, a=math.sqrt(5))
            with torch.no_grad():
                module.out_proj.weight.div_(math.sqrt(self.cfg.depth))

    def set_gate_override(self, value=None):
        """Fix the routing gates for an intervention, or restore them with None."""
        if value is not None:
            if not self.cfg.gate:
                raise ValueError("Gate override is unavailable for the selected profile.")
            if not 0 <= value <= 1:
                raise ValueError("A gate value must be between 0 and 1.")
        for module in self.audio_encoder.modules():
            if isinstance(module, Steering):
                module.gate_override = value

    def encode_video(self, video):
        # Flatten in frame-major order. The class token has no temporal offset.
        x = self.patch_embed.proj(video).flatten(3).permute(0, 2, 3, 1)
        x = x + self.pos_embed[:, None, 1:] + self.temporal_pos_embedding[:, :, None]
        cls = (self.cls_token + self.pos_embed[:, :1]).expand(x.size(0), -1, -1)
        x = torch.cat((cls, x.flatten(1, 2)), dim=1)
        residual, contexts = None, []
        for layer in self.layers:
            if self.checkpoint_video and self.training and torch.is_grad_enabled():
                x, residual = checkpoint(layer, x, residual, use_reentrant=False)
            else:
                x, residual = layer(x, residual)
            # Copy only the CLS vector so inference can release the long sequence.
            contexts.append(x[:, 0].clone())
        x = residual[:, 0] + drop_path(x[:, :1], self.cfg.drop_path, self.training)[:, 0]
        return self.norm_f(x), contexts

    def avinfonce_loss(self, video, audio):
        if not self.cfg.archive:
            video = self.align_video(video)
            audio = self.align_audio(audio)
        scale = self.logit_scale.exp().clamp(max=100)
        scores = scale * (F.normalize(audio, dim=-1) @ F.normalize(video, dim=-1).T)
        labels = torch.arange(scores.size(0), device=scores.device)
        weight = 0.5
        if self.av_loss_a2v_logit is not None:
            margin = self.cfg.min_weight
            weight = margin + (1 - 2 * margin) * self.av_loss_a2v_logit.sigmoid()
        return weight * F.cross_entropy(scores, labels) + (1 - weight) * F.cross_entropy(
            scores.T, labels
        )

    def forward(self, video, mel=None):
        """Return (logits, AV-InfoNCE) for RGB [B,3,T,H,W] and log-mel [B,F,T]."""
        cfg = self.cfg
        if tuple(video.shape[1:]) != (3, cfg.frames, cfg.size, cfg.size):
            raise ValueError(f"Expected RGB [B,3,{cfg.frames},{cfg.size},{cfg.size}]")
        if mel is not None and tuple(mel.shape) != (video.size(0), cfg.mel_bins, cfg.frames):
            raise ValueError(f"Expected log-mel [B,{cfg.mel_bins},{cfg.frames}]")
        visual, contexts = self.encode_video(video)
        if mel is None:
            audio = self.no_audio_embed.expand(video.size(0), -1)
        else:
            audio = self.audio_encoder(mel.to(self.cls_token.dtype), contexts)
        pair = torch.cat((visual, audio), dim=-1)
        if cfg.archive:
            logits = self.head(self.fusion_proj(pair))
        else:
            # A single violence logit q. Softmax([q, 0])[0] equals sigmoid(q),
            # so class 0 keeps its original meaning for both training and testing.
            q = self.head(pair)
            logits = torch.cat((q, torch.zeros_like(q)), dim=-1)
        return logits, self.avinfonce_loss(visual, audio)


def build_model(profile="paper"):
    return AViSMamba(get_config(profile))
