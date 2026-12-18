"""Small CPU checks for the fine-tuning loop, independent of CUDA kernels."""

import math
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

import train


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embed = nn.Linear(3, 4)
        self.layers = nn.ModuleList([nn.Linear(4, 4)])
        self.audio_encoder = nn.Module()
        self.audio_encoder.patch_embed = nn.Linear(6, 4)
        self.audio_encoder.filmpp_xproj = nn.Linear(4, 4)
        self.head = nn.Linear(4, 2)

    def forward(self, video, mel):
        visual = self.layers[0](self.patch_embed(video.mean((2, 3, 4))))
        audio = self.audio_encoder.patch_embed(mel.flatten(1))
        audio = self.audio_encoder.filmpp_xproj(audio)
        return self.head(visual + audio), (visual - audio).square().mean()


def make_batch():
    video = torch.randn(2, 2, 3, 2, 4, 4)
    mel = torch.randn(2, 2, 3, 2)
    return video, mel, torch.tensor([0, 1]), ["a", "b"], torch.zeros(2)


class TrainTests(unittest.TestCase):
    def setUp(self):
        random.seed(123)
        torch.manual_seed(123)
        self.device = torch.device("cpu")

    def test_schedule_and_groups(self):
        peak = 5e-5
        self.assertAlmostEqual(train.learning_rate(0, 10, 2, peak), peak * 0.01)
        self.assertAlmostEqual(train.learning_rate(1, 10, 2, peak), peak)
        self.assertAlmostEqual(train.learning_rate(2, 10, 2, peak), peak)
        self.assertAlmostEqual(train.learning_rate(6, 10, 2, peak), peak * 0.505)
        model = TinyModel()
        groups = {p: group for group in train.parameter_groups(model) for p in group["params"]}
        self.assertEqual(set(groups), set(model.parameters()))
        self.assertAlmostEqual(groups[model.patch_embed.weight]["lr_scale"], 0.8**2)
        self.assertEqual(groups[model.layers[0].weight]["lr_scale"], 1.0)
        self.assertEqual(groups[model.head.bias]["weight_decay"], 0.0)
        self.assertEqual(groups[model.head.weight]["weight_decay"], 0.05)

    def test_repeated_views_and_audio_guards(self):
        batch = make_batch()
        video, mel, labels = train.prepare_batch(batch, self.device)
        self.assertEqual(video.shape, (4, 3, 2, 4, 4))
        self.assertEqual(mel.shape, (4, 3, 2))
        self.assertEqual(labels.tolist(), [0, 0, 1, 1])
        for value in (0, float("nan")):
            batch[1].fill_(value)
            with self.assertRaisesRegex(ValueError, "audio batch"):
                train.prepare_batch(batch, self.device)
        with self.assertRaisesRegex(RuntimeError, "audio patch"):
            train.check_audio_gradients(TinyModel())

    def test_optimizer_validation_and_checkpoint(self):
        model = TinyModel()
        optimizer = torch.optim.AdamW(train.parameter_groups(model))
        args = SimpleNamespace(accumulation=2, epochs=1, warmup_epochs=0, precision="fp32")
        audio = model.audio_encoder.filmpp_xproj.weight
        initial = audio.detach().clone()
        loss = train.train_epoch(
            model,
            [make_batch() for _ in range(4)],
            optimizer,
            self.device,
            args,
            epoch=0,
            peak=1e-3,
        )
        self.assertTrue(math.isfinite(loss))
        self.assertEqual(optimizer.state[audio]["step"].item(), 2)
        self.assertFalse(torch.equal(initial, audio))
        video, mel, labels, names, views = make_batch()
        val = [(video[:, 0], mel[:, 0], labels, names, views)]
        accuracy = train.validate(model, val, self.device, args.precision)
        self.assertIn(accuracy, (0.0, 50.0, 100.0))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "best.pth"
            train.save_checkpoint(path, model, "paper", 0, accuracy)
            saved = torch.load(path, map_location="cpu", weights_only=True)
            self.assertEqual(saved["val_accuracy"], accuracy)
            self.assertEqual(saved["profile"], "paper")
            TinyModel().load_state_dict(saved["model"], strict=True)


if __name__ == "__main__":
    unittest.main()
