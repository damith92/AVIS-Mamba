"""Regression checks using compact models and full-size metadata. No weights required."""

import importlib.util
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import torch

from avismamba import AViSMamba, Config, build_model
from avismamba.checkpoints import initialize_backbones, load_weights
from avismamba.mixer import cuda_scan, scan_reference

SMALL = Config(size=16, frames=8, patch=4, mel_bins=8, width=16, depth=2, hidden=16, drop_path=0)


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(37)

    def test_archive_layouts(self):
        with torch.device("meta"):
            for profile, count, params, positions in (
                ("dvd", 1874, 157956804, 257),
                ("ntu", 1361, 152736003, 197),
            ):
                model = build_model(profile)
                state = model.state_dict()
                self.assertEqual(len(state), count)
                self.assertEqual(sum(p.numel() for p in model.parameters()), params)
                self.assertEqual(state["pos_embed"].shape[1], positions)
                self.assertEqual("av_loss_a2v_logit" in state, profile == "dvd")
                self.assertEqual(
                    sum("filmpp_dtproj.V" in k for k in state), 32 if profile == "dvd" else 0
                )
                self.assertEqual(
                    sum("g_net.1.weight" in k for k in state), 64 if profile == "dvd" else 0
                )

    def test_real_audio_gradient_and_intervention(self):
        model = AViSMamba(SMALL)
        # Make the intervention visible above FP32 rounding in this tiny model.
        with torch.no_grad():
            for layer in model.audio_encoder.layers:
                for adapter in (layer.mixer.filmpp_xproj, layer.mixer.filmpp_dtproj):
                    adapter.U.weight.mul_(10)
                    adapter.V.weight.mul_(10)
                    adapter.s_net[3].bias.fill_(0.5)
        video = torch.randn(3, 3, 8, 16, 16)
        mel = torch.randn(3, 8, 8, requires_grad=True)
        logits, av = model(video, mel)
        self.assertEqual(tuple(logits.shape), (3, 2))
        (logits.square().mean() + 0.4 * av).backward()
        self.assertGreater(mel.grad.norm().item(), 0)
        self.assertIsNone(model.no_audio_embed.grad)
        self.assertGreater(model.av_loss_a2v_logit.grad.abs().item(), 0)
        mixer = model.audio_encoder.layers[0].mixer
        for mod in (mixer.filmpp_xproj, mixer.filmpp_dtproj):
            self.assertGreater(mod.g_net[1].weight.grad.norm().item(), 0)
        model.eval()
        with torch.no_grad():
            model.set_gate_override(0.0)
            off = model(video, mel)[0]
            model.set_gate_override(1.0)
            on = model(video, mel)[0]
            self.assertFalse(torch.equal(off, on))
            model.set_gate_override(None)
            torch.testing.assert_close(model(video, mel)[0], logits.detach())
            self.assertFalse(torch.equal(model(video, None)[0], logits))
        with self.assertRaises(ValueError):
            model.set_gate_override(1.1)

    def test_clip_controller_and_archived_path(self):
        video = torch.randn(2, 3, 8, 16, 16)
        for archive in (False, True):
            mel = torch.randn(2, 8, 8, requires_grad=True)
            model = AViSMamba(replace(SMALL, archive=archive)).eval()
            shapes = []
            gate = model.audio_encoder.layers[0].mixer.filmpp_xproj.g_net
            handle = gate.register_forward_hook(lambda m, x, y, saved=shapes: saved.append(y.shape))
            logits, _ = model(video, mel)
            handle.remove()
            logits[:, 0].sum().backward()
            self.assertGreater(mel.grad[:, :4].abs().sum().item(), 0)
            upper = mel.grad[:, 4:].abs().sum().item()
            if archive:
                self.assertEqual(shapes, [(2, 5, 1)])
                self.assertEqual(upper, 0)
            else:
                self.assertEqual(shapes, [(2, 1, 1)] * 2)
                self.assertGreater(upper, 0)
                torch.testing.assert_close(logits.softmax(1)[:, 0], logits[:, 0].sigmoid())

    def test_strict_loading_and_backbone_transfer(self):
        original = AViSMamba(SMALL)
        altered = AViSMamba(replace(SMALL, gate=False, steer_dt=False, adaptive_loss=False))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "tiny.pth"
            torch.save({"model": original.state_dict()}, path)
            with self.assertRaisesRegex(ValueError, "does not match"):
                load_weights(altered, path)
            with self.assertRaisesRegex(ValueError, "Gate override"):
                altered.set_gate_override(1)
            copy = AViSMamba(SMALL)
            load_weights(copy, path)
            for k, v in original.state_dict().items():
                torch.testing.assert_close(copy.state_dict()[k], v)
            larger = AViSMamba(replace(SMALL, size=24, frames=12))
            head = larger.head.weight.detach().clone()
            initialize_backbones(larger, path, path)
            self.assertEqual(larger.pos_embed.shape[1], 37)
            self.assertEqual(larger.audio_encoder.pos_embed.pos_embed.shape[1], 7)
            torch.testing.assert_close(head, larger.head.weight)
            torch.testing.assert_close(
                larger.audio_encoder.cls_token, original.audio_encoder.cls_token
            )

    def test_scan_across_chunk_boundary(self):
        # Unit inputs with delta = ln(2), A = -1 give a geometric recurrence.
        u = torch.ones(1, 1, 67)
        a = -torch.ones(1, 1)
        zero = torch.zeros(1)
        out = scan_reference(u, 0 * u, a, u, u, zero, u, zero)
        t = torch.arange(1, 68)
        expected = 2 * torch.log(torch.tensor(2.0)) * (1 - 0.5**t) * torch.sigmoid(u)
        torch.testing.assert_close(out, expected)

    @unittest.skipUnless(
        torch.cuda.is_available() and importlib.util.find_spec("selective_scan_cuda"),
        "requires CUDA and selective_scan_cuda",
    )
    def test_cuda_scan_matches_reference(self):
        u, delta, z = torch.randn(3, 2, 16, 70)
        a = -torch.rand(16, 4)
        b, c = torch.randn(2, 2, 4, 70)
        d, bias = torch.randn(2, 16)
        values = (u, delta, a, b, c, d, z, bias)
        expected = scan_reference(*values)
        actual = cuda_scan()(*(t.cuda() for t in values), delta_softplus=True)
        torch.testing.assert_close(expected, actual.cpu(), rtol=1e-4, atol=1e-4)


if __name__ == "__main__":
    unittest.main()
