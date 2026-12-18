"""Sparse sampling, temporal alignment, and a small real decoding test."""

import random
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torchaudio

from avismamba import data


class DataTests(unittest.TestCase):
    def setUp(self):
        random.seed(7)
        torch.manual_seed(7)

    def test_sparse_sampling(self):
        for segment in range(4):
            expected = list(range(2 * (segment + 1), 640, 10))
            self.assertEqual(data._frame_indices(641, "test", segment), expected)
        self.assertEqual(data._frame_indices(641, "val"), list(range(5, 640, 10)))
        self.assertEqual(data._frame_indices(1, "train"), [0] * 64)
        for i, frame in enumerate(data._frame_indices(641, "train")):
            self.assertTrue(10 * i <= frame <= 10 * (i + 1))
        with self.assertRaises(ValueError):
            data._frame_indices(0, "test")

    def test_manifest_and_twelve_views(self):
        with tempfile.TemporaryDirectory() as folder:
            manifest = Path(folder) / "test.csv"
            manifest.write_text('a/clip.mp4,0\n"b,b/clip.mp4",1\n', encoding="utf8")
            clips = data.ClipDataset(manifest, folder, size=4, audio=False)
        self.assertEqual(len(clips), 24)
        frames = np.broadcast_to(np.arange(8, dtype=np.uint8)[None, None, :, None], (64, 4, 8, 3))
        with (
            patch.object(data, "_video_frames", return_value=(frames, [], 25)) as decode,
            patch.object(data, "_waveform") as audio,
        ):
            for view in range(12):
                video, mel, label, clip_id, view_id = clips[2 * view + 1]
                self.assertEqual((label, clip_id, view_id), (1, "b,b/clip.mp4", view))
                self.assertEqual(decode.call_args.args[-1], view // 3)
                self.assertEqual(mel.count_nonzero(), 0)
                red = video[0, 0, 0, 0] * data.STD[0] + data.MEAN[0]
                self.assertAlmostEqual(red.item(), (view % 3) * 2 / 255, places=6)
            audio.assert_not_called()
        for rows in ([], [("clip.mp4", 2)], [("../clip.mp4", 0)], [("x", 0), ("x", 1)]):
            with self.assertRaises(ValueError):
                data.ClipDataset(rows, ".", 224)

    def test_frame_aligned_audio(self):
        wave = torch.randn(16000)
        # Windows at 0, 0.5 and 1 s are right-padded after clipping.
        mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=16000,
            n_fft=1024,
            win_length=640,
            hop_length=160,
            n_mels=128,
            f_min=50,
            f_max=8000,
        )
        db = torchaudio.transforms.AmplitudeToDB(stype="power")
        reference = []
        for part in (wave[:2560], wave[5440:10560], wave[13440:]):
            padded = torch.nn.functional.pad(part, (0, 5120 - len(part)))
            reference.append(db(mel(padded)).mean(dim=-1))
        expected = torch.stack(reference, dim=1)
        expected = (expected - expected.mean()) / expected.std()
        actual = data._aligned_mel(wave, [0, 10, 20], fps=20)
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

    def test_invalid_audio_is_rejected(self):
        for raw in (b"", np.array([np.nan], dtype="<f4").tobytes()):
            with patch.object(subprocess, "run") as run:
                run.return_value.stdout = raw
                with self.assertRaisesRegex(ValueError, "audio"):
                    data._waveform(Path("clip.mp4"))

    def test_silence_stays_detectable_during_training(self):
        mel = data._aligned_mel(torch.zeros(16000), list(range(64)), 64, train=True)
        self.assertFalse(mel.any())

    @unittest.skipUnless(shutil.which("ffmpeg"), "requires ffmpeg on PATH")
    def test_decode_and_repeated_augmentation(self):
        with tempfile.TemporaryDirectory() as folder:
            av = Path(folder) / "clip.mp4"
            silent = Path(folder) / "no-track.mp4"
            command = ["ffmpeg", "-nostdin", "-v", "error"]
            subprocess.run(
                command
                + [
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc2=size=128x96:rate=24:duration=1",
                    "-f",
                    "lavfi",
                    "-i",
                    "sine=frequency=440:sample_rate=16000:duration=1",
                    "-c:v",
                    "mpeg4",
                    "-c:a",
                    "aac",
                    str(av),
                ],
                check=True,
            )
            subprocess.run(
                command + ["-i", str(av), "-an", "-c:v", "copy", str(silent)], check=True
            )
            clips = data.ClipDataset([(av.name, 0), (silent.name, 1)], folder, 32)
            video, mel, *_ = clips[0]
            self.assertEqual(video.shape, (3, 64, 32, 32))
            self.assertEqual(mel.shape, (128, 64))
            self.assertAlmostEqual(mel.std().item(), 1, places=5)
            self.assertAlmostEqual(mel.mean().item(), 0, places=5)
            with self.assertRaisesRegex(RuntimeError, "audio"):
                clips[1]
            train = data.ClipDataset([(av.name, 0)], folder, 32, split="train", repeats=2)
            video, mel, *_ = train[0]
            self.assertEqual(video.shape, (2, 3, 64, 32, 32))
            torch.testing.assert_close(mel[0], mel[1])


if __name__ == "__main__":
    unittest.main()
