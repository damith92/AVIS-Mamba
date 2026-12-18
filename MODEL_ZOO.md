# Checkpoints and experiment profiles

[Download links](README.md#checkpoints) · [Model settings](avismamba/config.py) · [Checkpoint utility](avismamba/checkpoints.py)

## Which profile should I use?

| Setting | `paper` | `dvd` | `ntu` |
| --- | ---: | ---: | ---: |
| Purpose | Paper reconstruction | DVD archive | NTU-CCTV archive |
| RGB side length | 224 | 256 | 224 |
| Video position tokens | 197 | 257 | 197 |
| Audio position tokens | 33 | 33 | 33 |
| Joint projection rank | 8 | 8 | 8 |
| Separate step-size adapter rank | 4 | 4 | absent |
| Learned routing gates | yes | yes | absent |
| AV-InfoNCE direction weight | learned | learned | fixed at 0.5 |
| Stochastic depth | 0.4 | 0.1 | 0.4 |
| Gradient accumulation | 4 | 8 | 4 |
| Saved epoch, zero-based | — | 35 | 42 |
| Parameter count | 152,871,875 | 157,956,804 | 152,736,003 |
| State tensors | 1,619 | 1,874 | 1,361 |

All profiles use 32 layers per stream, width 576, patch size 16, a 64-frame input, 128 mel bins and a binary classifier on the concatenated descriptors. The steering MLP has 128 hidden units. The visual class token at each depth conditions the corresponding audio mixer.

## Implementation differences

- **Paper reconstruction.** Figure 2 and Eqs. (4)–(7) motivate a bidirectional audio block and a clip-wise controller. The controller reads the normalized visual class token. We share its low-rank factors between the two scan directions and average their outputs, following the AudioMamba convention. The two alignment projections have width 576. These choices are explicit reconstruction assumptions. This profile has no corresponding archive. Its parameter count differs from the paper's reported 158.0M.
- **Archived runs.** The recovered controller reads each audio token together with the visual class token. The conditioned audio path scans forward only. The middle class token can receive information from the preceding 16 patches, while the last 16 cannot influence it. The unused reverse parameters remain in the model for a strict match. The classifier uses a fusion projection and two logits.
- **Class order.** The paper profile represents the scalar violence logit `q` as `[q, 0]`. This keeps class 0 violent and makes cross-entropy equivalent to binary cross-entropy on `q`. The archive profiles retain the original two logits. With `--no-audio`, the paper profile uses a zero descriptor and each archived profile uses its learned missing-audio embedding.

A state dictionary determines the layout but cannot identify every run setting. We use the research source's scale α = 2.0. The NTU-CCTV profile uses a symmetric contrastive objective because its archive contains no learned direction weight. The choice affects training only. Strict loading never adds missing adapters, interpolates positions or ignores unmatched tensors during evaluation.

## Evidence from the saved runs

The supplied training archives include AdamW state. Reconstructing the original optimizer groups gives moments for **557 of 1,874** DVD tensors and **556 of 1,361** NTU-CCTV tensors. In both cases the missing entries are exactly the audio encoder, including the steering projections. The learned missing-audio embedding has optimizer state in both files. Comparing each best checkpoint with its final epoch also shows that every audio encoder tensor stayed unchanged while the visual blocks and missing-audio embedding changed.

This pattern is consistent with the missing-audio path being active. The archives alone cannot establish why it happened or certify audiovisual performance. No replacement audio weights have been fabricated. For new training, the loader reports audio errors and the trainer checks that both the audio patch embedding and steering projections receive gradients.

### Archived prediction files

These are single-run summaries computed from the original saved predictions. All 12 views per clip were present. Averaging their softmax probabilities reproduced every archived predicted class. These values are separate from the five-seed paper results and have not been remeasured on the source videos with this release.

| Dataset | Correct / clips | Accuracy | F1 violent | F1 non-violent | Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| DVD | 444 / 582 | 76.29 | 72.73 | 79.03 | 75.88 |
| NTU-CCTV | 1,056 / 1,187 | 88.96 | 86.78 | 90.53 | 88.65 |

## Integrity checks

The two original archives share a filename. These SHA-256 values identify their contents before model-only export.

| Archive | Bytes | SHA-256 |
| --- | ---: | --- |
| DVD | 1,228,077,814 | `eb6c950d9c6da1d9974a3a2b7b0ea79dd09054e7f51d74ee4514a8817b2158a5` |
| NTU-CCTV | 1,206,701,978 | `92194ec28189796a610e7dc491e93b819eb789a1ebb6c16c02747b18887508f4` |

Pass `--verify-archive` only for an original training archive. A model-only export has a different file hash. The utility uses PyTorch's restricted weights loader, with explicit support for the two archived metadata formats. Only load files from trusted sources.

```bash
python -m avismamba.checkpoints --profile dvd --weights checkpoints/avismamba_dvd.pth \
  --verify-archive --export checkpoints/dvd_model_only.pth
```

The export includes the model tensors alone. It excludes optimizer state, arguments, training paths and scaler metadata. Use the standard strict check without `--verify-archive` on exported files.

## Training settings

The paper profile uses AdamW with β = (0.9, 0.999), weight decay 0.05, 5 warmup epochs, 55 total epochs and cosine decay. The loss is classification cross-entropy plus 0.4 times AV-InfoNCE. A bounded sigmoid keeps the learned audio-to-video weight between 0.05 and 0.95. The contrastive batch consists of the local views in one forward pass.

The base learning rate is 0.0001. The trainer scales it by `batch_size × processes × accumulation × repeats / 256`. At four clips per process with two repeated views, the saved DVD settings used one process and a peak of 0.000025. The NTU-CCTV run used four processes and a peak of 0.00005. The original layer-decay grouping assigns `0.8 ** 33` to the visual patch stem and spatial class and position embeddings. All remaining parameters have scale one.

Training accepts either `--weights` for an exact full model or `--video-init` with optional `--audio-init` for separate backbones. Only backbone initialization resizes position tables. All backbone blocks must be present and compatible. A generic Audio-Mamba checkpoint of another depth or width cannot initialize this model directly. The original audio pretraining file and exact training manifests were unavailable. The release therefore provides a fine-tuning procedure without promising exact reproduction of the five-seed experiment.
