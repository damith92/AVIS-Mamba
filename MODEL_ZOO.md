# Checkpoints and experiment profiles

[Download links](README.md#checkpoints) · [Model settings](avismamba/config.py) · [Checkpoint utility](avismamba/checkpoints.py)

## Choosing a profile

Use `--profile dvd` with the DVD checkpoint and `--profile ntu` with the NTU-CCTV checkpoint. For a new training run, use `--profile paper` and keep that profile when evaluating the saved weights.

The [evaluation examples](README.md#evaluation) cover individual clips and complete test splits. The evaluator uses class 0 for violent clips and class 1 for non-violent clips.

## Saved predictions

These single-run scores were calculated from the saved prediction files. Each clip contributes one prediction, obtained by averaging the softmax probabilities from four temporal segments and three spatial crops.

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

The base learning rate is 0.0001. The trainer scales it by `batch_size × processes × accumulation × repeats / 256`. The visual patch stem, class token and spatial position embeddings use a learning rate multiplier of `0.8 ** 33`. The remaining parameters use a multiplier of one.

Use `--weights` to initialize the full model, or `--video-init` and optionally `--audio-init` to initialize the backbones separately. The loader checks all backbone blocks and resizes position tables during backbone initialization. See the [training example](README.md#training) for the complete command.
