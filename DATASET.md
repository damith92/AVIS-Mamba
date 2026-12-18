# Preparing the clips

AViS-Mamba predicts a single label for an already segmented clip. The paper evaluates DVD and NTU-CCTV. Obtain the source videos and annotations from the dataset providers. This repository does not redistribute videos, annotations or the authors' split manifests.

## 1. Partition by source video

Keep every segment of a source video in one partition. For DVD, convert frame labels into maximal contiguous runs of a single class. For NTU-CCTV, export the annotated fight intervals and contiguous non-fight context. Preserve the soundtrack and its alignment when cutting each interval.

For the audio-valid protocol, require a readable audio stream, a peak above −80 dB and scene-related sound. Review for unrelated music, narration and dubbed material before training. The decoder cannot decide scene relevance. The uncurated protocol uses separate training runs on the complete partitions.

| Dataset | Uncurated train / test | Audio-valid train / test | Violent clips in audio-valid train / test |
| --- | ---: | ---: | ---: |
| DVD | 1,987 / 661 | 1,663 / 582 | 698 / 260 |
| NTU-CCTV | 4,338 / 1,485 | 3,528 / 1,187 | 1,502 / 507 |

Use a separate validation manifest for selecting the best epoch. If you create a validation split from the training set, keep source videos disjoint and report the resulting counts. Matching counts alone does not reconstruct the original split.

## 2. Write the manifests

```text
data/dvd/
├── clips/
│   ├── scene01/event.mp4
│   └── scene02/context.mp4
├── train.csv
├── val.csv
└── test.csv
```

Each headerless UTF-8 CSV row contains a unique relative path under `--root` and an integer label. Quote a path if it contains a comma. **0 means violent and 1 means non-violent** in both archived runs. This order differs from some other benchmarks.

```csv
scene01/event.mp4,0
scene02/context.mp4,1
```

## 3. Check a clip before training

Install the dependencies in the [README](README.md#installation), including FFmpeg. From the repository root run

```bash
python -c "from avismamba.data import ClipDataset; v,a,y,k,_=ClipDataset('data/dvd/train.csv','data/dvd/clips',224,split='val')[0]; print(k,y,v.shape,a.shape,a.std().item())"
```

Expect RGB shape `[3,64,224,224]` for the paper profile, audio shape `[128,64]` and log-mel standard deviation close to one. A standard deviation of zero indicates that the features contain no variation. Replace 224 with 256 when checking the DVD archive profile.

## Sampling and preprocessing

- Draw one RGB frame from each of 64 temporal bins. At test time use four offsets per bin and three crops along the long side after resizing the short side. Normalize RGB using ImageNet statistics.
- Decode mono audio at 16 kHz. Gather a 320 ms window around each sampled timestamp, left-align any clipped window and pad its right edge. Use 128 mel bins from 50 to 8,000 Hz, a 40 ms window and a 10 ms hop. Average the log-power features over each window and standardize per clip.
- Training uses repeated visual augmentation with shared audio, random resized crop, horizontal flip, erasing and visual Mixup or CutMix. The audio pipeline uses random gain, noise, resampling, and time and frequency masks.
- The cleaned loader uses FFmpeg for audio, clip-consistent torchvision RandAugment, quantized resampling ratios and a deterministic validation center crop. These changes affect exact replay of historical training. Test evaluation averages the 12 **probability** vectors for each clip.
- Missing tracks and decode errors raise an exception. Training and audiovisual evaluation reject silent feature tensors. To test the learned missing-audio embedding on an entire evaluation set, pass `--no-audio` explicitly.
