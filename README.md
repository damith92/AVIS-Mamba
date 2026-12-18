<div align="center">

# AViS-Mamba

### Adaptive Visual Steering of Audio State-Space Dynamics for Violence Detection

**Damith Chamalke Senadeera · Dimitrios Kollias · Gregory Slabaugh**<br>
Queen Mary University of London · Digital Environment Research Institute

**[WACV 2027 · Oral](https://wacv.thecvf.com/Conferences/2027/Orals)**

[Paper](https://arxiv.org/abs/2604.03329) · [Checkpoints](#checkpoints) · [Data preparation](DATASET.md) · [Evaluation](#evaluation) · [Training](#training) · [Citation](#citation)

</div>

AViS-Mamba classifies short video clips as violent or non-violent. At each of 32 layers, the visual class token helps control how the audio encoder processes sound over time. A learned gate sets the strength of the update. Adaptive AV-InfoNCE learns how much weight to give each direction of audio–video alignment.

![AViS-Mamba architecture with a VideoMamba encoder steering the AudioMamba state-space projections, feature fusion and adaptive contrastive training](assets/architecture.png)

**Figure 2 from the paper.** The video stream supplies a context vector at each depth. Separate low-rank updates modulate the audio selective parameters and step size. The two final class tokens are concatenated for classification.

## Results

The paper reports the following percentages on the **audio-valid** partitions. Each entry is the mean ± sample standard deviation over five seeds.

| Dataset | Accuracy | F1 violent | F1 non-violent | Macro F1 |
| --- | ---: | ---: | ---: | ---: |
| NTU-CCTV | **88.59 ± 0.23** | 86.23 ± 0.33 | 90.26 ± 0.17 | **88.25 ± 0.25** |
| DVD | **75.74 ± 0.33** | 72.76 ± 0.11 | 78.12 ± 0.52 | **75.44 ± 0.27** |

### When the action is hard to see

<p align="center">
  <img src="assets/dvd-frame-1.jpg" width="49%" alt="People in yellow vests partly block a smoky square." />
  <img src="assets/dvd-frame-2.jpg" width="49%" alt="The crowd gathers behind barriers later in the same DVD clip." />
</p>

Two frames from the DVD example in the WACV poster. The crowd obscures the action. In the paper's qualitative analysis, explosive sounds helped the audiovisual model correctly classify the clip as violent after the video-only baseline predicted non-violent.

## Checkpoints

Download the file for your dataset and save it under the indicated name. The two original archives both use the filename `checkpoint-best.pth`.

| Dataset | Profile | RGB input | Google Drive | Local path |
| --- | --- | --- | --- | --- |
| DVD | `dvd` | 64 × 256 × 256 | [DVD weights][dvd-drive] | `checkpoints/avismamba_dvd.pth` |
| NTU-CCTV | `ntu` | 64 × 224 × 224 | [NTU-CCTV weights][ntu-drive] | `checkpoints/avismamba_ntu.pth` |

[dvd-drive]: https://drive.google.com/file/d/1PfTNAoJs9vyYoYxGybPCTmXitp2U-kaT/view
[ntu-drive]: https://drive.google.com/file/d/1PfTNAoJs9vyYoYxGybPCTmXitp2U-kaT/view

> [!IMPORTANT]
> These archived runs load strictly with the indicated profiles. Neither archive has optimizer updates for the audio encoder, and the NTU-CCTV archive lacks learned routing gates, the step-size adapter and the adaptive loss weight. Treat them as compatibility checkpoints. The five-seed results above come from the paper. See [checkpoint evidence, hashes and limitations](MODEL_ZOO.md) before comparing scores.

## Installation

Use Python 3.10–3.12 with matching versions of PyTorch, torchvision and torchaudio. Install the `ffmpeg` executable on your PATH. Run the commands below from the repository root.

```bash
git clone https://github.com/damith92/AVIS-Mamba.git
cd AVIS-Mamba
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0
python -m pip install -r requirements.txt
ffmpeg -version
```

For GPU execution use Linux or WSL2 with a compatible NVIDIA driver, CUDA toolkit and [PyTorch build](https://pytorch.org/get-started/locally/). Install the [Mamba selective scan](https://pypi.org/project/mamba-ssm/2.2.4/) after PyTorch. The bidirectional logic and steering adapters live in this repository.

```bash
python -m pip install packaging ninja wheel setuptools
python -m pip install mamba-ssm==2.2.4 --no-build-isolation
python -c "from avismamba.mixer import cuda_scan; print(cuda_scan())"
```

CPU checks use a PyTorch reference scan. They require no CUDA extensions, datasets or downloaded weights. Full-length CPU inference is slow. The CUDA comparison test runs when the GPU and scan extension are available.

```bash
python -m unittest discover -s tests -v
```

## Evaluation

Check the model layouts on CPU before running inference. These commands accept the original archives or model-only exports.

```bash
python -m avismamba.checkpoints --profile dvd --weights checkpoints/avismamba_dvd.pth
python -m avismamba.checkpoints --profile ntu --weights checkpoints/avismamba_ntu.pth
```

### One clip

```bash
python evaluate.py --profile dvd --weights checkpoints/avismamba_dvd.pth \
  --clip path/to/clip.mp4
```

The prediction reports both class probabilities. **Class 0 is violent. Class 1 is non-violent.** The default uses the soundtrack. Add `--no-audio` to test the learned missing-audio embedding. This is a diagnostic for the archived runs. It does not establish which path produced historical predictions.

### A test split

Prepare headerless manifests as described in [DATASET.md](DATASET.md). The evaluator averages softmax probabilities across four temporal segments and three spatial crops per clip. It reports accuracy, both class F1 scores and macro F1.

```bash
python evaluate.py --profile dvd --weights checkpoints/avismamba_dvd.pth \
  --root data/dvd/clips --manifest data/dvd/test.csv --output runs/dvd.csv

python evaluate.py --profile ntu --weights checkpoints/avismamba_ntu.pth \
  --root data/ntu/clips --manifest data/ntu/test.csv --output runs/ntu.csv
```

Use `--precision fp32` on GPUs without BF16 support, or `--device cpu --precision fp32` for the reference implementation. For gated profiles, `--force-gate 0`, `0.5` or `1` holds the routing gates fixed while keeping the audio stream active.

## Training

Use the `paper` profile for a reconstruction of the 224-pixel architecture in Figure 2 and the paper's equations. It uses clip-wise visual conditioning and bidirectional audio scans. The archived profiles preserve the recovered token-wise, forward-only audio path. See [implementation differences](MODEL_ZOO.md#implementation-differences) before choosing a profile.

Start with the [64-frame Kinetics-400 VideoMamba-Middle backbone](https://huggingface.co/OpenGVLab/VideoMamba/blob/main/videomamba_m16_k400_mask_ft_f64_res224.pth). The paper also describes audio pretraining. A matching 32-layer, 576-dimensional initializer is required for that setting and is not included here. Pass it with `--audio-init` if available. The command below initializes the audio encoder from scratch.

```bash
python train.py --profile paper \
  --root data/dvd/clips --train data/dvd/train.csv --val data/dvd/val.csv \
  --video-init checkpoints/videomamba_m16_k400_mask_ft_f64_res224.pth \
  --output runs/dvd-paper
```

For NTU-CCTV, change the three dataset paths and output directory. For distributed training, replace `python train.py` with `torchrun --standalone --nproc-per-node=4 train.py`. Training checks the audio and steering gradients before the first update. The best validation and latest weights are saved as `best.pth` and `latest.pth`. Evaluate those files using the same profile that trained them.

See [training details and differences from the archived runs](MODEL_ZOO.md#training-settings). The implementation is organized around [profiles](avismamba/config.py), [the two encoders](avismamba/model.py), [steering and selective scans](avismamba/mixer.py), [data loading](avismamba/data.py) and [checkpoint utilities](avismamba/checkpoints.py).

## Citation

```bibtex
@inproceedings{senadeera2027avismamba,
  title     = {{AViS-Mamba}: Adaptive Visual Steering of Audio State-Space Dynamics for Violence Detection},
  author    = {Senadeera, Damith Chamalke and Kollias, Dimitrios and Slabaugh, Gregory},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  year      = {2027}
}
```

## Acknowledgements

We build on [VideoMamba](https://github.com/OpenGVLab/VideoMamba), [Audio-Mamba](https://github.com/kaistmm/Audio-Mamba-AuM), [Vision Mamba](https://github.com/hustvl/Vim) and [Mamba](https://github.com/state-spaces/mamba). See [third-party notices](NOTICE.md).

This code supports research on clip-level classification. A prediction can be wrong, especially when audio is missing, dubbed or unrelated to a scene. Review the original context before drawing conclusions about an event.
