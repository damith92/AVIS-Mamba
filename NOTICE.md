# Acknowledgements and third-party notices

The AViS-Mamba release adapts the research implementation to a two-stream classifier with explicit video-to-audio steering, adaptive contrastive loss and support for the two archived parameter layouts.

| Upstream project | Contribution | Notice |
| --- | --- | --- |
| [VideoMamba](https://github.com/OpenGVLab/VideoMamba) | Video token order, bidirectional mixing, fine-tuning and sparse evaluation conventions | [Apache 2.0](third_party/VideoMamba-LICENSE) |
| [Mamba](https://github.com/state-spaces/mamba) | Selective scan and state-space parameterization | [Apache 2.0](third_party/Mamba-LICENSE) |
| [Vision Mamba](https://github.com/hustvl/Vim) | Vision state-space block design | [Apache 2.0](third_party/Vim-LICENSE) |
| [Audio-Mamba (AuM)](https://github.com/kaistmm/Audio-Mamba-AuM) | Spectrogram patches and middle class token | [BSD 3-Clause](third_party/Audio-Mamba-LICENSE) |

The compact model and mixer implement only the required forward paths, with a PyTorch reference scan and the optional CUDA extension. They replace the experimental dependency on a manually patched Mamba installation. The data pipeline and training loop also draw on the evaluation and augmentation conventions of [VideoMAE](https://github.com/MCG-NJU/VideoMAE).

The architecture diagram is Figure 2 of the AViS-Mamba paper. The two stills appeared in the accompanying poster and illustrate a DVD example. The datasets, pretrained backbones and training archives are distributed separately by their respective providers. The licenses above apply to their respective upstream components.
