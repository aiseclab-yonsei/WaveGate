# WaveGate

Official code for **WaveGate: Frozen-Expert Fusion for Unified Physical-Digital Face
Attack Detection** (WACV 2027).

Gyeongmin Lee, Gwiok Lee, Junseok Ko, SeoungHee Lee, Taekyoung Kwon (Yonsei University)

WaveGate detects physical spoofs and digital forgeries with one model. It fuses two
frozen experts, a wavelet-enhanced DINOv2 encoder and an NPR residual encoder, through
a gated head with 2.0 M trainable parameters.

## Results

Six-dataset benchmark, 79,620 test samples, mean of three seeds:

| model | Macro AUC | Macro ACER |
|---|---|---|
| WaveGate (v2-FT) | 0.9156 | 0.2012 |
| WaveGate (v3-LoRA) | 0.9262 | 0.2263 |

## Setup

```bash
pip install -r requirements.txt
mkdir -p data/manifests
gunzip -c manifests/public_proxy_full.csv.gz > data/manifests/public_proxy_full.csv
md5sum data/manifests/public_proxy_full.csv  # 9248868191c80d1d998c57c5d3b69309
```

The manifest holds file lists, labels and splits only. Request the data from the
dataset owners and place it under `data/raw/` (see [DATASETS.md](DATASETS.md)). Then
extract the video frames and run the face crop:

```bash
# Writes frames to data/raw/<dataset>/_frames and leaves the paper manifest untouched.
python src/preprocessing/build_manifest.py --config configs/experiment_wavedino.yaml \
    dataset.manifest_dir=data/extract

python src/preprocessing/preprocess_from_manifest.py --config configs/experiment_wavedino.yaml \
    --manifest data/manifests/public_proxy_full.csv
```

## Training and evaluation

WaveGate (v2-FT): train the two experts, then the gated head.

```bash
python src/training/train.py --config configs/experiment_wavedino.yaml
python src/training/train.py --config configs/experiment_npr.yaml
python src/training/train.py --config configs/experiment_wavedino_npr_gated_balanced.yaml

python src/evaluation/evaluate.py \
    --config configs/experiment_wavedino_npr_gated_balanced.yaml \
    --checkpoint outputs/checkpoints/wavedino_npr_gated_balanced/best_auc.pt
```

WaveGate (v3-LoRA): get the DINOv3 weights from Meta, set `DINOV3_WEIGHTS` to their
path, and reuse the NPR expert trained above.

```bash
python experiments_dinov3/train_dinov3_expert.py \
    --config experiments_dinov3/configs/experiment_dinov3_wavelet_lora_aug.yaml
python experiments_dinov3/train_dinov3.py \
    --config experiments_dinov3/configs/experiment_dinov3_npr_gated_lora_aug.yaml
```

For v3-FT, use `experiment_dinov3_wavelet_finetune.yaml` and
`experiment_dinov3_npr_gated.yaml`. The lightweight Freq-MVS Hybrid is
`configs/experiment_freq_mvs.yaml`.

## Citation

```bibtex
@inproceedings{lee2027wavegate,
  title     = {WaveGate: Frozen-Expert Fusion for Unified Physical-Digital Face Attack Detection},
  author    = {Lee, Gyeongmin and Lee, Gwiok and Ko, Junseok and Lee, SeoungHee and Kwon, Taekyoung},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  year      = {2027}
}
```

## License

MIT (see [LICENSE](LICENSE)). The NPR module is adapted from
[Tan et al., CVPR 2024](https://github.com/chuangchuangtan/NPR-DeepfakeDetection).
Datasets and the DINOv2 / DINOv3 weights keep their own licences.

## Acknowledgments

Supported by KIPoT, funded by the Korean National Police Agency (RS-2026-25541010),
and by IITP, funded by the Korea government (MSIT) (RS-2026-25507326).

## Contact

rush2world@yonsei.ac.kr, taekyoung@yonsei.ac.kr
