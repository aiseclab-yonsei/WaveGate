# Datasets

**No face images are redistributed in this repository.** `manifests/` holds file
lists, labels and split assignments only. Every dataset below is released by its
own authors under its own licence, and all of them require a request, a signed
agreement, or both. Obtain each one from its official source before running
anything.

Links verified 2026-12-20.

## Training and evaluation — the six-dataset benchmark

| dataset | reference | official source | access |
|---|---|---|---|
| CASIA-SURF | Zhang et al., *A dataset and benchmark for large-scale multi-modal face anti-spoofing*, CVPR 2019 | https://sites.google.com/qq.com/face-anti-spoofing/welcome/challengecvpr2019 | challenge site |
| Celeb-DF v2 | Li et al., *Celeb-DF: A large-scale challenging dataset for DeepFake forensics*, CVPR 2020 | https://github.com/yuezunli/celeb-deepfakeforensics | request form; link e-mailed on acceptance |
| FaceForensics++ | Rössler et al., *FaceForensics++: Learning to detect manipulated facial images*, ICCV 2019 | https://github.com/ondyari/FaceForensics | Google form; download script e-mailed on acceptance |
| MSU-MFSD | Wen et al., *Face spoof detection with image distortion analysis*, IEEE TIFS 10(4), 2015 | http://www.cse.msu.edu/rgroups/biometrics/Publications/Databases/MSUMobileFaceSpoofing/index.htm | request from MSU PRIP |
| Replay-Attack | Chingovska et al., *On the effectiveness of local binary patterns in face anti-spoofing*, BIOSIG 2012 | https://www.idiap.ch/dataset/replayattack | Idiap end-user licence agreement |
| UniAttackData+ (preview) | Ma et al., *UniAttackData+: Unified physical-digital attack detection+ challenge*, ICCV Workshops 2025 | https://sites.google.com/view/face-anti-spoofing-challenge/dataset-download/uniattackdata-iccv2025 | challenge download page |

Project pages, if the repository link is down: Celeb-DF v2 —
https://cse.buffalo.edu/~siweilyu/celeb-deepfakeforensics.html · FaceForensics++ —
https://niessnerlab.org/projects/roessler2019faceforensicspp.html

## Transfer studies

OULU-NPU and Deepfake-Eval-2024 are held out: no sample from them influences
weights or thresholds in the strict zero-shot evaluations. DiFF is different: in the
extended study it is a seventh **training** set for the fusion head, and only the
frozen encoders never see it.

| dataset | reference | used for | official source |
|---|---|---|---|
| OULU-NPU | Boulkenafet et al., *OULU-NPU: A mobile face presentation attack database with real-world variations*, FG 2017 | physical-spoof transfer, 4 protocols / 14 cells | https://sites.google.com/site/oulunpudatabase |
| DiFF | Cheng et al., *Diffusion facial forgery detection*, ACM MM 2024 | digital-forgery transfer, as the seventh training set of the extended study | https://github.com/xaCheng1996/DiFF |
| Deepfake-Eval-2024 | Chandra et al., *Deepfake-Eval-2024: A multi-modal in-the-wild benchmark of deepfakes circulated in 2024*, CVPR Workshops 2026 | in-the-wild transfer | https://github.com/nuriachandra/Deepfake-Eval-2024 |

Deepfake-Eval-2024 is gated through Hugging Face: access is granted to people
verifiably at a research institution or doing deepfake-detection work, who accept
a terms-of-use agreement and supply an institutional e-mail plus evidence of
related work. The authors state they intend to keep that gate until May 2027.

## After you have the data

Place each dataset under `data/raw/` with these folder names, which the manifest expects:

| dataset | folder |
|---|---|
| CASIA-SURF | `data/raw/casia_surf` |
| Celeb-DF v2 | `data/raw/celeb_df` |
| FaceForensics++ | `data/raw/faceforensics_plus_plus` |
| MSU-MFSD | `data/raw/msu_mfsd` |
| Replay-Attack | `data/raw/replay_attack` |
| UniAttackData+ | `data/raw/uniattackdata_plus_plus` |

Then follow the Setup steps in [README.md](README.md).

## Licence

Each dataset keeps its own licence. Do not redistribute images, crops or frames.
