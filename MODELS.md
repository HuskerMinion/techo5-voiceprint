# Models and their licenses

| Model | Use | Code license | Weights license | Training data | Source |
|---|---|---|---|---|---|
| CAM++ en VoxCeleb (iic/speech_campplus_sv_en_voxceleb_16k) | speaker embedding | Apache 2.0 (3D-Speaker) | Apache 2.0 (ModelScope model card, checked 2026-11-22) | VoxCeleb (YouTube audio; annotations CC BY 4.0, research terms, audio rights stay with the owners) | https://modelscope.cn/models/iic/speech_campplus_sv_en_voxceleb_16k |
| CAM++ zh-cn common (iic/speech_campplus_sv_zh-cn_16k-common) | speaker embedding (alternative) | Apache 2.0 | Apache 2.0 (ModelScope model card, checked 2026-11-22) | ~200k-speaker in-house Mandarin set (not public, terms not stated) | https://modelscope.cn/models/iic/speech_campplus_sv_zh-cn_16k-common |
| Score-normalization cohort (cohort-campplus_en.npy) | AS-norm: 1,500 averaged speaker embeddings, made with CAM++ en by tools/eval/make_cohort.py | MIT (VoicePrint) | CC BY 4.0 (LibriSpeech) and CC0 (Common Voice) for the clips it was made from | 1,000 LibriSpeech train speakers, 500 Common Voice speakers; no audio kept | https://www.openslr.org/12, https://commonvoice.mozilla.org |

Both files are in the repository (`models/`) and inside the image, so nothing is downloaded at run time.
