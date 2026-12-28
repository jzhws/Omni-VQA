# Omni-VQA · AAAI 2026 Oral

**[Scaling-up Perceptual Video Quality Assessment](https://doi.org/10.1609/aaai.v40i27.39386)**

Omni-VQA combines SigLIP key frames with SlowFast motion features in a Qwen2-based video language model. Use the Rater for a numerical quality estimate and the Chatter for natural-language feedback.

[Quick start](#quick-start) · [Rater](#rater) · [Chatter](#chatter) · [Training](#training) · [Datasets](#datasets) · [Model zoo](#model-zoo) · [Citation](#citation)

## Release news

The repository includes scoring, question answering, multiple-choice evaluation and supervised fine-tuning. Both [7B checkpoints](#model-zoo) are available on Hugging Face. Training data is pending verification.

## Quick start

Use Linux, Python 3.10 and a BF16-capable CUDA GPU. Run the commands from the repository root.

```bash
git clone https://github.com/jzhws/Omni-VQA.git
cd Omni-VQA
conda create -n omni-vqa python=3.10 -y
conda activate omni-vqa
python -m pip install -e .
python -m llava.eval.infer --help
```

Use a full [Omni-VQA checkpoint](#model-zoo) with its tokenizer. The model loads SlowFast weights from the checkpoint. The package uses standard Transformers 4.44.0.

Start with a short MP4 clip. The loader decodes the entire clip, samples approximately one key frame per second and truncates the motion input to a multiple of four frames. The CLI accepts 4–2,000 frames. Memory use increases with clip length and resolution.

## Rater

```bash
python -m llava.eval.infer --model JZHWS/llava-ov-chat-qwen2-omnivqa_rater --video clip.mp4 --score
```

The final JSON line contains the five label probabilities and a score in [0, 1]. The score is the probability-weighted average of high (1), good (0.75), fair (0.5), poor (0.25) and low (0). Higher is better. This normalized estimate has no calibration to a particular subjective MOS scale.

## Chatter

```bash
python -m llava.eval.infer --model JZHWS/llava-ov-chat-qwen2-omnivqa_chatter --video clip.mp4 \
  --question "Which distortions are visible and when do they occur?"
```

For OmniVQA-FG multiple-choice evaluation, pass a JSON array with one object per question. Each object needs a relative `Video_name`, a `Question`, an ordered `Answer` array of option strings and a `Correct_choice` letter. The evaluator prints one prediction per item and the exact letter accuracy at the end.

```bash
python -m llava.eval.infer --model JZHWS/llava-ov-chat-qwen2-omnivqa_chatter \
  --benchmark data/fg/merged_annotations.json --video-root data/fg/Annotation_videos \
  --max-tokens 8
```

## Training

Install training dependencies and supply an initial Omni-VQA checkpoint, video root, annotation file and output directory. The [training script](scripts/finetune.sh) runs one supervised epoch using DeepSpeed ZeRO-3. It defaults to eight GPUs with one video per device and two gradient accumulation steps. Set `GPUS` to change the device count. Full fine-tuning requires substantially more memory than inference. The example continues training from the published Chatter checkpoint.

```bash
python -m pip install -e '.[train]'
GPUS=8 bash scripts/finetune.sh JZHWS/llava-ov-chat-qwen2-omnivqa_chatter data/videos data/chat.json outputs/chatter
```

Use a JSON array. The historical `image` field holds a video path relative to the video root. Keep both `<image>` markers in order for visual and motion features. A minimal illustrative record follows.

```json
[
  {
    "image": "example.mp4",
    "frames per sec": 1,
    "conversations": [
      {"from": "human", "value": "Video frames: <image>\nMotion features: <image>\nIs the camera steady?"},
      {"from": "gpt", "value": "The camera shakes briefly at the beginning."}
    ]
  }
]
```

## Datasets

| Dataset | Task | Status |
| --- | --- | --- |
| OmniVQA-MOS-20K | Subjective video quality rating | Pending verification |
| OmniVQA-Chat-400K | Video quality instruction tuning | Pending verification |

See [Sections 3 and 4 of the paper](https://arxiv.org/html/2505.22543v1) for the annotation procedures. Dataset download links are pending.

## Model zoo

| Checkpoint | Hugging Face | Task |
| --- | --- | --- |
| Omni-VQA Rater 7B | [JZHWS/llava-ov-chat-qwen2-omnivqa_rater](https://huggingface.co/JZHWS/llava-ov-chat-qwen2-omnivqa_rater) | Quality scoring |
| Omni-VQA Chatter 7B | [JZHWS/llava-ov-chat-qwen2-omnivqa_chatter](https://huggingface.co/JZHWS/llava-ov-chat-qwen2-omnivqa_chatter) | Quality question answering |

Pass a repository ID or a local checkpoint directory to `--model`. On first use, the loader downloads four BF16 safetensors shards and the tokenizer. Allow at least 16 GiB of disk space per model. Each checkpoint includes the vision tower, SlowFast and both projectors.

## Citation

```bibtex
@article{jia2026scaling,
  title={Scaling-up Perceptual Video Quality Assessment},
  author={Jia, Ziheng and Zhang, Zicheng and Zhu, Xiaorong and Li, Chunyi and
          Han, Jinliang and Liu, Xiaohong and Zhai, Guangtao and Min, Xiongkuo},
  journal={Proceedings of the AAAI Conference on Artificial Intelligence},
  volume={40},
  number={27},
  pages={22292--22300},
  year={2026},
  doi={10.1609/aaai.v40i27.39386},
  url={https://ojs.aaai.org/index.php/AAAI/article/view/39386}
}
```

## Acknowledgments

This implementation adapts [LLaVA-NeXT](https://github.com/LLaVA-VL/LLaVA-NeXT) for dual-stream video quality assessment with [PyTorchVideo](https://github.com/facebookresearch/pytorchvideo). See also [VQA²](https://github.com/Q-Future/Visual-Question-Answering-for-Video-Quality-Assessment). The repository code is distributed under the [Apache 2.0 license](LICENSE). Third-party data and weights have their own terms.
