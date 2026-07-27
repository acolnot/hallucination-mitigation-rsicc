# Hallucination Mitigation for Change Captioning in Remote Sensing

This project implements a Large Vision-Language Model (LVLM) pipeline for Remote Sensing Change Captioning. It features a custom [**MARINE**](https://github.com/Linxi-ZHAO/MARINE) framework designed to mitigate object hallucinations at inference time.

## Overview

Remote Sensing Image Change Captioning (RSICC) requires models to compare bi-temporal satellite image pairs ($t_1$ and $t_2$) and generate accurate natural language descriptions detailing spatial and structural alterations (e.g., *"New residential structures were built on former agricultural land"*).

While general-domain LVLMs demonstrate remarkable generative capabilities, they struggle with spatial domain shifts, high background clutter, and fine-grained visual details inherent to satellite data. As a result, they frequently suffer from **object hallucination** : generating plausible-sounding descriptions of changes that are absent in the actual visual evidence.

To address this challenge, our repository provides:
1. **Bi-Temporal Visual Fusion:** Encoder modules configured to digest image pairs ($t_1, t_2$) using different domain-adapted CLIP backbones (Standard ViT-L-14, RemoteCLIP, SkyCLIP, GeoRSCLIP) fused via feature concatenation or difference operations.
2. **Inference-Time Guidance (MARINE):** An adapted implementation of Image-Grounded Guidance that extracts visual object tags (via detector ensembles) and steers the Language Model's decoding logits at inference time without requiring re-training.
3. **Comprehensive Hallucination Benchmarking:** An automated evaluation engine tracking both standard text-quality metrics (BLEU, ROUGE-L, CIDEr, METEOR) and specialized object hallucination metrics (CHAIR, POPE, AMBER).

## Project Structure

```text
project-2-team-1/
├── data/               # Dataset, tag caches and checkpoints
│   ├── checkpoints/            # Saved projector weights (.pt)
|   ├── plots/                  # Plots of evaluation with metrics
│   ├── tags/                   # Pre-computed tags for MARINE
│   ├── test/                   # Test split image pairs
│   ├── train/                  # Training split image pairs
│   ├── val/                    # Validation split image pairs
│   └── SECOND-CC-AUG.json      # Caption annotations
│   └── merged-SECOND-CC.json   # Consensus-summarized reference captions
├── src/                # Core codebase
│   ├── utils/             # Metric calculations, tags parsers, merges captions computation
│   ├── data_loader.py     # Dataset loading and processing
│   ├── inference.py       # Custom generation loop for MARINE guidance logic
│   ├── main.py            # Entry point for training and testing
│   ├── model.py           # LVLM architecture definition
│   └── train.py           # Training logic
├── test/               # Unit tests and local sanity checks
├── README.md           # Project documentation
├── report.pdf          # Final report detailing methodology, setup and findings
└── pyproject.toml / uv.lock    # Environment & dependency definitions
```

## Installation

Ensure you have [uv](https://docs.astral.sh/uv/) installed on your system. Then, simply run the following commands to set up and activate the environment:
```bash
# Clone the repository
git clone https://git.tu-berlin.de/rsim/dl4eo-2026-summer/hallucination-mitigation-for-change-captioning-in-remote-sensing/project-2-team-1
cd project-2-team-1
# Automatically create and activate the virtual environment and install all dependencies
uv sync
source .venv/bin/activate
```

## Data Preparation

Create a  ```checkpoint``` folder, download the [Second-CC dataset](https://github.com/ChangeCapsInRS/SecondCC) and place it in the project root to match the following structure:

```
project-2-team-1/data/
├── checkpoints/
├── tags/
├── test/
├── train/
├── val/
├── SECOND-CC-AUG.json
└── merged-SECOND-CC.json
```

To reproduce the merged captions file locally run : 

````
uv run python /src/utils/precompute_merged_captions.py
````

## Usage

The core CLI engine is driven by `src/main.py`. To discover all custom possibilities run :
```
uv run python src/main.py --help
```
#### Complete CLI Argument Reference

| Parameter | Type | Default | Choices / Format | Description |
| --- | --- | --- | --- | --- |
| **`--mode`** | `str` | `"train"` | `train`, `test` | Execution run mode for the pipeline. |
| **`--fusion_type`** | `str` | `"concat"` | `concat`, `diff` | Late fusion strategy for bi-temporal visual embeddings. |
| **`--vision_type`** | `str` | `"RemoteCLIP"` | `RemoteCLIP`, `SkyCLIP`, `GeoRSCLIP`, `standard` | Vision encoder backbone architecture. |
| **`--llm_model`** | `str` | `"qwen2.5-7B"` | `qwen2.5-7B`, `vicuna-7b`, `mistral-7b`, `llama2-7b` | Large Language Model used for text generation. |
| **`--caption_method`** | `str` | `"merge"` | `one`, `two`, `three`, `four`, `five`, `random`, `merge`, `all` | Strategy for selecting the ground-truth caption annotation. |
| **`--merge_captions_path`** | `str` | `"data/merged-SECOND-CC.json"` | File path | Path to pre-processed merged captions JSON file (used when `--caption_method merge`). |
| **`--prompt`** | `str` | `"Describe the changes between the first image and the second image."` | Text string | Task instruction prompt fed to the LLM. |
| **`--batch_size`** | `int` | `1` | Integer | Batch size for training and evaluation data loaders. |
| **`--epochs`** | `int` | `5` | Integer | Total training epochs. |
| **`--lr`** | `float` | `1e-4` | Float | Base learning rate for optimization. |
| **`--marine`** | `flag` | `False` | Boolean flag | Activates logit-level contrastive guidance (Image-Grounded Guidance) during inference. |
| **`--guidance_strength`** | `float` | `0.7` | Float | Scaling multiplier factor ($\gamma$) for MARINE logit guidance. |
| **`--tags_cache`** | `str` | `"report_rule.json"` | Filename / Path | Filename of pre-computed object detection tags JSON cache to load for MARINE. |
| **`--checkpoint`** | `str` | *None* | File path | Path to saved model weights (`.pt`) for evaluation mode. |
| **`--report_output`** | `str` | `"report"` | Filename / Path | Output file path to write generated captions and evaluation results. |

### 1. Training

To train the pipeline with custom backbones and parameters :
```
uv run python src/main.py \
    --mode train \
    --fusion_type concat \
    --vision_type  standard \
    --llm_model qwen2.5-7B \
    --caption_method merge \
    --merge_captions_path /data/dl4eo_p2g1/data/merged-SECOND-CC.json \
    --prompt "Given these 2 satellite images, describe in one sentence the geographical changes that occurred :" \
    --batch_size 16 \
    --epochs 5 \
    --lr 1e-4
```

### 2. Extracting tags

To compute the tags list for each sample in the dataset before running MARINE at inference time. It uses the precomputed tags list for each detector and aggregates them depending on the strategy.

````
uv run src/utils/prepare_tags.py \
    --strategy llm/rule \
    --output_name report_llm/rule
````

### 3. Testing

```
uv run python src/main.py \
    --mode test \
    --checkpoint  "data/checkpoints/merge_standard_concat_qwen2.5-7B/best_projector.pt" \
    --llm_model "qwen2.5-7B" \
    --vision_type "standard" \
    --fusion_type "concat" \
    --tags_cache "unified_yolo_prompts.json" \
    --marine \
    --guidance_strength 0.7 \
    --prompt "Given these 2 satellite images, describe in one sentence the geographical changes that occurred :"
```

## Metrics

The pipeline computes a comprehensive suite of metrics:

* **Caption Quality:** BLEU-4, ROUGE-L, CIDEr, METEOR.
* **Hallucination (Generative):** CHAIR (Caption Hallucination Assessment) and AMBER.
* **Hallucination (Discriminative):** POPE (Polling-based Object Probing Evaluation).


## References

We have made use of the following repositories 
- [Second-CC dataset](https://github.com/ChangeCapsInRS/SecondCC)
- [Image Grounded Guidance](https://github.com/Linxi-ZHAO/MARINE)