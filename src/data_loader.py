import json
import torch
import random
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from transformers import AutoProcessor, AutoTokenizer, pipeline

from utils.sem_change import SecondCCGTBuilder


def precompute_merge_captions(json_path, output_path, model_id="Qwen/Qwen2.5-1.5B-Instruct", limit=None):
    """
    Pre-computes summarized captions for all samples using a LLM.
    Run this once before training to generate merge_captions.json.

    Args:
        json_path: Path to the SECOND-CC-AUG.json file.
        output_path: Path to save the resulting JSON (e.g., 'merge_captions.json').
        model_id: HuggingFace model ID to use for summarization.
        limit: Optional integer to limit the number of samples processed (for testing).
    """
    with open(json_path) as f:
        full_data = json.load(f)

    summarizer = pipeline(
        "text-generation",
        model=model_id,
        device_map="auto",
        max_new_tokens=35,
    )

    results = {}
    all_samples = full_data.get("images", [])
    if limit is not None:
        all_samples = all_samples[:limit]
        print(f"  (limited to {limit} samples for testing)")

    print(f"Pre-computing merge captions for {len(all_samples)} samples...")

    for i, sample in enumerate(all_samples):
        numbered = "\n".join(
            f"{i+1}. {s['raw'].strip()}" for i, s in enumerate(sample["sentences"])
        )
        prompt = (
            "You are given several descriptions of changes observed between two satellite images. "
            "Write a single, concise sentence (maximum 15 words) that summarizes all changes mentioned.\n\n"
            f"Descriptions:\n{numbered}\n\nSummary:"
        )
        output = summarizer(prompt, do_sample=False, temperature=None, top_p=None)[0]["generated_text"]
        caption = output.split("Summary:")[-1].strip().split("\n")[0].strip()
        results[sample["filename"]] = caption

        if (i + 1) % 100 == 0:
            print(f"  Processed {i + 1}/{len(all_samples)} samples...")

    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"Saved {len(results)} captions to {output_path}")


class SecondCCDataset(Dataset):
    """
    Dataset for Remote Sensing Change Captioning.
    Links two satellite images (Time 1 and Time 2) to a change description.

    Each item now includes `gt_changes` — a dict {(object, change_type): bool}
    derived from the SECOND semantic label maps.  This is consumed directly by
    Metrics.compute_pope() with no extra wiring in the training loop.
    """

    def __init__(
        self,
        json_path,
        data_root,
        split,
        llm_model,
        llm_prompt,
        tags_cache_name="report_llm",
        caption_method="none",
        max_length=350,
        merge_captions_path=None,
        pope_threshold=0.005,
    ):
        """
        Args:
            json_path:            Path to the SECOND-CC-AUG.json file.
            data_root:            Path to the 'data' directory.
            llm_model:            String identifying the LLM (selects tokenizer).
            split:                'train', 'val', or 'test'.
            max_length:           Maximum token length for the LLM.
            caption_method:       Caption selection strategy:
                                  'random' | 'one'…'five' | 'all' | 'merge'.
            merge_captions_path:  Path to pre-computed merge captions JSON
                                  (required when caption_method='merge').
            llm_prompt:           Prompt prepended to the caption for the LLM.
            tags_cache_name:      Filename of the visual guidance tags cache.
            pope_threshold:       Pixel-fraction threshold for POPE gt_changes.
                                  0.005 = a class must cover ≥ 0.5 % of the
                                  image to count as "present".
        """
        self.data_root = Path(data_root) / split
        self.max_length = max_length
        self.caption_method = caption_method
        self.llm_prompt = llm_prompt
        self.split = split
        

        # ── 1. LLM tokenizer ────────────────────────────────────────────────
        llm_registry = {
            "qwen2.5-7B": "Qwen/Qwen2.5-7B",
            "vicuna-7b":  "lmsys/vicuna-7b-v1.5",
            "mistral-7b": "mistralai/Mistral-7B-v0.1",
            "llama2-7b":  "meta-llama/Llama-2-7b-hf",
        }
        if llm_model not in llm_registry:
            raise ValueError(f"LLM {llm_model} not in registry. Use: {list(llm_registry.keys())}")

        tokenizer_id = llm_registry[llm_model]
        print(f"Loading processor and tokenizer for: {llm_model} ({split})")

        self.vision_processor = AutoProcessor.from_pretrained("openai/clip-vit-large-patch14")
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_id, trust_remote_code=True)
        self.eos_id = self.tokenizer.eos_token_id

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # ── 2. Merge captions ────────────────────────────────────────────────
        if caption_method == "merge":
            if merge_captions_path is None:
                raise ValueError(
                    "caption_method='merge' requires a pre-computed captions file. "
                    "Please provide 'merge_captions_path', or run precompute_merge_captions() first."
                )
            with open(merge_captions_path) as f:
                self.merge_captions = json.load(f)
            print(f"Loaded pre-computed merge captions from: {merge_captions_path}")
        else:
            self.merge_captions = None

        # ── 3. MARINE visual guidance tags ───────────────────────────────────
        project_root = Path(json_path).resolve().parent.parent
        tags_json_path = project_root / "data" / "tags" / tags_cache_name
        if tags_json_path is not None and tags_json_path.exists():
            print(f"[{split.upper()}] Loading visual guidance tags cache: {tags_json_path}")
            with open(tags_json_path, "r") as f:
                self.tag_cache = json.load(f)
        else:
            print(f"WARNING: Guidance cache missing.")
            self.tag_cache = {}

        # ── 4. POPE gt_changes builder ───────────────────────────────────────
        # Shares data_root with this Dataset; reads from data_root/split/label/A|B/
        self.gt_builder = SecondCCGTBuilder(
            data_root=Path(data_root),
            threshold=pope_threshold,
        )
        # Pre-build gt_changes for every image in this split once at init time.
        # This avoids per-item disk I/O during training and costs ~1-2 s per split.
        self._gt_map = self.gt_builder.precompute_split(split)

        # ── 5. Parse JSON and filter to this split ───────────────────────────
        with open(json_path, "r") as f:
            full_data = json.load(f)

        all_entries = full_data.get("images", [])
        self.samples = [s for s in all_entries if s.get("split") == split]

        if not self.samples:
            print(f"No samples found for split '{split}'")
        else:
            print(f"Loaded {len(self.samples)} samples for {split} split.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        # ── Image paths ──────────────────────────────────────────────────────
        img_name = sample["filename"]
        path_a = self.data_root / "rgb" / "A" / img_name
        path_b = self.data_root / "rgb" / "B" / img_name

        img_a = Image.open(path_a).convert("RGB")
        img_b = Image.open(path_b).convert("RGB")

        vis_inputs = self.vision_processor(images=[img_a, img_b], return_tensors="pt")

        # ── Caption selection ────────────────────────────────────────────────
        sentences = sample["sentences"]
        index_map = {"one": 0, "two": 1, "three": 2, "four": 3, "five": 4}

        if self.caption_method in index_map:
            target_idx = index_map[self.caption_method]
            caption = sentences[min(target_idx, len(sentences) - 1)]["raw"]

        elif self.caption_method == "random":
            caption = sentences[random.randint(0, len(sentences) - 1)]["raw"]

        elif self.caption_method == "all":
            clean = []
            for s in sentences:
                cap = s["raw"].strip()
                if not cap.endswith((".", "!", "?")):
                    cap += "."
                clean.append(cap)
            caption = " ".join(clean)

        elif self.caption_method == "merge":
            caption = self.merge_captions.get(img_name)
            if caption is None:
                raise KeyError(
                    f"No pre-computed merge caption found for '{img_name}'. "
                    "Re-run precompute_merge_captions() to regenerate the file."
                )
        elif self.caption_method == "none":
            caption = ""
        else:
            valid = list(index_map.keys()) + ["random", "all", "merge"]
            raise ValueError(f"Unknown caption_method: '{self.caption_method}'. Use: {valid}")

        # ── Tokenisation ─────────────────────────────────────────────────────
        
        system_msg = "You are an expert satellite imagery analyst. Be concise and factual."

        prompt_prefix = (
            f"<|im_start|>system\n{system_msg}<|im_end|>\n"
            f"<|im_start|>user\n{self.llm_prompt}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )

        prompt_ids = self.tokenizer(prompt_prefix, add_special_tokens=False)["input_ids"]
        caption_ids = self.tokenizer(caption, add_special_tokens=False)["input_ids"]
        eos_id = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        if caption_ids and caption_ids[-1] != self.eos_id:
            caption_ids.append(self.eos_id)
        else:
            caption_ids = [self.eos_id]
            
        input_ids = prompt_ids + caption_ids

        if len(input_ids) > self.max_length:
            input_ids = input_ids[:self.max_length]
        
        attention_mask = [1] * len(input_ids)

        # Pad to max_length
        pad_len = self.max_length - len(input_ids)
        input_ids = input_ids + [self.tokenizer.pad_token_id] * pad_len
        attention_mask = attention_mask + [0] * pad_len

        labels = [-100] * len(prompt_ids) + caption_ids
        labels = labels[:self.max_length]
        labels = labels + [-100] * (self.max_length - len(labels))

        # ── MARINE guided prompt ─────────────────────────────────────────────
        if img_name in self.tag_cache:
            tags_str = self.tag_cache[img_name] if isinstance(self.tag_cache[img_name], str) else ", ".join(self.tag_cache[img_name].get("A", []))
        else:
            tags_str = "no features detected"
            
        guided_prompt_str = (f"Focusing strictly on the visual changes related to these objects: [{tags_str}]. {self.llm_prompt}")

        base_inference_prompt = (
            f"<|im_start|>system\n{system_msg}<|im_end|>\n"
            f"<|im_start|>user\n{self.llm_prompt}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
        guided_inference_prompt = (
            f"<|im_start|>system\n{system_msg}<|im_end|>\n"
            f"<|im_start|>user\n{guided_prompt_str}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )

        input_ids_base = self.tokenizer(
            base_inference_prompt,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )["input_ids"].squeeze(0)

        input_ids_guided = self.tokenizer(
            guided_inference_prompt,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )["input_ids"].squeeze(0)

        # ── POPE gt_changes ──────────────────────────────────────────────────
        # Pre-computed at __init__; this lookup is O(1), no disk access.
        # If the image is somehow missing from the map (e.g. label maps not
        # present for this sample), gt_changes defaults to an empty dict so
        # POPE simply skips it rather than crashing the batch.
        gt_changes = self._gt_map.get(img_name, {})

        return {
            "image_id":        img_name,
            "pixel_values_a":  vis_inputs["pixel_values"][0],
            "pixel_values_b":  vis_inputs["pixel_values"][1],
            "input_ids":       torch.tensor(input_ids, dtype=torch.long),
            "attention_mask":  torch.tensor(attention_mask, dtype=torch.long),
            "labels":          torch.tensor(labels, dtype=torch.long),
            "raw_caption":     caption,
            "input_ids_base":  input_ids_base,
            "input_ids_guided": input_ids_guided,
            # POPE ground truth — consumed by Metrics.compute_pope()
            # Type: dict[tuple[str, str], bool]
            # e.g. {("building", "appeared"): True, ("tree", "disappeared"): False, ...}
            "gt_changes":      gt_changes,
        }