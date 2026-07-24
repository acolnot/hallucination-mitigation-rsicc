"""
Multi-detector tag aggregation pipeline for MARINE.

This module processes object detection tags extracted from multiple vision models 
(YOLO-World, Grounding DINO, OVA-Det) across bi-temporal remote sensing image pairs. 
It reconciles conflicting detector outputs using either a rule-based majority 
voting strategy or an LLM-driven synthesis (Mistral-7B) to construct 
unified, change-aware visual guidance tags for the MARINE framework.
"""

import json
import torch
import argparse
from pathlib import Path
from collections import Counter
from transformers import AutoTokenizer, AutoModelForCausalLM

# Set up dynamic path for server
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
TAGS_DIR = PROJECT_ROOT / "data" / "tags"
DETECTOR_FILES = ["yolo_tags.json", "dino_tags.json", "ova_tags.json"]

def get_consensus_tags(all_detections_for_image):
    """Computes consensus tags across multiple object detectors using majority voting."""

    # 1. Extract all raw tags predicted by each detector for temporal frames A and B
    a_tags = [tag for det in all_detections_for_image for tag in det.get("A", [])]
    b_tags = [tag for det in all_detections_for_image for tag in det.get("B", [])]

    # 2. Retain tags that appear in at least 2 out of 3 detector outputs
    return ([t for t, c in Counter(a_tags).items() if c >= 2], 
            [t for t, c in Counter(b_tags).items() if c >= 2])

def aggregate_via_llm(all_dets, model, tokenizer, device):
    """Reconciles multi-detector predictions into a change caption using an LLM."""

    # 1. Define instructions with strict domain labels, verbs, and output format constraints
    system_prompt = (
        "You are an expert satellite imagery analyst. "
        "Reconcile the provided detector outputs into a concise summary of land-cover changes. "
        "Follow these rules strictly:\n"
        "- Use only these labels: 'building', 'road', 'vegetation', 'water', 'vehicle'.\n"
        "- Use only these actions: 'appeared', 'disappeared', 'remained unchanged'.\n"
        "- Format: comma-separated phrases (e.g., 'building appeared, road remained unchanged').\n"
        "- Output ONLY labels and actions. Do not include reasoning, headers, or numbering."
    )

    user_prompt = f"Detectors provided these labels: {str(all_dets)}."

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]

    # 2. Format messages using the model's chat template
    encoded = tokenizer.apply_chat_template(
        messages, 
        add_generation_prompt=True, 
        return_tensors="pt"
    )
    inputs = encoded.input_ids.to(device)
    attention_mask = encoded.attention_mask.to(device)

    # 3. Generate aggregated textual response greedily without gradient tracking
    with torch.no_grad():
        outputs = model.generate(
            inputs, 
            attention_mask=attention_mask,
            max_new_tokens=40,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )
    input_length = inputs.shape[1]
    response = tokenizer.decode(outputs[0][input_length:], skip_special_tokens=True)
    return response.strip()

def create_unified_caption(tags_a, tags_b):
    """Converts tags into the requested 'noun verb' format."""
    set_a, set_b = set(tags_a), set(tags_b)
    all_tags = sorted(list(set_a | set_b))
    phrases = []

    # Derive change dynamics by comparing set intersections and differences
    for tag in all_tags:
        if tag in set_b and tag not in set_a: phrases.append(f"{tag} appeared")
        elif tag in set_a and tag not in set_b: phrases.append(f"{tag} disappeared")
        else: phrases.append(f"{tag} remained unchanged")
    return ", ".join(phrases) if phrases else "no significant land-cover change detected"

def main():
    """Main execution loop for tag aggregation and guidance generation."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--strategy", choices=["rule", "llm"], default="rule")
    parser.add_argument("--output_name", default="report_rule")
    parser.add_argument("--llm_id", default="mistralai/Mistral-7B-v0.3")
    args = parser.parse_args()

    # Load data
    data_by_detector = [json.load(open(TAGS_DIR / f)) for f in DETECTOR_FILES if (TAGS_DIR/f).exists()]
    image_keys = set().union(*[d.keys() for d in data_by_detector])

    # Setup LLM if needed
    model, tokenizer, device = None, None, "cpu"
    if args.strategy == "llm":
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Loading {args.llm_id} for aggregation...")
        tokenizer = AutoTokenizer.from_pretrained(args.llm_id)
        # Force the template if it's missing or not detected
        if tokenizer.chat_template is None:
            tokenizer.chat_template = (
                "{% for message in messages %}"
                "{{ bos_token + message['role'] + '\\n' + message['content'] + eos_token + '\\n' }}"
                "{% endfor %}"
                "{% if add_generation_prompt %}{{ bos_token + 'assistant\\n' }}{% endif %}"
            )
        model = AutoModelForCausalLM.from_pretrained(
            args.llm_id, 
            torch_dtype=torch.float16, 
            device_map="auto"
        ).eval()

    final_guidance = {}
    for img_name in image_keys:
        all_dets = [d[img_name] for d in data_by_detector if img_name in d]
        
        if args.strategy == "rule":
            tags_a, tags_b = get_consensus_tags(all_dets)
            final_guidance[img_name] = create_unified_caption(tags_a, tags_b)
        else:
            final_guidance[img_name] = aggregate_via_llm(all_dets, model, tokenizer, device)

    with open(TAGS_DIR / args.output_name, "w") as f:
        json.dump(final_guidance, f, indent=4)
    print(f"Success! Guidance ({args.strategy}) saved to {TAGS_DIR / args.output_name}")

if __name__ == "__main__":
    main()