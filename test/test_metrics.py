import sys
import argparse
import torch
from pathlib import Path

current_dir = Path(__file__).resolve().parent
src_path = current_dir.parent / "src"
sys.path.append(str(src_path))

from model import VLM
from utils.metrics import Metrics


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_dummy_gt_changes(n: int) -> list[dict]:
    """
    Build n realistic gt_changes dicts for smoke-testing POPE and CHAIR.
    Each dict contains a mix of True / False entries covering several
    object / change-type combinations drawn from the SECOND-CC vocabulary.
    """
    template = {
        ("building",    "appeared"):    True,
        ("tree",        "disappeared"): True,
        ("vegetation",  "disappeared"): True,
        ("water",       "expanded"):    False,   # adversarial trap
        ("road",        "appeared"):    False,   # adversarial trap
        ("bareland",    "appeared"):    False,
        ("building",    "expanded"):    False,
        ("tree",        "reduced"):     False,
    }
    return [dict(template) for _ in range(n)]


def _make_dummy_captions(n: int) -> list[str]:
    """
    Synthetic captions that intentionally contain both true mentions
    (building appeared, trees disappeared) and one hallucinated mention
    (water expanded) so POPE / CHAIR have something non-trivial to evaluate.
    """
    caption = (
        "A building appeared. "
        "A tree disappeared and vegetation disappeared. "
        "The water expanded." 
    )
    return [caption] * n


def _make_dummy_targets(n: int) -> list[list[str]]:
    return [["Buildings appeared and trees were removed from the area."]] * n


def _make_dummy_pope_answers(batch_probes: list[list[dict]]) -> list[list[str]]:
    """
    Simulate VLM answers to the POPE VQA questions.
    We simulate a model that mostly answers correctly, but falls into the 
    hallucination trap specifically when asked about 'water' (answering 'Yes' 
    even when it shouldn't).
    """
    vlm_answers = []
    for image_probes in batch_probes:
        image_answers = []
        for probe in image_probes:
            # If the label is True, the simulated model correctly says Yes.
            if probe["label"] == 1:
                image_answers.append("Yes, it has.")
            else:
                # Deliberate hallucination to trigger the POPE metrics properly
                if probe["object"] == "water":
                    image_answers.append("Yes, I can see it.")
                else:
                    image_answers.append("No, it has not.")
        vlm_answers.append(image_answers)
    return vlm_answers


# ---------------------------------------------------------------------------
# Forward-pass test (original)
# ---------------------------------------------------------------------------

def test_vlm_forward(fusion_type="concat", llm_model="qwen2.5-3B", vision_type="standard"):
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"\nTesting on device: {device}")
    print(f"Initializing model {llm_model} (this may take a minute)...")

    model = VLM(
        fusion_type=fusion_type, llm_model=llm_model, vision_type=vision_type
    ).to(device)
    model.eval()

    dummy_img_a     = torch.randn(2, 3, 224, 224).to(device)
    dummy_img_b     = torch.randn(2, 3, 224, 224).to(device)
    dummy_input_ids = torch.randint(0, 1000, (2, 10)).to(device)

    print("Running forward pass...")
    try:
        with torch.no_grad():
            outputs = model(
                pixel_values_a=dummy_img_a,
                pixel_values_b=dummy_img_b,
                input_ids=dummy_input_ids,
            )
        logits = outputs.logits
        print("-" * 50)
        print("Forward pass: OK")
        print(f"  Logits shape: {logits.shape}")
        print("-" * 50)
    except Exception as e:
        print("-" * 50)
        print(f"Forward pass FAILED: {e}")
        print("-" * 50)


# ---------------------------------------------------------------------------
# Metrics smoke test
# ---------------------------------------------------------------------------

def test_metrics(pope_mode: str = "adversarial", batch_size: int = 4):
    """
    Smoke-test all metric groups (caption quality, POPE, CHAIR, AMBER) using
    synthetic captions and gt_changes — no model or dataset required.
    """
    print(f"\n{'='*50}")
    print(f"Metrics smoke test  (pope_mode={pope_mode}, batch_size={batch_size})")
    print(f"{'='*50}")

    device   = torch.device("cpu")
    metrics  = Metrics(device, pope_sampling_mode=pope_mode)

    captions   = _make_dummy_captions(batch_size)
    targets    = _make_dummy_targets(batch_size)
    gt_changes = _make_dummy_gt_changes(batch_size)

    # ── Caption quality ──────────────────────────────────────────────────────
    print("\n[1/4] Caption quality metrics")
    try:
        quality = metrics.compute_caption_quality(captions, targets)
        
        assert "bleu4"           in quality, "Missing bleu4"
        assert "meteor"          in quality, "Missing meteor"
        assert "cider"           in quality, "Missing cider"
        assert "rouge_rougeL_fmeasure" in quality or any("rouge" in k for k in quality), \
            "Missing rouge"

        print(f"  BLEU-4  : {quality.get('bleu4', 0):.4f}")
        print(f"  METEOR  : {quality.get('meteor', 0):.4f}")
        print(f"  CIDEr   : {quality.get('cider', 0):.4f}")
        rouge_l = next((v for k, v in quality.items() if "rougeL_fmeasure" in k), 0)
        print(f"  ROUGE-L : {rouge_l:.4f}")
        print("  Caption quality: OK")
    except Exception as e:
        print(f"  Caption quality FAILED: {e}")
        raise

    # ── POPE (Discriminative VQA) ───────────────────────────────────────────
    print("\n[2/4] POPE hallucination metrics (VQA Mode)")
    try:
        # 1. Prepare questions
        batch_probes = metrics.pope.prepare_probes(gt_changes)
        
        # 2. Simulate VLM answering Yes/No
        vlm_answers = _make_dummy_pope_answers(batch_probes)
        
        half = max(batch_size // 2, 1)
        
        # 3. Evaluate
        pope_b1 = metrics.compute_pope(vlm_answers[:half],  batch_probes[:half])
        pope_b2 = metrics.compute_pope(vlm_answers[half:],  batch_probes[half:])
        pope_epoch = metrics.compute_pope_epoch()

        # Structural checks
        for key in ("pope_batch_accuracy", "pope_batch_f1",
                    "pope_batch_yes_ratio", "pope_batch_n_probes"):
            assert key in pope_b1, f"Missing key in batch metrics: {key}"
        for key in ("pope_accuracy", "pope_f1", "pope_yes_ratio", "pope_n_probes"):
            assert key in pope_epoch, f"Missing key in epoch metrics: {key}"

        print(f"  Batch 1  — n_probes={pope_b1['pope_batch_n_probes']}"
              f"  f1={pope_b1['pope_batch_f1']:.3f}"
              f"  yes_ratio={pope_b1['pope_batch_yes_ratio']:.3f}")
        print(f"  Batch 2  — n_probes={pope_b2['pope_batch_n_probes']}"
              f"  f1={pope_b2['pope_batch_f1']:.3f}"
              f"  yes_ratio={pope_b2['pope_batch_yes_ratio']:.3f}")
        print(f"  Epoch    — n_probes={pope_epoch['pope_n_probes']}"
              f"  accuracy={pope_epoch['pope_accuracy']:.3f}"
              f"  f1={pope_epoch['pope_f1']:.3f}"
              f"  yes_ratio={pope_epoch['pope_yes_ratio']:.3f}"
              + ("  ⚠ high hallucination" if pope_epoch["pope_yes_ratio"] > 0.65 else ""))

        # Accumulation check
        expected_n = pope_b1["pope_batch_n_probes"] + pope_b2["pope_batch_n_probes"]
        assert pope_epoch["pope_n_probes"] == expected_n, "POPE Accumulation error"
        print("  POPE: OK")
    except Exception as e:
        print(f"  POPE FAILED: {e}")
        raise

    # ── CHAIR ────────────────────────────────────────────────────────────────
    print("\n[3/4] CHAIR hallucination metrics")
    try:
        chair_b1 = metrics.compute_chair(captions[:half],  gt_changes[:half])
        chair_b2 = metrics.compute_chair(captions[half:],  gt_changes[half:])
        chair_epoch = metrics.compute_chair_epoch()

        for key in ("chair_i_batch", "chair_s_batch"):
            assert key in chair_b1, f"Missing key in batch metrics: {key}"
        for key in ("chair_i", "chair_s"):
            assert key in chair_epoch, f"Missing key in epoch metrics: {key}"

        print(f"  Batch 1  — chair_i={chair_b1['chair_i_batch']:.3f}  chair_s={chair_b1['chair_s_batch']:.3f}")
        print(f"  Batch 2  — chair_i={chair_b2['chair_i_batch']:.3f}  chair_s={chair_b2['chair_s_batch']:.3f}")
        print(f"  Epoch    — chair_i={chair_epoch['chair_i']:.3f}  chair_s={chair_epoch['chair_s']:.3f}  (↓ better)")
        print("  CHAIR: OK")
    except Exception as e:
        print(f"  CHAIR FAILED: {e}")
        raise

    # ── AMBER ────────────────────────────────────────────────────────────────
    print("\n[4/4] AMBER generative metrics")
    try:
        amber_b1 = metrics.compute_amber(captions[:half], gt_changes[:half])
        amber_b2 = metrics.compute_amber(captions[half:], gt_changes[half:])
        amber_epoch = metrics.compute_amber_epoch()

        for key in ("amber_batch_precision", "amber_batch_recall", "amber_batch_f1"):
            assert key in amber_b1, f"Missing key in batch metrics: {key}"
        for key in ("amber_precision", "amber_recall", "amber_f1"):
            assert key in amber_epoch, f"Missing key in epoch metrics: {key}"

        print(f"  Batch 1  — precision={amber_b1['amber_batch_precision']:.3f}  recall={amber_b1['amber_batch_recall']:.3f}  f1={amber_b1['amber_batch_f1']:.3f}")
        print(f"  Batch 2  — precision={amber_b2['amber_batch_precision']:.3f}  recall={amber_b2['amber_batch_recall']:.3f}  f1={amber_b2['amber_batch_f1']:.3f}")
        print(f"  Epoch    — precision={amber_epoch['amber_precision']:.3f}  recall={amber_epoch['amber_recall']:.3f}  f1={amber_epoch['amber_f1']:.3f}  (↑ better)")
        print("  AMBER: OK")
    except Exception as e:
        print(f"  AMBER FAILED: {e}")
        raise

    # Final cleanup to prevent cross-epoch contamination if called again
    metrics.reset()

    print(f"\n{'='*50}")
    print("All metric checks passed.")
    print(f"{'='*50}\n")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test script for VLM forward pass and metrics.")
    parser.add_argument("--fusion",     type=str, default="concat",
                        help="Fusion method (e.g. concat, diff)")
    parser.add_argument("--llm",        type=str, default="qwen2.5-7B",
                        help="LLM model key (e.g. qwen2.5-3B, qwen2.5-7B)")
    parser.add_argument("--vlm",        type=str, default="GeoRSCLIP",
                        help="Vision encoder (e.g. RemoteCLIP, GeoRSCLIP, standard)")
    parser.add_argument("--pope_mode",  type=str, default="adversarial",
                        choices=["random", "popular", "adversarial"],
                        help="POPE sampling mode for the metrics smoke test")
    parser.add_argument("--batch_size", type=int, default=4,
                        help="Number of fake samples used in the metrics smoke test")
    parser.add_argument("--skip_forward", action="store_true",
                        help="Skip the VLM forward pass test (faster, no GPU/model needed)")
    parser.add_argument("--skip_metrics", action="store_true",
                        help="Skip the metrics smoke test")
    args = parser.parse_args()

    if not args.skip_forward:
        test_vlm_forward(
            fusion_type=args.fusion,
            llm_model=args.llm,
            vision_type=args.vlm,
        )

    if not args.skip_metrics:
        test_metrics(
            pope_mode=args.pope_mode,
            batch_size=args.batch_size,
        )