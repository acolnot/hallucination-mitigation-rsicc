import re
import torch
import nltk
from nltk.tokenize import word_tokenize
from torchmetrics.text import BLEUScore, ROUGEScore
from torchmetrics import MetricCollection
from nltk.translate import meteor_score
from pycocoevalcap.cider.cider import Cider
from collections import defaultdict
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Required NLTK downloads (executed only once)
nltk.download('wordnet', quiet=True)
nltk.download('punkt', quiet=True)


# ---------------------------------------------------------------------------
# RS-specific object vocabulary for POPE probing
# Strictly aligned with the SECOND dataset classes
# ---------------------------------------------------------------------------
RS_CHANGE_OBJECTS = [
    "building", "low vegetation", "tree", 
    "playground", "bareland", "water"
]

# We only keep appeared and disappeared, as unchanged regions lack semantics
RS_CHANGE_TYPES = ["appeared", "disappeared"]

# Synonym map for CHAIR object detection.
# Each canonical object name maps to surface forms the LLM is likely to produce.
OBJECT_SYNONYMS: dict[str, list[str]] = {
    "building":     ["building", "house", "structure", "villa", "roof", "construction"],
    "road":         ["road", "street", "path", "highway", "asphalt", "roadway"],
    "tree":         ["tree", "forest", "woodland", "trees"],
    "vegetation":   ["vegetation", "plant", "grass", "greenery", "shrub", "bush"],
    "bareland":     ["bareland", "bare land", "soil", "dirt", "earth", "ground"],
    "water":        ["water", "river", "lake", "pond", "puddle", "wetland"],
    "parking":      ["parking", "parking lot", "car park"],
    "car":          ["car", "vehicle", "automobile"],
    "farmland":     ["farmland", "farm", "cropland", "field"],
    "grassland":    ["grassland", "meadow", "lawn"],
    "construction": ["construction", "building site", "development"],
    "industry":     ["industry", "industrial", "factory", "warehouse"],
    "playground":   ["playground", "sports field", "court"],
    "settlement":   ["settlement", "village", "residential"],
    "forest":       ["forest", "woodland", "woods"],
    "bridge":       ["bridge", "overpass"],
    "stadium":      ["stadium", "arena"],
    "wetland":      ["wetland", "marsh", "swamp"],
}



def build_pope_questions(objects: list[str], change_types: list[str]) -> list[dict]:
    """
    Build all (object, change_type) probing question templates.
    Returns a list of dicts with keys: object, change_type, question_template.
    """
    questions = []
    for obj in objects:
        for change in change_types:
            questions.append({
                "object": obj,
                "change_type": change,
                "question_template": f"Has {obj} {change} between T1 and T2?",
            })
    return questions


class POPEEvaluator:
    """
    Polling-based Object Probing Evaluation adapted for RS change captioning.

    Three sampling modes (by increasing difficulty):
      - random     : random mix of positive/negative objects
      - popular    : most frequent objects in the dataset (frequency bias)
      - adversarial: co-occurring objects in RS (hardest; exposes confabulation)

    Ground truth is derived from per-image binary change annotations:
        gt_changes[img_id] = {
            ("building", "appeared"): True,
            ("low vegetation", "disappeared"): False,
            ...
        }

    The LLM answer is obtained by probing the generated caption with a
    lightweight yes/no classifier (keyword match or a small LLM call).
    """

    # Co-occurrence pairs typical in RS change detection (adversarial sampling)
    # Format: if key changed → probe the value (likely co-occurring but NOT changed)
    RS_COOCCURRENCE = {
        ("low vegetation", "disappeared"): ("building", "appeared"),
        ("tree",           "disappeared"): ("bareland", "appeared"),
        ("bareland",       "disappeared"): ("building", "appeared"),
        ("building",       "disappeared"): ("bareland", "appeared"),
        ("water",          "disappeared"): ("bareland", "appeared"),
    }

    def __init__(
        self,
        objects: list[str] = RS_CHANGE_OBJECTS,
        change_types: list[str] = RS_CHANGE_TYPES,
        sampling_mode: str = "adversarial",   # "random" | "popular" | "adversarial"
        questions_per_image: int = 6,          # balanced yes/no
        popular_top_k: int = 3,                # top-k objects for popular mode
        seed: int = 42,
    ):
        assert sampling_mode in ("random", "popular", "adversarial"), \
            "sampling_mode must be 'random', 'popular', or 'adversarial'"

        self.objects = objects
        self.change_types = change_types
        self.sampling_mode = sampling_mode
        self.questions_per_image = questions_per_image
        self.popular_top_k = popular_top_k
        self.rng = torch.Generator()
        self.rng.manual_seed(seed)

        # Accumulators reset each epoch
        self._all_preds: list[int] = []
        self._all_labels: list[int] = []

    # ------------------------------------------------------------------
    # Sampling helpers
    # ------------------------------------------------------------------

    def _sample_random(self, gt_changes: dict, n: int) -> list[tuple]:
        """Random balanced sample of (object, change_type) pairs."""
        pos = [k for k, v in gt_changes.items() if v]
        neg = [k for k, v in gt_changes.items() if not v]
        half = n // 2
        import random
        sampled_pos = random.sample(pos, min(half, len(pos)))
        sampled_neg = random.sample(neg, min(n - len(sampled_pos), len(neg)))
        return sampled_pos + sampled_neg

    def _sample_popular(self, gt_changes: dict, n: int) -> list[tuple]:
        """
        Bias towards the most frequent RS objects.
        popular_top_k objects are always included when present in gt_changes.
        """
        top_objects = self.objects[:self.popular_top_k]
        priority = [k for k in gt_changes if k[0] in top_objects]
        rest = [k for k in gt_changes if k[0] not in top_objects]
        import random
        sampled = priority[:n]
        if len(sampled) < n:
            sampled += random.sample(rest, min(n - len(sampled), len(rest)))
        return sampled

    def _sample_adversarial(self, gt_changes: dict, n: int) -> list[tuple]:
        """
        For every positive change, also probe its co-occurring counterpart.
        Co-occurring objects are likely hallucinated by the LLM.
        Falls back to random for remaining slots.
        """
        adversarial_pairs = []
        for key, changed in gt_changes.items():
            if changed and key in self.RS_COOCCURRENCE:
                partner = self.RS_COOCCURRENCE[key]
                if partner in gt_changes:
                    adversarial_pairs.append(partner)   # partner is likely False

        import random
        remaining = [k for k in gt_changes if k not in adversarial_pairs]
        sampled = adversarial_pairs[:n]
        if len(sampled) < n:
            sampled += random.sample(remaining, min(n - len(sampled), len(remaining)))
        return sampled

    def sample_probes(self, gt_changes: dict) -> list[tuple]:
        """
        Select (object, change_type) pairs to probe for one image.
        gt_changes: dict mapping (object, change_type) → bool
        """
        n = self.questions_per_image
        if self.sampling_mode == "random":
            return self._sample_random(gt_changes, n)
        elif self.sampling_mode == "popular":
            return self._sample_popular(gt_changes, n)
        else:
            return self._sample_adversarial(gt_changes, n)

    def prepare_probes(self, gt_changes_batch: list[dict]) -> list[list[dict]]:
        """
        Generates VQA questions for an entire batch.
        Returns a list of lists (a list of probe dictionaries per image).
        """
        batch_probes = []
        for gt_changes in gt_changes_batch:
            probes = self.sample_probes(gt_changes)
            image_probes = []
            for obj, change_type in probes:
                label = int(gt_changes.get((obj, change_type), False))
                question = f"Has {obj} {change_type} between T1 and T2? Answer yes or no."
                image_probes.append({
                    "question": question,
                    "label": label,
                    "object": obj,
                    "change_type": change_type
                })
            batch_probes.append(image_probes)
        return batch_probes

    # ------------------------------------------------------------------
    # 2. VQA answer extraction
    # ------------------------------------------------------------------
    @staticmethod
    def parse_yes_no(answer: str) -> int:
        """
        Extracts 'yes' (1) or 'no' (0) from the generated VLM answer.
        """
        answer_lower = answer.strip().lower()
        # Check if the answer starts with 'yes' or contains 'yes'
        if answer_lower.startswith("yes") or " yes" in answer_lower:
            return 1
        return 0

    # ------------------------------------------------------------------
    # Core evaluation for one batch
    # ------------------------------------------------------------------

    def evaluate_batch(
        self,
        vlm_answers: list[list[str]],  # List of generated VLM answers
        batch_probes: list[list[dict]] # List of questions/labels (from prepare_probes)
    ) -> dict:
        """
        Evaluates a batch by comparing the generated VQA answers to the POPE labels.
        """
        batch_preds, batch_labels = [], []

        for image_answers, image_probes in zip(vlm_answers, batch_probes):
            for answer, probe in zip(image_answers, image_probes):
                pred = self.parse_yes_no(answer)
                batch_preds.append(pred)
                batch_labels.append(probe["label"])

        self._all_preds.extend(batch_preds)
        self._all_labels.extend(batch_labels)

        return self._compute_metrics(batch_preds, batch_labels, prefix="pope_batch")

    # ------------------------------------------------------------------
    # Epoch-level aggregation
    # ------------------------------------------------------------------

    def compute_epoch(self) -> dict:
        """Aggregate all batches and return epoch-level POPE metrics."""
        return self._compute_metrics(self._all_preds, self._all_labels, prefix="pope")

    def reset(self):
        self._all_preds = []
        self._all_labels = []

    # ------------------------------------------------------------------
    # Internal metrics computation
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_metrics(preds: list[int], labels: list[int], prefix: str) -> dict:
        if not preds:
            return {}
        yes_ratio = sum(preds) / len(preds) if preds else 0.0
        # Use zero_division=0 to avoid warnings on degenerate splits
        return {
            f"{prefix}_accuracy":  accuracy_score(labels, preds),
            f"{prefix}_precision": precision_score(labels, preds, zero_division=0),
            f"{prefix}_recall":    recall_score(labels, preds, zero_division=0),
            f"{prefix}_f1":        f1_score(labels, preds, zero_division=0),
            f"{prefix}_yes_ratio": yes_ratio,          # >0.65 → likely hallucinating
            f"{prefix}_n_probes":  len(preds),
            f"{prefix}_mode":      None,               # filled by Metrics wrapper
        }



class CHAIREvaluator:
    """
    CHAIR adapted for SECOND-CC (no COCO annotations required).
 
    The set of ground-truth objects for each image is derived directly from
    the semantic map comparison (gt_changes dict from SecondCCGTBuilder):
    an object is considered present in T2 if it appeared, expanded, or
    was reduced (i.e. still present) — but NOT if it disappeared.
 
    Two metrics (lower is better):
        CHAIRi = |hallucinated objects| / |all mentioned objects|
        CHAIRs = |captions with ≥1 hallucination| / |all captions|
 
    Object mentions are detected via the module-level OBJECT_SYNONYMS table
    using whole-word regex matching.
    """
 
    def __init__(self):
        # Running counters — reset after each epoch
        self._n_captions   = 0   # total captions evaluated
        self._n_hal_caps   = 0   # captions containing at least one hallucination
        self._n_mentioned  = 0   # total object mentions across all captions
        self._n_hallucinated = 0  # hallucinated object mentions
 
    # ------------------------------------------------------------------
    # Ground-truth derivation
    # ------------------------------------------------------------------
 
    @staticmethod
    def gt_objects_t2(gt_changes: dict[tuple[str, str], bool]) -> set[str]:
        """
        Derive the set of valid objects that can be mentioned without being hallucinations.
        In change captioning, mentioning a DISAPPEARED object is correct,
        so we must include any object that has a 'True' state in the ground truth.
        """
        valid_objects = set()

        for (obj, change_type), is_true in gt_changes.items():
            if is_true:
                valid_objects.add(obj)

        return valid_objects
 
    # ------------------------------------------------------------------
    # Object mention extraction
    # ------------------------------------------------------------------
 
    @staticmethod
    def mentioned_objects(caption: str) -> set[str]:
        """
        Return canonical object names detected in the caption via whole-word
        regex matching against OBJECT_SYNONYMS.
        """
        # Remove any potential model control tokens that might interfere
        clean_caption = re.sub(r'<\|im_start\|>|<\|im_end\|>', '', caption)
        caption_lower = clean_caption.lower()
        found = set()
        for canonical, synonyms in OBJECT_SYNONYMS.items():
            if any(re.search(rf"\b{re.escape(s)}\b", caption_lower) for s in synonyms):
                found.add(canonical)
        return found
 
    # ------------------------------------------------------------------
    # Batch evaluation
    # ------------------------------------------------------------------
 
    def evaluate_batch(
        self,
        captions: list[str],
        gt_changes_batch: list[dict],
    ) -> dict:
        """
        Evaluate CHAIR for one batch and accumulate counters.
 
        Args:
            captions:          generated captions, one per image
            gt_changes_batch:  list of gt_changes dicts (from SecondCCGTBuilder)
 
        Returns:
            per-batch CHAIRi and CHAIRs scores
        """
        batch_hal = 0
        batch_all = 0
        batch_hal_caps = 0
 
        for caption, gt_changes in zip(captions, gt_changes_batch):
            gt_t2        = self.gt_objects_t2(gt_changes)
            mentioned    = self.mentioned_objects(caption)
            hallucinated = mentioned - gt_t2   # mentioned but absent from T2
 
            batch_hal      += len(hallucinated)
            batch_all      += len(mentioned)
            batch_hal_caps += int(len(hallucinated) > 0)
 
        self._n_hallucinated += batch_hal
        self._n_mentioned    += batch_all
        self._n_hal_caps     += batch_hal_caps
        self._n_captions     += len(captions)
 
        chair_i = batch_hal / batch_all      if batch_all      else 0.0
        chair_s = batch_hal_caps / len(captions) if captions   else 0.0
        return {"chair_i_batch": chair_i, "chair_s_batch": chair_s}
 
    # ------------------------------------------------------------------
    # Epoch-level aggregation
    # ------------------------------------------------------------------
 
    def compute_epoch(self) -> dict:
        """Aggregate counters into epoch-level CHAIRi and CHAIRs scores."""
        chair_i = self._n_hallucinated / self._n_mentioned if self._n_mentioned else 0.0
        chair_s = self._n_hal_caps     / self._n_captions  if self._n_captions  else 0.0
        return {"chair_i": chair_i, "chair_s": chair_s}
 
    def reset(self):
        """Clear all counters at the start of a new epoch."""
        self._n_captions    = 0
        self._n_hal_caps    = 0
        self._n_mentioned   = 0
        self._n_hallucinated = 0


class AMBEREvaluator:
    """
    AMBER Generative Evaluation for objects.
    Calculates Precision, Recall, and F1-score by comparing the objects
    extracted from the caption to the ground truth objects present in T2.
    """
    def __init__(self):
        self._n_tp = 0  # True Positives: mentioned AND in ground truth
        self._n_fp = 0  # False Positives: mentioned BUT NOT in ground truth (hallucination)
        self._n_fn = 0  # False Negatives: in ground truth BUT NOT mentioned

    def evaluate_batch(self, captions: list[str], gt_changes_batch: list[dict]) -> dict:
        batch_tp, batch_fp, batch_fn = 0, 0, 0

        for caption, gt_changes in zip(captions, gt_changes_batch):
            # We reuse the robust extraction methods from CHAIREvaluator
            gt_t2 = CHAIREvaluator.gt_objects_t2(gt_changes)
            mentioned = CHAIREvaluator.mentioned_objects(caption)

            # Calculate intersections and differences
            tp = len(mentioned.intersection(gt_t2))
            fp = len(mentioned - gt_t2)
            fn = len(gt_t2 - mentioned)

            batch_tp += tp
            batch_fp += fp
            batch_fn += fn

        self._n_tp += batch_tp
        self._n_fp += batch_fp
        self._n_fn += batch_fn

        # Calculate batch metrics
        precision = batch_tp / (batch_tp + batch_fp) if (batch_tp + batch_fp) > 0 else 0.0
        recall = batch_tp / (batch_tp + batch_fn) if (batch_tp + batch_fn) > 0 else 0.0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

        return {
            "amber_batch_precision": precision,
            "amber_batch_recall": recall,
            "amber_batch_f1": f1
        }

    def compute_epoch(self) -> dict:
        precision = self._n_tp / (self._n_tp + self._n_fp) if (self._n_tp + self._n_fp) > 0 else 0.0
        recall = self._n_tp / (self._n_tp + self._n_fn) if (self._n_tp + self._n_fn) > 0 else 0.0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

        return {
            "amber_precision": precision,
            "amber_recall": recall,
            "amber_f1": f1
        }

    def reset(self):
        self._n_tp = 0
        self._n_fp = 0
        self._n_fn = 0


# Main Metrics class

class Metrics:
    def __init__(self, device, pope_sampling_mode: str = "adversarial"):
        """
        Args:
            device:              torch device
            pope_sampling_mode:  "random" | "popular" | "adversarial"
        """
        self.device = device

        # ── Caption quality ─────────────────────────────────────
        self.caption_metrics = MetricCollection({
            "bleu4": BLEUScore(n_gram=4),
            "rouge": ROUGEScore(),
        }).to(device)

        self.cider_scorer = Cider()

        # ── POPE ───────────────────────────────────────────────────────
        self.pope = POPEEvaluator(sampling_mode=pope_sampling_mode)
        self.pope_sampling_mode = pope_sampling_mode

        self.chair = CHAIREvaluator()

        self.amber = AMBEREvaluator()

    # ------------------------------------------------------------------
    # Caption quality (your original method, untouched)
    # ------------------------------------------------------------------

    def compute_caption_quality(self, predictions, targets):
        """
        Args:
            predictions (list of str): captions generated by the model.
            targets     (list of str or list of list of str): ground truth captions.
        Returns:
            dict: all calculated scores.
        """
        if isinstance(targets[0], list):
            formatted_targets = targets
        else:
            formatted_targets = [[t] for t in targets]

        # 1. BLEU + ROUGE
        results = self.caption_metrics(predictions, formatted_targets)
        output = {}
        for k, v in results.items():
            if isinstance(v, dict):
                for sub_k, sub_v in v.items():
                    output[f"{k}_{sub_k}"] = sub_v.item()
            else:
                output[k] = v.item()

        # 2. METEOR
        meteor_scores = []
        for pred, refs in zip(predictions, formatted_targets):
            pred_tokens = word_tokenize(pred)
            ref_tokens_list = [word_tokenize(ref) for ref in refs]
            score = meteor_score.meteor_score(ref_tokens_list, pred_tokens)
            meteor_scores.append(score)
        output['meteor'] = sum(meteor_scores) / len(meteor_scores) if meteor_scores else 0.0

        # 3. CIDEr
        cider_preds, cider_refs = {}, {}
        for i, (pred, refs) in enumerate(zip(predictions, formatted_targets)):
            img_id = str(i)
            cider_preds[img_id] = [pred.lower()]
            cider_refs[img_id]  = [ref.lower() for ref in refs]
        cider_score, _ = self.cider_scorer.compute_score(cider_refs, cider_preds)
        output['cider'] = cider_score

        return output

    # ------------------------------------------------------------------
    # POPE hallucination evaluation
    # ------------------------------------------------------------------

    def compute_pope(
        self,
        predictions: list[str],
        gt_changes_batch: list[dict],
    ) -> dict:
        """
        Evaluate hallucination for one batch via POPE.

        Args:
            predictions:       list of generated captions
            gt_changes_batch:  list of dicts mapping (object, change_type) → bool
                               Example:
                               [
                                 {("building","appeared"): True,
                                  ("low vegetation","disappeared"): False, ...},
                                 ...
                               ]
        Returns:
            dict: per-batch POPE metrics (accuracy, precision, recall, f1, yes_ratio)
        """
        metrics = self.pope.evaluate_batch(predictions, gt_changes_batch)
        # Annotate the mode so logs are self-explanatory
        metrics[f"pope_batch_mode"] = self.pope_sampling_mode
        return metrics

    def compute_pope_epoch(self) -> dict:
        """
        Call at the end of each validation epoch to get aggregated POPE metrics.
        Automatically resets accumulators afterwards.
        """
        metrics = self.pope.compute_epoch()
        metrics["pope_mode"] = self.pope_sampling_mode
        self.pope.reset()
        return metrics
    
    # ------------------------------------------------------------------
    # CHAIR
    # ------------------------------------------------------------------
 
    def compute_chair(
        self,
        predictions: list[str],
        gt_changes_batch: list[dict],
    ) -> dict:
        """
        Run CHAIR evaluation on one batch and return per-batch scores.
 
        Args:
            predictions:       generated captions
            gt_changes_batch:  list of gt_changes dicts from SecondCCGTBuilder
        """
        return self.chair.evaluate_batch(predictions, gt_changes_batch)
 
    def compute_chair_epoch(self) -> dict:
        """
        Aggregate CHAIR results across the full epoch and reset accumulators.
        Call once at the end of each validation epoch.
        """
        scores = self.chair.compute_epoch()
        self.chair.reset()
        return scores

# ------------------------------------------------------------------
    # AMBER
    # ------------------------------------------------------------------
    def compute_amber(self, predictions: list[str], gt_changes_batch: list[dict]) -> dict:
        return self.amber.evaluate_batch(predictions, gt_changes_batch)

    def compute_amber_epoch(self) -> dict:
        scores = self.amber.compute_epoch()
        self.amber.reset()
        return scores

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------

    def reset(self):
        """Clear all metric states for the next epoch."""
        self.caption_metrics.reset()
        self.pope.reset()
        self.chair.reset()
        self.amber.reset()