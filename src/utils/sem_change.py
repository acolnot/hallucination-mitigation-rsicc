"""
sem_change.py
-----------------
Builds `gt_changes` dicts from SECOND-CC semantic maps so they can be fed
directly into `Metrics.compute_pope()`.

This module is tightly coupled to SecondCCDataset: it reads from the same
`data_root` and uses the same `split` logic, so no paths need to be
configured twice.

Folder layout (mirrors SecondCCDataset exactly):

    data_root/
    └── train/          ← split
        ├── rgb/
        │   ├── A/      ← RGB T1  (used by SecondCCDataset, not here)
        │   └── B/      ← RGB T2  (used by SecondCCDataset, not here)
        └── sem/
            ├── A/      ← semantic map T1  (*.png, uint8 class indices)
            └── B/      ← semantic map T2  (*.png, uint8 class indices)

SECOND semantic class indices:
    0: background         (ignored — not a probeable change object)
    1: building
    2: low vegetation     ← mapped to "vegetation"
    3: tree
    4: low vegetation     ← merged with class 2 → "vegetation"
    5: bareland
    6: water

Typical usage
-------------
    # 1. Build the parser once (shares data_root with your Dataset)
    from second_cc_pope import SecondCCGTBuilder

    gt_builder = SecondCCGTBuilder(data_root="/path/to/data")

    # 2. Pre-build the whole val split once before the val loop (recommended)
    val_gt_map = gt_builder.precompute_split("val")

    # 3. In your validation loop, look up by image_id (batch["image_id"])
    gt_batch = [val_gt_map[img_id] for img_id in batch["image_id"]]
    pope_metrics = metrics.compute_pope(batch["raw_caption"], gt_batch)
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image

# ---------------------------------------------------------------------------
# Class mapping — SECOND label index → POPE object name
# ---------------------------------------------------------------------------
SECOND_CLASS_TO_OBJECT: dict[int, str | None] = {
    0: None,             # Black: Non-change (ignored as it's not a change object)
    1: "building",       # Dark Red: Building
    2: "low vegetation", # Dark Green: Low vegetation
    3: "tree",           # Light Green: Tree
    4: "playground",     # Bright Red: Playground
    5: "bareland",       # Gray: N.v.g surface (Non-vegetated ground surface -> bareland / empty space)
    6: "water",          # Blue: Water
}
# All unique probeable object names (derived automatically from the mapping)
SECOND_OBJECTS: list[str] = sorted({v for v in SECOND_CLASS_TO_OBJECT.values() if v})

# Minimum pixel fraction for a class to be considered "present".
# 0.5 % filters registration artefacts without masking small real objects.
DEFAULT_THRESHOLD: float = 0.005


# ---------------------------------------------------------------------------
# Core function — pure numpy, no I/O
# ---------------------------------------------------------------------------

def semantic_maps_to_gt_changes(
    sem_t1: np.ndarray,
    sem_t2: np.ndarray,
    threshold: float = DEFAULT_THRESHOLD,
) -> dict[tuple[str, str], bool]:
    """
    Derive POPE ground-truth from change-only semantic maps.
    
    In SECOND, Black (0) means "Non-change". We only have semantic labels 
    for the pixels that actually changed. Therefore:
    - If a class exists in T1, it was destroyed/replaced (disappeared).
    - If a class exists in T2, it was newly constructed (appeared).
    
    Note: 'expanded' and 'reduced' are explicitly excluded from this dictionary
    because the dataset does not provide global semantics for unchanged areas.
    """
    total = sem_t1.size
    gt: dict[tuple[str, str], bool] = {}

    for obj in SECOND_OBJECTS:
        # Aggregate indices that map to this object
        indices = [i for i, name in SECOND_CLASS_TO_OBJECT.items() if name == obj]

        # Calculate fraction of the changed area belonging to this class
        frac_t1 = sum(int(np.sum(sem_t1 == i)) for i in indices) / total
        frac_t2 = sum(int(np.sum(sem_t2 == i)) for i in indices) / total

        # If present in T1, it means this object was in the changed zone -> it disappeared
        present_t1 = frac_t1 >= threshold
        
        # If present in T2, it means this object is new in the changed zone -> it appeared
        present_t2 = frac_t2 >= threshold

        # Update POPE ground truths (Only appeared and disappeared)
        gt[(obj, "appeared")]    = present_t2
        gt[(obj, "disappeared")] = present_t1

    return gt


# ---------------------------------------------------------------------------
# SecondCCGTBuilder — mirrors SecondCCDataset's path conventions exactly
# ---------------------------------------------------------------------------

class SecondCCGTBuilder:
    """
    Builds and caches POPE gt_changes dicts for SECOND-CC images.

    Uses the same `data_root` and `split` as SecondCCDataset.
    Semantic maps are expected at:
        data_root / split / "sem" / "A" / <filename>   (T1)
        data_root / split / "sem" / "B" / <filename>   (T2)

    Parameters
    ----------
    data_root : str | Path
        Same value you pass to SecondCCDataset(data_root=...).
    threshold : float
        Pixel-fraction threshold for class presence.
    """

    def __init__(
        self,
        data_root: str | Path,
        threshold: float = DEFAULT_THRESHOLD,
    ):
        self.data_root = Path(data_root)
        self.threshold = threshold
        # {"{split}/{filename}" → gt_changes}  — populated on first access
        self._cache: dict[str, dict[tuple[str, str], bool]] = {}

    # ------------------------------------------------------------------
    # Primary entry points
    # ------------------------------------------------------------------

    def get(
        self,
        image_id: str,
        split: Literal["train", "val", "test"],
    ) -> dict[tuple[str, str], bool]:
        """
        Return gt_changes for one image.  Results are cached in memory.

        Parameters
        ----------
        image_id : str
            The filename string returned by SecondCCDataset as batch["image_id"].
            Example: "00001.png"
        split : str
            Dataset split — same value used to construct SecondCCDataset.
        """
        key = f"{split}/{image_id}"
        if key not in self._cache:
            sem_t1 = self._load(split, "A", image_id)
            sem_t2 = self._load(split, "B", image_id)
            self._cache[key] = semantic_maps_to_gt_changes(
                sem_t1, sem_t2, self.threshold
            )
        return self._cache[key]

    def get_batch(
        self,
        image_ids: list[str],
        split: Literal["train", "val", "test"],
    ) -> list[dict[tuple[str, str], bool]]:
        """
        Return gt_changes_batch for a list of image_ids from a DataLoader batch.

        Parameters
        ----------
        image_ids : list[str]
            batch["image_id"] from your DataLoader.
        split : str
            Dataset split.

        Example
        -------
            gt_batch = gt_builder.get_batch(batch["image_id"], split="val")
            pope_metrics = metrics.compute_pope(batch["raw_caption"], gt_batch)
        """
        return [self.get(img_id, split) for img_id in image_ids]

    def precompute_split(
        self,
        split: Literal["train", "val", "test"],
    ) -> dict[str, dict[tuple[str, str], bool]]:
        """
        Pre-build gt_changes for every image in a split and store in cache.
        Call this once before your validation/test loop to avoid per-batch I/O.

        Returns
        -------
        dict  {image_id → gt_changes}
            Also accessible afterwards via self.get(image_id, split).

        Example
        -------
            val_gt = gt_builder.precompute_split("val")
            # later, in the val loop:
            gt_batch = [val_gt[img_id] for img_id in batch["image_id"]]
        """
        label_dir = self.data_root / split / "sem" / "A"
        if not label_dir.exists():
            raise FileNotFoundError(
                f"Label directory not found: {label_dir}\n"
                f"Expected layout: data_root / split / 'sem' / 'A' / <filename>"
            )

        result: dict[str, dict[tuple[str, str], bool]] = {}
        files = sorted(label_dir.glob("*.png"))
        print(f"[SecondCCGTBuilder] Pre-computing gt_changes for {len(files)} '{split}' images...")

        for sem_path in files:
            img_id = sem_path.name
            result[img_id] = self.get(img_id, split)

        print(f"[SecondCCGTBuilder] Done. {len(result)} gt_changes dicts cached.")
        return result

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _load(self, split: str, time: Literal["A", "B"], filename: str) -> np.ndarray:
        """Load sem/A/<filename> or sem/B/<filename> as a uint8 numpy array."""
        path = self.data_root / split / "sem" / time / filename
        if not path.exists():
            raise FileNotFoundError(
                f"Semantic map not found: {path}\n"
                f"Verify that your label maps live at data_root/split/sem/A/ and /B/"
            )
        
        # Load the image
        img = Image.open(path)
        arr = np.array(img)

        # If the image is indeed in RGB (3 channels)
        if arr.ndim == 3:
            # RGB -> Index dictionary (based on the GitHub image)
            color_to_class = {
                (0, 0, 0): 0,       # Black -> Background / Non-change
                (128, 0, 0): 1,     # Dark Red -> Building
                (0, 128, 0): 2,     # Dark Green -> Low vegetation
                (0, 255, 0): 3,     # Light Green -> Tree
                (255, 0, 0): 4,     # Bright Red -> Playground
                (128, 128, 128): 5, # Gray -> Bareland (N.v.g surface)
                (0, 0, 255): 6      # Blue -> Water
            }
            
            # Create an empty mask (filled with 0s)
            mapped_arr = np.zeros((arr.shape[0], arr.shape[1]), dtype=np.uint8)
            
            # Replace colors with their corresponding class indices
            for rgb, cls_idx in color_to_class.items():
                # Find all pixels that exactly match this RGB color
                mask = np.all(arr[:, :, :3] == rgb, axis=-1)
                mapped_arr[mask] = cls_idx
                
            return mapped_arr

        # Fallback in case the image is already 2D (class indices)
        return arr.astype(np.uint8)