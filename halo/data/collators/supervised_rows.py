"""CPU row indices for loss-only vocabulary projection and unpadded-mask hints, avoiding per-step GPU syncs."""

from collections.abc import Callable
from dataclasses import dataclass

import torch

from halo.kernels.logprobs import LABEL_IGNORE_INDEX, shift_labels_left

SUPERVISED_ROWS_KEY = "supervised_rows"
# Collator-computed hint ``((batch, seq), no_position_ids)`` for an all-ones 2D ``attention_mask`` on CPU.
UNPADDED_MASK_KEY = "gemma4_unpadded_mask"


@dataclass
class SupervisedRowsCollator:
    collator: Callable
    include_unpadded_mask: bool = False

    @property
    def required_dataset_columns(self):
        return getattr(self.collator, "required_dataset_columns", ())

    def __call__(self, features):
        batch = self.collator(features)
        labels = batch.get("labels")
        if labels is not None and labels.ndim == 2 and labels.device.type == "cpu":
            shifted = batch.get("shift_labels")
            targets = shift_labels_left(labels) if shifted is None else shifted
            batch[SUPERVISED_ROWS_KEY] = (targets.flatten() != LABEL_IGNORE_INDEX).nonzero().flatten()
        if self.include_unpadded_mask:
            mask = batch.get("attention_mask")
            if isinstance(mask, torch.Tensor) and mask.ndim == 2 and mask.device.type == "cpu" and bool(mask.all()):
                batch[UNPADDED_MASK_KEY] = ((mask.shape[0], mask.shape[1]), batch.get("position_ids") is None)
        return batch
