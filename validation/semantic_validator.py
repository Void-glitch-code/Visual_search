from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from validation.config import (
    AUTO_APPROVE_THRESHOLD,
    AUTO_REJECT_THRESHOLD,
    ENABLE_AUTO_APPROVAL,
    ENABLE_AUTO_REJECTION,
    MIN_CLASS_MARGIN,
)
from validation.prompts import get_all_prompts


@dataclass(frozen=True)
class SemanticValidationResult:
    decision: str
    footwear_score: float
    non_footwear_score: float
    margin: float
    best_footwear_group: str
    best_non_footwear_group: str
    group_scores: dict[str, float]
    reason: str


class SemanticValidator:
    """
    CLIP semantic scorer using an already-loaded CLIPEmbedder.
    Text features are computed once. Each candidate image is encoded once
    by the caller, then compared with cached text features.
    """

    def __init__(self, embedder):
        self.embedder = embedder
        self.prompt_groups = get_all_prompts()
        self.group_embeddings: dict[str, np.ndarray] = {}
        for group_name, prompts in self.prompt_groups.items():
            self.group_embeddings[group_name] = embedder.encode_texts(prompts)

    def score_embedding(self, image_embedding: np.ndarray) -> SemanticValidationResult:
        group_scores: dict[str, float] = {}
        for group_name, text_embeddings in self.group_embeddings.items():
            similarities = self.embedder.compare_embedding_to_text(
                image_embedding, text_embeddings
            )
            group_scores[group_name] = float(np.max(similarities))

        footwear_scores = {
            key: value for key, value in group_scores.items()
            if key.startswith("footwear_")
        }
        non_scores = {
            key: value for key, value in group_scores.items()
            if key.startswith("non_footwear_")
        }

        best_footwear_group = max(footwear_scores, key=footwear_scores.get)
        best_non_group = max(non_scores, key=non_scores.get)
        footwear_score = footwear_scores[best_footwear_group]
        non_score = non_scores[best_non_group]
        margin = footwear_score - non_score

        # No uncalibrated auto decision. Thresholds must be calibrated first.
        decision = "manual_review"
        reason = "thresholds_not_calibrated"
        if (
            ENABLE_AUTO_APPROVAL
            and ENABLE_AUTO_REJECTION
            and AUTO_APPROVE_THRESHOLD is not None
            and AUTO_REJECT_THRESHOLD is not None
            and MIN_CLASS_MARGIN is not None
        ):
            if footwear_score >= AUTO_APPROVE_THRESHOLD and margin >= MIN_CLASS_MARGIN:
                decision, reason = "approved", "footwear_threshold_met"
            elif footwear_score <= AUTO_REJECT_THRESHOLD and margin <= -MIN_CLASS_MARGIN:
                decision, reason = "rejected", "non_footwear_threshold_met"
            else:
                reason = "ambiguous_score"

        return SemanticValidationResult(
            decision=decision,
            footwear_score=footwear_score,
            non_footwear_score=non_score,
            margin=margin,
            best_footwear_group=best_footwear_group,
            best_non_footwear_group=best_non_group,
            group_scores=group_scores,
            reason=reason,
        )
