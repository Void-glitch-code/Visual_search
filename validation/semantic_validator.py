
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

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
    CLIP-based semantic validator.

    Reuses an existing CLIPEmbedder and caches text embeddings.
    Each image embedding is scored against cached prompt embeddings.
    """

    def __init__(self, embedder: Any):
        if embedder is None:
            raise ValueError("Embedder cannot be None.")

        self.embedder = embedder
        self.prompt_groups = get_all_prompts()

        if not isinstance(self.prompt_groups, dict) or not self.prompt_groups:
            raise ValueError("Prompt groups are missing or invalid.")

        self.group_embeddings: dict[str, np.ndarray] = {}

        for group_name, prompts in self.prompt_groups.items():
            if not isinstance(group_name, str) or not group_name:
                raise ValueError("Invalid prompt group name.")

            if not isinstance(prompts, (list, tuple)) or not prompts:
                raise ValueError(f"Prompt group '{group_name}' is empty.")

            if not all(isinstance(p, str) and p.strip() for p in prompts):
                raise ValueError(
                    f"Prompt group '{group_name}' contains invalid prompts."
                )

            embeddings = np.asarray(
                embedder.encode_texts(prompts),
                dtype=np.float32,
            )

            if embeddings.ndim != 2 or embeddings.shape[0] != len(prompts):
                raise ValueError(
                    f"Invalid text embedding shape for '{group_name}'."
                )

            if embeddings.shape[1] == 0:
                raise ValueError(
                    f"Text embeddings for '{group_name}' have zero dimensions."
                )

            if not np.all(np.isfinite(embeddings)):
                raise ValueError(
                    f"Non-finite text embeddings in '{group_name}'."
                )

            if np.any(np.linalg.norm(embeddings, axis=1) <= 1e-12):
                raise ValueError(
                    f"Zero-length text embedding in '{group_name}'."
                )

            self.group_embeddings[group_name] = embeddings

        footwear_groups = [
            key for key in self.group_embeddings
            if key.startswith("footwear_")
        ]
        non_footwear_groups = [
            key for key in self.group_embeddings
            if key.startswith("non_footwear_")
        ]

        if not footwear_groups or not non_footwear_groups:
            raise ValueError(
                "Both footwear and non-footwear prompt groups are required."
            )

        dimensions = {
            embeddings.shape[1]
            for embeddings in self.group_embeddings.values()
        }

        if len(dimensions) != 1:
            raise ValueError("Prompt embedding dimensions do not match.")

        self.embedding_dim = dimensions.pop()

        self._validate_threshold_configuration()

    @staticmethod
    def _validate_threshold_configuration() -> None:
        values = {
            "AUTO_APPROVE_THRESHOLD": AUTO_APPROVE_THRESHOLD,
            "AUTO_REJECT_THRESHOLD": AUTO_REJECT_THRESHOLD,
            "MIN_CLASS_MARGIN": MIN_CLASS_MARGIN,
        }

        # Disabled automatic decisions do not require calibrated thresholds.
        if not (ENABLE_AUTO_APPROVAL and ENABLE_AUTO_REJECTION):
            return

        for name, value in values.items():
            if value is None:
                raise ValueError(
                    f"{name} must be configured when automatic decisions "
                    "are enabled."
                )

            if not np.isfinite(value):
                raise ValueError(f"{name} must be finite.")

        if not -1.0 <= AUTO_APPROVE_THRESHOLD <= 1.0:
            raise ValueError("Approval threshold must be between -1 and 1.")

        if not -1.0 <= AUTO_REJECT_THRESHOLD <= 1.0:
            raise ValueError("Rejection threshold must be between -1 and 1.")

        if not 0.0 <= MIN_CLASS_MARGIN <= 2.0:
            raise ValueError("Class margin must be between 0 and 2.")

    def _validate_image_embedding(self, image_embedding: np.ndarray) -> np.ndarray:
        embedding = np.asarray(image_embedding, dtype=np.float32)

        if embedding.ndim != 1:
            raise ValueError("Image embedding must be a one-dimensional vector.")

        if embedding.shape[0] != self.embedding_dim:
            raise ValueError(
                f"Expected embedding dimension {self.embedding_dim}, "
                f"received {embedding.shape[0]}."
            )

        if not np.all(np.isfinite(embedding)):
            raise ValueError("Image embedding contains NaN or infinity.")

        if np.linalg.norm(embedding) <= 1e-12:
            raise ValueError("Image embedding has zero magnitude.")

        return embedding

    def score_embedding(
        self,
        image_embedding: np.ndarray,
    ) -> SemanticValidationResult:

        embedding = self._validate_image_embedding(image_embedding)

        group_scores: dict[str, float] = {}

        for group_name, text_embeddings in self.group_embeddings.items():
            similarities = np.asarray(
                self.embedder.compare_embedding_to_text(
                    embedding,
                    text_embeddings,
                ),
                dtype=np.float32,
            ).reshape(-1)

            if similarities.size != text_embeddings.shape[0]:
                raise ValueError(
                    f"Unexpected similarity count for '{group_name}'."
                )

            if not np.all(np.isfinite(similarities)):
                raise ValueError(
                    f"Non-finite similarity scores in '{group_name}'."
                )

            if np.any(similarities < -1.0001) or np.any(similarities > 1.0001):
                raise ValueError(
                    f"Similarity scores outside cosine range in '{group_name}'."
                )

            group_scores[group_name] = float(np.max(similarities))

        footwear_scores = {
            key: value for key, value in group_scores.items()
            if key.startswith("footwear_")
        }

        non_footwear_scores = {
            key: value for key, value in group_scores.items()
            if key.startswith("non_footwear_")
        }

        best_footwear_group = max(
            footwear_scores,
            key=footwear_scores.get,
        )

        best_non_footwear_group = max(
            non_footwear_scores,
            key=non_footwear_scores.get,
        )

        footwear_score = footwear_scores[best_footwear_group]
        non_footwear_score = non_footwear_scores[best_non_footwear_group]
        margin = footwear_score - non_footwear_score

        decision = "manual_review"
        reason = "automatic_decisions_disabled"

        if ENABLE_AUTO_APPROVAL and ENABLE_AUTO_REJECTION:
            if (
                footwear_score >= AUTO_APPROVE_THRESHOLD
                and margin >= MIN_CLASS_MARGIN
            ):
                decision = "approved"
                reason = "footwear_threshold_met"

            elif (
                footwear_score <= AUTO_REJECT_THRESHOLD
                and margin <= -MIN_CLASS_MARGIN
            ):
                decision = "rejected"
                reason = "non_footwear_threshold_met"

            else:
                reason = "ambiguous_score"

        return SemanticValidationResult(
            decision=decision,
            footwear_score=footwear_score,
            non_footwear_score=non_footwear_score,
            margin=margin,
            best_footwear_group=best_footwear_group,
            best_non_footwear_group=best_non_footwear_group,
            group_scores=group_scores,
            reason=reason,
        )
