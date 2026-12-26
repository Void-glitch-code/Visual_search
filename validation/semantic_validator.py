from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from validation.config import (
    AUTO_APPROVE_THRESHOLD,
    AUTO_REJECT_THRESHOLD,
    EMBEDDING_DIM,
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
    """CLIP semantic scorer that reuses an already-loaded embedder."""

    def __init__(self, embedder: Any):
        if embedder is None:
            raise ValueError("Embedder cannot be None.")
        self.embedder = embedder
        self.prompt_groups = get_all_prompts()
        if not isinstance(self.prompt_groups, dict) or not self.prompt_groups:
            raise ValueError("Prompt groups are missing or invalid.")

        self.group_embeddings: dict[str, np.ndarray] = {}
        for name, prompts in self.prompt_groups.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError("Invalid prompt group name.")
            if not isinstance(prompts, (list, tuple)) or not prompts:
                raise ValueError(f"Prompt group '{name}' is empty.")
            if not all(isinstance(p, str) and p.strip() for p in prompts):
                raise ValueError(f"Prompt group '{name}' contains invalid prompts.")

            vectors = np.asarray(self.embedder.encode_texts(list(prompts)), dtype=np.float32)
            if vectors.ndim != 2 or vectors.shape[0] != len(prompts):
                raise ValueError(f"Invalid text embedding shape for '{name}'.")
            if vectors.shape[1] != EMBEDDING_DIM:
                raise ValueError(
                    f"Expected {EMBEDDING_DIM}-D text embeddings; got {vectors.shape[1]}."
                )
            if not np.isfinite(vectors).all():
                raise ValueError(f"Non-finite text embeddings in '{name}'.")
            if np.any(np.linalg.norm(vectors, axis=1) <= 1e-12):
                raise ValueError(f"Zero-length text embedding in '{name}'.")
            self.group_embeddings[name] = vectors

        self.footwear_groups = [k for k in self.group_embeddings if k.startswith("footwear_")]
        self.non_footwear_groups = [
            k for k in self.group_embeddings if k.startswith("non_footwear_")
        ]
        if not self.footwear_groups or not self.non_footwear_groups:
            raise ValueError("Both footwear and non-footwear prompt groups are required.")
        self._validate_threshold_configuration()

    @staticmethod
    def _validate_threshold_configuration() -> None:
        if ENABLE_AUTO_APPROVAL != ENABLE_AUTO_REJECTION:
            raise ValueError(
                "Automatic approval and rejection must be enabled or disabled together."
            )
        if not ENABLE_AUTO_APPROVAL:
            return
        values = {
            "AUTO_APPROVE_THRESHOLD": AUTO_APPROVE_THRESHOLD,
            "AUTO_REJECT_THRESHOLD": AUTO_REJECT_THRESHOLD,
            "MIN_CLASS_MARGIN": MIN_CLASS_MARGIN,
        }
        for name, value in values.items():
            if value is None or not np.isfinite(value):
                raise ValueError(f"{name} must be finite when automation is enabled.")
        if not -1 <= AUTO_APPROVE_THRESHOLD <= 1:
            raise ValueError("AUTO_APPROVE_THRESHOLD must be in [-1, 1].")
        if not -1 <= AUTO_REJECT_THRESHOLD <= 1:
            raise ValueError("AUTO_REJECT_THRESHOLD must be in [-1, 1].")
        if not 0 < MIN_CLASS_MARGIN <= 2:
            raise ValueError("MIN_CLASS_MARGIN must be in (0, 2].")

    @staticmethod
    def _validate_embedding(image_embedding: np.ndarray) -> np.ndarray:
        try:
            vector = np.asarray(image_embedding, dtype=np.float32)
        except (TypeError, ValueError) as exc:
            raise ValueError("Image embedding must be numeric.") from exc
        if vector.ndim != 1:
            raise ValueError("Image embedding must be one-dimensional.")
        if vector.size != EMBEDDING_DIM:
            raise ValueError(
                f"Expected {EMBEDDING_DIM}-D image embedding; got {vector.size}."
            )
        if not np.isfinite(vector).all():
            raise ValueError("Image embedding contains NaN or infinity.")
        if float(np.linalg.norm(vector)) <= 1e-12:
            raise ValueError("Image embedding has zero magnitude.")
        return vector

    def score_embedding(self, image_embedding: np.ndarray) -> SemanticValidationResult:
        vector = self._validate_embedding(image_embedding)
        group_scores: dict[str, float] = {}

        for name, text_vectors in self.group_embeddings.items():
            similarities = np.asarray(
                self.embedder.compare_embedding_to_text(vector, text_vectors),
                dtype=np.float32,
            ).reshape(-1)
            if similarities.size != text_vectors.shape[0]:
                raise ValueError(f"Unexpected similarity count for '{name}'.")
            if not np.isfinite(similarities).all():
                raise ValueError(f"Non-finite similarity scores in '{name}'.")
            if np.any(similarities < -1.0001) or np.any(similarities > 1.0001):
                raise ValueError(f"Similarity outside cosine range in '{name}'.")
            # Preserve max aggregation to match the existing calibration baseline.
            group_scores[name] = float(np.max(similarities))

        footwear = {k: group_scores[k] for k in self.footwear_groups}
        non_footwear = {k: group_scores[k] for k in self.non_footwear_groups}
        best_f = max(footwear, key=footwear.get)
        best_n = max(non_footwear, key=non_footwear.get)
        f_score, n_score = footwear[best_f], non_footwear[best_n]
        margin = f_score - n_score

        decision, reason = "manual_review", "automatic_decisions_disabled"
        if ENABLE_AUTO_APPROVAL and ENABLE_AUTO_REJECTION:
            if f_score >= AUTO_APPROVE_THRESHOLD and margin >= MIN_CLASS_MARGIN:
                decision, reason = "approved", "footwear_threshold_met"
            elif f_score <= AUTO_REJECT_THRESHOLD and margin <= -MIN_CLASS_MARGIN:
                decision, reason = "rejected", "non_footwear_threshold_met"
            else:
                reason = "ambiguous_score"

        return SemanticValidationResult(
            decision=decision,
            footwear_score=f_score,
            non_footwear_score=n_score,
            margin=margin,
            best_footwear_group=best_f,
            best_non_footwear_group=best_n,
            group_scores=group_scores,
            reason=reason,
        )
