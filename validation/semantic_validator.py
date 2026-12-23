
from dataclasses import dataclass
from typing import Optional

import numpy as np

from validation.config import (
    FOOTWEAR_SCORE_THRESHOLD,
    MIN_SCORE_MARGIN,
)
from validation.prompts import (
    FOOTWEAR_PROMPTS,
    NON_FOOTWEAR_PROMPTS,
)


@dataclass(frozen=True)
class SemanticValidationResult:
    footwear_score: float
    non_footwear_score: float
    score_margin: float
    accepted: Optional[bool]


class SemanticValidator:
    """
    Zero-shot footwear validator using an existing CLIPEmbedder.

    Text embeddings are generated once during initialisation.
    Image embeddings are supplied by the caller, avoiding duplicate
    image encoder inference.
    """

    def __init__(self, embedder):
        self.embedder = embedder

        all_prompts = FOOTWEAR_PROMPTS + NON_FOOTWEAR_PROMPTS

        text_embeddings = embedder.encode_texts(all_prompts)

        footwear_count = len(FOOTWEAR_PROMPTS)

        self.footwear_embeddings = text_embeddings[:footwear_count]
        self.non_footwear_embeddings = text_embeddings[footwear_count:]

    def validate_embedding(
        self,
        image_embedding: np.ndarray,
    ) -> SemanticValidationResult:

        footwear_similarities = (
            self.embedder.compare_embedding_to_text(
                image_embedding,
                self.footwear_embeddings,
            )
        )

        non_footwear_similarities = (
            self.embedder.compare_embedding_to_text(
                image_embedding,
                self.non_footwear_embeddings,
            )
        )

        footwear_score = float(np.max(footwear_similarities))
        non_footwear_score = float(np.max(non_footwear_similarities))

        score_margin = footwear_score - non_footwear_score

        accepted = None

        if (
            FOOTWEAR_SCORE_THRESHOLD is not None
            and MIN_SCORE_MARGIN is not None
        ):
            accepted = (
                footwear_score >= FOOTWEAR_SCORE_THRESHOLD
                and score_margin >= MIN_SCORE_MARGIN
            )

        return SemanticValidationResult(
            footwear_score=footwear_score,
            non_footwear_score=non_footwear_score,
            score_margin=score_margin,
            accepted=accepted,
        )
