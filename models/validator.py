
import numpy as np
import torch

from models.embedding import CLIPEmbedder


class FootwearInputValidator:

    FOOTWEAR_PROMPTS = [
        "A photograph of sneakers.",
        "A photograph of formal shoes.",
        "A photograph of sandals.",
        "A photograph of boots.",
        "A photograph of slippers.",
        "A photograph of high heels.",
        "A photograph of footwear.",
    ]

    def __init__(
        self,
        embedder: CLIPEmbedder,
        threshold: float = 0.19
    ):
        self.embedder = embedder
        self.threshold = threshold

        # Tokenise footwear prompts and move them to the model device.
        text_inputs = self.embedder.processor(
            text=self.FOOTWEAR_PROMPTS,
            return_tensors="pt",
            padding=True,
            truncation=True
        ).to(self.embedder.device)

        # Generate and cache text embeddings.
        with torch.inference_mode():
            text_features = self.embedder.model.get_text_features(
                **text_inputs
            )

            text_features = torch.nn.functional.normalize(
                text_features,
                p=2,
                dim=1
            )

        self.text_embeddings = (
            text_features.cpu().numpy().astype(np.float32)
        )

    def validate(self, image):
        """
        Determine whether an image is suitable for footwear search.

        Returns the decision, relevance score, threshold and image embedding.
        """

        # Generate image embedding using the existing CLIP model.
        embedding = self.embedder.encode_image(image)

        # Compare image embedding against cached footwear embeddings.
        similarities = embedding @ self.text_embeddings.T

        # Calculate average footwear relevance.
        footwear_score = float(np.mean(similarities))

        accepted = footwear_score >= self.threshold

        return {
            "accepted": accepted,
            "footwear_score": footwear_score,
            "threshold": self.threshold,
            "embedding": embedding
        }
