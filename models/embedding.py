
from itertools import islice
from pathlib import Path
from typing import Iterable, Union

import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor


ImageInput = Union[str, Path, Image.Image]


class ImageLoadError(ValueError):
    """Raised when an input image cannot be loaded or decoded."""


class CLIPEmbedder:
    MODEL_NAME = "openai/clip-vit-base-patch32"

    def __init__(self, model_name: str = MODEL_NAME):
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.processor = CLIPProcessor.from_pretrained(
            model_name,
            use_fast=False,
        )

        self.model = CLIPModel.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()

        self.dim = self.model.config.projection_dim

        if not isinstance(self.dim, int) or self.dim <= 0:
            raise RuntimeError(
                f"Invalid CLIP projection dimension: {self.dim}"
            )

    @staticmethod
    def _load(image: ImageInput) -> Image.Image:
        """Load an image safely and return an independent RGB image."""

        if isinstance(image, (str, Path)):
            image_path = Path(image)

            try:
                with Image.open(image_path) as img:
                    image = img.copy()
            except (OSError, ValueError) as exc:
                raise ImageLoadError(
                    f"Unable to load image: {image_path}"
                ) from exc

        elif isinstance(image, Image.Image):
            image = image.copy()

        else:
            raise TypeError(
                "image must be a path or PIL.Image.Image"
            )

        if image.width <= 0 or image.height <= 0:
            image.close()
            raise ImageLoadError(
                "Image dimensions must be positive."
            )

        try:
            if image.mode in ("RGBA", "LA") or (
                image.mode == "P" and "transparency" in image.info
            ):
                rgba_image = image.convert("RGBA")
                image.close()

                background = Image.new(
                    "RGBA",
                    rgba_image.size,
                    (255, 255, 255, 255),
                )

                image = Image.alpha_composite(
                    background,
                    rgba_image,
                )
                rgba_image.close()

            rgb_image = image.convert("RGB")
            image.close()

            return rgb_image

        except (OSError, ValueError) as exc:
            image.close()
            raise ImageLoadError(
                "Unable to convert image to RGB."
            ) from exc

    def _validate_features(
        self,
        features: torch.Tensor,
        expected_rows: int,
    ) -> None:
        """Validate CLIP output before converting it to NumPy."""

        if not isinstance(features, torch.Tensor):
            raise TypeError(
                "CLIP returned an invalid feature object."
            )

        if features.ndim != 2:
            raise RuntimeError(
                f"Expected 2D features, got shape {tuple(features.shape)}"
            )

        if features.shape != (expected_rows, self.dim):
            raise RuntimeError(
                f"Expected feature shape ({expected_rows}, {self.dim}), "
                f"got {tuple(features.shape)}"
            )

        if not torch.isfinite(features).all().item():
            raise RuntimeError(
                "CLIP produced non-finite embeddings."
            )

        norms = torch.linalg.vector_norm(
            features,
            ord=2,
            dim=1,
        )

        if torch.any(norms <= 0).item():
            raise RuntimeError(
                "CLIP produced zero-length embeddings."
            )

    def encode_images(
        self,
        images: Iterable[ImageInput],
        batch_size: int = 32,
    ) -> np.ndarray:
        """
        Return an (N, dim) float32 array of L2-normalised embeddings.

        Inputs are consumed in bounded batches. Image-loading failures
        raise ImageLoadError so callers can handle them individually.
        """

        if (
            not isinstance(batch_size, int)
            or isinstance(batch_size, bool)
            or batch_size <= 0
        ):
            raise ValueError(
                "batch_size must be a positive integer."
            )

        if images is None:
            raise TypeError("images cannot be None.")

        image_iterator = iter(images)
        chunks = []

        with torch.inference_mode():
            while True:
                batch_inputs = list(
                    islice(image_iterator, batch_size)
                )

                if not batch_inputs:
                    break

                batch = []

                try:
                    for image in batch_inputs:
                        batch.append(self._load(image))

                    inputs = self.processor(
                        images=batch,
                        return_tensors="pt",
                    ).to(self.device)

                    features = self.model.get_image_features(
                        **inputs
                    )

                    features = torch.nn.functional.normalize(
                        features.float(),
                        p=2,
                        dim=1,
                    )

                    self._validate_features(
                        features,
                        expected_rows=len(batch),
                    )

                    chunks.append(
                        features.cpu().numpy().astype(
                            np.float32,
                            copy=False,
                        )
                    )

                finally:
                    for image in batch:
                        image.close()

        if not chunks:
            return np.empty(
                (0, self.dim),
                dtype=np.float32,
            )

        result = np.concatenate(chunks, axis=0)

        if not np.isfinite(result).all():
            raise RuntimeError(
                "Generated embeddings contain non-finite values."
            )

        return result.astype(np.float32, copy=False)

    def encode_image(self, image: ImageInput) -> np.ndarray:
        """Return one (dim,) float32 L2-normalised embedding."""

        return self.encode_images([image])[0]

    
    def encode_texts(self, prompts: list[str]) -> np.ndarray:
        """Encode and cache-ready normalised text embeddings."""

        if not isinstance(prompts, list) or not prompts:
            raise ValueError("prompts must be a non-empty list of strings.")

        if any(
            not isinstance(prompt, str) or not prompt.strip()
            for prompt in prompts
        ):
            raise ValueError("Every prompt must be a non-empty string.")

        text_inputs = self.processor(
            text=prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
        ).to(self.device)

        with torch.inference_mode():
            features = self.model.get_text_features(**text_inputs)

            features = torch.nn.functional.normalize(
                features.float(),
                p=2,
                dim=1,
            )

            self._validate_features(
                features,
                expected_rows=len(prompts),
            )

        return features.cpu().numpy().astype(np.float32, copy=False)

    def compare_embedding_to_text(
        self,
        image_embedding: np.ndarray,
        text_embeddings: np.ndarray,
    ) -> np.ndarray:
        """
        Compare an existing image embedding against cached text embeddings.

        Does not run the image encoder.
        """

        image_vector = np.asarray(image_embedding, dtype=np.float32)
        text_matrix = np.asarray(text_embeddings, dtype=np.float32)

        if image_vector.shape != (self.dim,):
            raise ValueError(
                f"Expected image embedding shape ({self.dim},), "
                f"got {image_vector.shape}."
            )

        if text_matrix.ndim != 2 or text_matrix.shape[1] != self.dim:
            raise ValueError(
                f"Text embeddings must have shape (N, {self.dim})."
            )

        if text_matrix.shape[0] == 0:
            raise ValueError("Text embeddings cannot be empty.")

        if not np.isfinite(image_vector).all():
            raise ValueError("Image embedding contains non-finite values.")

        if not np.isfinite(text_matrix).all():
            raise ValueError("Text embeddings contain non-finite values.")

        image_norm = np.linalg.norm(image_vector)
        text_norms = np.linalg.norm(text_matrix, axis=1)

        if image_norm <= 0 or np.any(text_norms <= 0):
            raise ValueError("Embeddings must have non-zero norms.")

        image_vector = image_vector / image_norm
        text_matrix = text_matrix / text_norms[:, np.newaxis]

        similarities = text_matrix @ image_vector

        return similarities.astype(np.float32, copy=False)

    def compare_text(
        self,
        image: ImageInput,
        prompts: list[str],
    ) -> np.ndarray:
        """Calculate cosine similarities between an image and text prompts."""

        image_embedding = self.encode_image(image)
        text_embeddings = self.encode_texts(prompts)

        return self.compare_embedding_to_text(
            image_embedding,
            text_embeddings,
        )
