from pathlib import Path
from typing import Iterable, Union

import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

ImageInput = Union[str, Path, Image.Image]


class CLIPEmbedder:
    MODEL_NAME = "openai/clip-vit-base-patch32"

    def __init__(self, model_name: str = MODEL_NAME):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.processor = CLIPProcessor.from_pretrained(model_name, use_fast=False)
        self.model = CLIPModel.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()

        self.dim: int = self.model.config.projection_dim  # 512 for ViT-B/32

    @staticmethod
    def _load(image: ImageInput) -> Image.Image:
        if isinstance(image, (str, Path)):
            with Image.open(image) as img:
                image = img.copy()
        elif not isinstance(image, Image.Image):
            raise TypeError(
                "image must be a path or PIL.Image.Image"
            )

        if image.mode in ("RGBA", "LA") or (
            image.mode == "P" and "transparency" in image.info
        ):
            image = image.convert("RGBA")
            background = Image.new(
                "RGBA", image.size, (255, 255, 255, 255)
            )
            image = Image.alpha_composite(background, image)

        return image.convert("RGB")

    def encode_images(
        self, images: Iterable[ImageInput], batch_size: int = 32
    ) -> np.ndarray:
        if batch_size<=0:
            raise ValueError("batch_size must be greater than zero")
        """Return an (N, dim) float32 array of L2-normalized embeddings."""
        images = list(images)
        chunks = []

        for start in range(0, len(images), batch_size):
            batch = [self._load(x) for x in images[start : start + batch_size]]
            inputs = self.processor(images=batch, return_tensors="pt").to(self.device)

            with torch.inference_mode():
                features = self.model.get_image_features(**inputs)

            features = torch.nn.functional.normalize(features,p=2,dim=1)
            chunks.append(features.cpu().numpy().astype(np.float32))

        if not chunks:
            return np.empty((0, self.dim), dtype=np.float32)
        return np.concatenate(chunks)

    def encode_image(self, image: ImageInput) -> np.ndarray:
        """Return a (dim,) float32 L2-normalized embedding."""
        return self.encode_images([image])[0]
    
    def compare_text(self, image: ImageInput, prompts: list[str]) -> np.ndarray:
    

        if not prompts:
            raise ValueError("At least one text prompt is required.")

        image = self._load(image)

        image_inputs = self.processor(
        images=image,
        return_tensors="pt"
        ).to(self.device)

        text_inputs = self.processor(
        text=prompts,
        return_tensors="pt",
        padding=True,
        truncation=True
    ).to(self.device)

        with torch.inference_mode():
            image_features = self.model.get_image_features(**image_inputs)
            text_features = self.model.get_text_features(**text_inputs)

        image_features = torch.nn.functional.normalize(
        image_features, p=2, dim=1
    )

        text_features = torch.nn.functional.normalize(
        text_features, p=2, dim=1
    )

        similarities = image_features @ text_features.T

        return similarities.cpu().numpy()[0]
    