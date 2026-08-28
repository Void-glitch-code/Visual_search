from pathlib import Path
from typing import Union

import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor


class CLIPEmbedder:

    def __init__(self):
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        model_name = "openai/clip-vit-base-patch32"

        self.processor = CLIPProcessor.from_pretrained(
            model_name,
            use_fast=True)
        self.model = CLIPModel.from_pretrained(model_name)

        self.model.to(self.device)
        self.model.eval()

    def encode_image(
        self,
        image: Union[str, Path, Image.Image]
    ) -> np.ndarray:

        if isinstance(image, (str, Path)):
            image = Image.open(image).convert("RGB")

        elif isinstance(image, Image.Image):
            image = image.convert("RGB")

        else:
            raise TypeError(
                "image must be a path or PIL.Image.Image"
            )

        inputs = self.processor(
            images=image,
            return_tensors="pt"
        )

        inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
        }

        with torch.inference_mode():
            features = self.model.get_image_features(**inputs)

        features = features / features.norm(
            dim=-1,
            keepdim=True
        )

        return (
            features
            .squeeze(0)
            .cpu()
            .numpy()
            .astype(np.float32)
        )