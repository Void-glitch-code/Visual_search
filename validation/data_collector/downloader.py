from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass

from PIL import Image, ImageOps, UnidentifiedImageError


@dataclass(frozen=True)
class PreparedImage:
    jpeg_bytes: bytes
    source_sha256: str
    width: int
    height: int


def prepare_image(image_bytes: bytes, max_pixels: int = 40_000_000) -> PreparedImage:
    """Verify an image and normalise it to an RGB JPEG candidate."""
    if not image_bytes:
        raise ValueError("Downloaded image is empty")

    source_sha256 = hashlib.sha256(image_bytes).hexdigest()

    try:
        with Image.open(io.BytesIO(image_bytes)) as probe:
            if probe.format not in {"JPEG", "PNG", "WEBP", "GIF"}:
                raise ValueError(f"Unsupported image format: {probe.format}")
            if probe.width <= 0 or probe.height <= 0:
                raise ValueError("Image dimensions must be positive")
            if probe.width * probe.height > max_pixels:
                raise ValueError("Image dimensions exceed the pixel safety limit")
            probe.verify()

        with Image.open(io.BytesIO(image_bytes)) as image:
            if getattr(image, "is_animated", False):
                image.seek(0)
            image = ImageOps.exif_transpose(image)
            if image.width < 256 or image.height < 256:
                raise ValueError("Image is too small; minimum dimension is 256 pixels")

            if image.mode in {"RGBA", "LA"} or (
                image.mode == "P" and "transparency" in image.info
            ):
                rgba = image.convert("RGBA")
                background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                image = Image.alpha_composite(background, rgba).convert("RGB")
            else:
                image = image.convert("RGB")

            image.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
            width, height = image.size
            output = io.BytesIO()
            image.save(output, format="JPEG", quality=90, optimize=True)
            return PreparedImage(
                jpeg_bytes=output.getvalue(),
                source_sha256=source_sha256,
                width=width,
                height=height,
            )
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"Downloaded content is not a decodable image: {exc}") from exc
