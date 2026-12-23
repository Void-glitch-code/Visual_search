from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO

from PIL import Image, UnidentifiedImageError

from validation.config import (
    MAX_IMAGE_PIXELS,
    MAX_IMAGE_SIZE_MB,
    MIN_IMAGE_HEIGHT,
    MIN_IMAGE_WIDTH,
)


@dataclass(frozen=True)
class ImageQualityResult:
    valid: bool
    reason: str
    width: int | None = None
    height: int | None = None
    format: str | None = None


def check_image_quality(path) -> ImageQualityResult:
    path = str(path)
    try:
        size = __import__("os").path.getsize(path)
        if size > MAX_IMAGE_SIZE_MB * 1024 * 1024:
            return ImageQualityResult(False, "file_too_large")

        with Image.open(path) as image:
            width, height = image.size
            image_format = image.format
            if width < MIN_IMAGE_WIDTH or height < MIN_IMAGE_HEIGHT:
                return ImageQualityResult(False, "image_dimensions_too_small", width, height, image_format)
            if width * height > MAX_IMAGE_PIXELS:
                return ImageQualityResult(False, "pixel_limit_exceeded", width, height, image_format)
            image.verify()

        # Reopen and force decode; verify() alone doesn't guarantee full decode.
        with Image.open(path) as image:
            image.load()

        return ImageQualityResult(True, "ok", width, height, image_format)
    except (OSError, ValueError, UnidentifiedImageError) as exc:
        return ImageQualityResult(False, f"invalid_image:{type(exc).__name__}")
