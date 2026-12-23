
import numpy as np

from src.preprocessing import _validate_embeddings


def main():
    rng = np.random.default_rng(42)

    valid = rng.random((4, 512), dtype=np.float32)
    valid /= np.linalg.norm(valid, axis=1, keepdims=True)

    result = _validate_embeddings(valid, 4, 512)
    print("Valid matrix:", result.shape, "PASSED")

    cases = [
        (
            "Wrong rows",
            np.zeros((3, 512), dtype=np.float32),
            4,
            512,
        ),
        (
            "Wrong dimensions",
            np.zeros((4, 256), dtype=np.float32),
            4,
            512,
        ),
        (
            "NaN values",
            np.full((4, 512), np.nan, dtype=np.float32),
            4,
            512,
        ),
        (
            "Zero vectors",
            np.zeros((4, 512), dtype=np.float32),
            4,
            512,
        ),
        (
            "Unnormalised vectors",
            np.ones((4, 512), dtype=np.float32),
            4,
            512,
        ),
    ]

    for name, array, rows, dimension in cases:
        try:
            _validate_embeddings(array, rows, dimension)
            print(f"{name}: FAILED — invalid input accepted")
        except (ValueError, TypeError):
            print(f"{name}: PASSED — invalid input rejected")


if __name__ == "__main__":
    main()
