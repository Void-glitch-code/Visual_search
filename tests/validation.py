from PIL import Image

from models.embedding import CLIPEmbedder
from models.validator import FootwearInputValidator


def main():

    embedder = CLIPEmbedder()
    validator = FootwearInputValidator(embedder)

    test_images = {
        "Website": "tests/test_images/WEBSITE.jpeg",
        "Boots": "tests/test_images/BOOTS.jpeg",
        "Sneakers": "tests/test_images/SNEAKERS.jpeg",
        "Sandals": "tests/test_images/SANDALS.jpeg",
    }

    for name, path in test_images.items():

        image = Image.open(path).convert("RGB")

        result = validator.validate(image)

        print(f"\n{name}")
        print(f"Score: {result['footwear_score']:.4f}")
        print(f"Threshold: {result['threshold']}")
        print(
            "Decision:",
            "ACCEPT" if result["accepted"] else "REJECT"
        )


if __name__ == "__main__":
    main()