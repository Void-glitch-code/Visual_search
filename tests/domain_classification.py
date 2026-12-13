from PIL import Image

from models.embedding import CLIPEmbedder


def test_text_comparison():

    embedder = CLIPEmbedder()

    image = Image.open("C:/Users/YusheY/Downloads/images (4).jpeg")
    prompts = [
    "A photograph of sneakers.",
    "A photograph of formal shoes.",
    "A photograph of sandals.",
    "A photograph of boots.",
    "A photograph of slippers.",
    "A photograph of high heels.",
    "A photograph of footwear.",
    "A screenshot of a website.",
    "A screenshot of a mobile application.",
    "A photograph of a landscape.",
    "A photograph of a vehicle.",
    "A photograph of a person.",
    "A photograph of food.",
]

    
    scores = embedder.compare_text(image, prompts)

    for prompt, score in zip(prompts, scores):
        print(f"{prompt}: {score:.4f}")


if __name__ == "__main__":
    test_text_comparison()