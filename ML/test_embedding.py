from pathlib import Path

from embedding import CLIPEmbedder


IMAGE_PATH = Path("../data/raw/image3.jpg")


embedder = CLIPEmbedder()

embedding = embedder.encode_image(IMAGE_PATH)

print("Embedding shape:", embedding.shape)
print("Embedding dtype:", embedding.dtype)
print("First 5 values:", embedding[:5])