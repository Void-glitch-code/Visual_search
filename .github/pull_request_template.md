## Summary

This PR prepares the CLIP embedding pipeline for large-scale image processing using the UT Zappos50K footwear dataset (50,025 images).

The focus is on validating batched image embedding generation, ensuring consistent 512-dimensional normalized feature vectors, and establishing a reliable foundation for large-scale visual similarity retrieval.

## Changes

- Added batched image encoding using the pretrained `openai/clip-vit-base-patch32` model.
- Added CUDA/CPU device selection for hardware-accelerated inference.
- Implemented L2 normalization for generated image embeddings.
- Added support for empty input batches.
- Added batch-size validation.
- Improved image loading and handling of transparent images.
- Added automated tests for embedding shape, data type, normalization, empty batches and invalid batch sizes.

## Dataset

- Dataset: UT Zappos50K
- Total images: 50,025
- Categories: Boots, Sandals, Shoes and Slippers
- Embedding dimension: 512
- Initial batch size: 32

## Testing

Automated tests currently verify:

- Correct embedding output shape.
- Float32 embedding data type.
- L2 normalization.
- Empty batch handling.
- Invalid batch-size handling.

Current test status:
- Similarity tests: 4/4 passed.
- Embedding tests: 4/4 passed.
- Total: 8/8 passed.

## Next Steps

- Implement resumable dataset-wide embedding generation.
- Validate embedding generation on an initial 500-image subset.
- Process the complete UT Zappos50K dataset.
- Evaluate retrieval performance across all four categories.
- Integrate persistent vector storage using PostgreSQL and pgvector.

## Scope

This PR focuses on embedding pipeline preparation and automated testing. Full-dataset indexing, retrieval evaluation and vector database integration are subsequent development tasks.