
"""
Prompt definitions for the Visual Search semantic validator.

The validator uses the existing CLIP model to compare image
embeddings against these text descriptions.
"""

FOOTWEAR_PROMPTS = {
    "product": [
        "A product photograph of a pair of shoes.",
        "A pair of sneakers displayed for sale.",
        "A product photograph of leather boots.",
        "A pair of sandals displayed on a plain background.",
        "A product photograph of slippers.",
        "A close-up photograph of footwear.",
        "A pair of formal dress shoes.",
        "A pair of athletic running shoes.",
    ],

    "worn": [
        "A photograph of a person wearing shoes.",
        "A person wearing sneakers on their feet.",
        "A photograph showing boots being worn.",
        "A person walking while wearing sandals.",
        "A close-up photograph of feet wearing footwear.",
        "A photograph of a person wearing athletic shoes.",
    ],

    "lifestyle": [
        "A lifestyle photograph featuring visible footwear.",
        "A street fashion photograph showing a person's shoes.",
        "A photograph of someone walking outdoors wearing shoes.",
        "A lifestyle photograph featuring sneakers.",
        "A photograph of hiking boots being worn outdoors.",
        "A fashion photograph where footwear is clearly visible.",
    ],

    "mixed": [
        "A photograph of shoes alongside other objects.",
        "A photograph showing footwear with clothing and accessories.",
        "A fashion photograph with shoes clearly visible among other items.",
        "A photograph of sneakers alongside a bag.",
        "A photograph of boots displayed with clothing.",
        "A scene containing footwear and other everyday objects.",
    ],
}


NON_FOOTWEAR_PROMPTS = {
    "people": [
        "A portrait photograph of a person.",
        "A photograph of a person's face.",
        "A group photograph of several people.",
        "A photograph of a person sitting without visible footwear.",
        "A photograph of a person standing without visible shoes.",
    ],

    "objects": [
        "A product photograph of a laptop computer.",
        "A product photograph of a smartphone.",
        "A photograph of a chair or furniture.",
        "A photograph of a handbag.",
        "A photograph of a glass bottle.",
        "A photograph of electronic devices.",
        "A still life photograph of everyday objects.",
    ],

    "scenes": [
        "A photograph of a natural landscape.",
        "A photograph of a mountain range.",
        "A photograph of a city skyline.",
        "A photograph of a building or architectural structure.",
        "A photograph of a forest or river.",
        "A photograph of a street or urban environment.",
    ],

    "food_animals": [
        "A photograph of food served on a plate.",
        "A photograph of fruit and vegetables.",
        "A photograph of a dog.",
        "A photograph of a cat.",
        "A photograph of a wild animal.",
        "A photograph of birds or other wildlife.",
    ],
}


def get_all_prompts() -> dict[str, list[str]]:
    """
    Return flattened prompt groups for semantic comparison.

    Keys represent semantic categories.
    Values contain the text prompts for each category.
    """

    prompts = {}

    for category, descriptions in FOOTWEAR_PROMPTS.items():
        prompts[f"footwear_{category}"] = descriptions

    for category, descriptions in NON_FOOTWEAR_PROMPTS.items():
        prompts[f"non_footwear_{category}"] = descriptions

    return prompts


def get_footwear_prompts() -> list[str]:
    """Return all footwear prompts."""
    return [
        prompt
        for prompts in FOOTWEAR_PROMPTS.values()
        for prompt in prompts
    ]


def get_non_footwear_prompts() -> list[str]:
    """Return all non-footwear prompts."""
    return [
        prompt
        for prompts in NON_FOOTWEAR_PROMPTS.values()
        for prompt in prompts
    ]
