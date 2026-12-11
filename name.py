"""Life-stage text prompt generator for 15-class agricultural pest classification."""

candidate_stage = ["adult", "larva", "pupa", "egg"]

candidate_labels = [
    "Western Corn Rootworms",
    "Citrus Canker",
    "Fruit Flies",
    "Africanized Honey Bees (Killer Bees)",
    "Aphids",
    "Colorado Potato Beetles",
    "Thrips",
    "Corn Earworms",
    "Fall Armyworms",
    "Corn Borers",
    "Cabbage Loopers",
    "Brown Marmorated Stink Bugs",
    "Spider Mites",
    "Tomato Hornworms",
    "Armyworms",
]


def build_text_prompts():
    """Return a deterministic list of 57 life-stage prompts across the 15 pest classes."""
    prompts = []
    for label in candidate_labels:
        if label == "Citrus Canker":
            prompts.append(f"a photo of {label}")
        else:
            for stage in candidate_stage:
                prompts.append(f"a photo of {stage} {label}")
    return prompts


text_prompts = build_text_prompts()

if __name__ == "__main__":
    print(f"Generated {len(text_prompts)} text prompts. First 5 examples:")
    for i, prompt in enumerate(text_prompts[:5], 1):
        print(f"{i}. {prompt}")
