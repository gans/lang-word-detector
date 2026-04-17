_pipeline = None

# Languages supported by papluca/xlm-roberta-base-language-detection
SUPPORTED_LANGS = {
    "ar", "bg", "de", "el", "en", "es", "fr", "hi",
    "it", "ja", "nl", "pl", "pt", "ru", "sw", "th",
    "tr", "ur", "vi", "zh",
}

_MODEL_ID = "papluca/xlm-roberta-base-language-detection"


def load():
    global _pipeline
    if _pipeline is None:
        try:
            from transformers import pipeline
        except ImportError:
            raise ImportError(
                "transformers is required for the xlm-roberta backend.\n"
                "Install it with: pip install lang-detector[xlm-roberta]"
            )
        _pipeline = pipeline(
            "text-classification",
            model=_MODEL_ID,
            truncation=True,
            max_length=512,
        )
    return _pipeline


def predict(text: str) -> tuple[str, float]:
    pipe = load()
    result = pipe(text)[0]
    return result["label"], float(result["score"])
