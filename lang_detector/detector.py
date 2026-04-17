import re
from pathlib import Path
import fasttext
import fasttext.util
fasttext.FastText.eprint = lambda x: None

_MODEL_PATH = Path(__file__).parent / "lid.176.bin"

EXTENSION_TO_LANG = {
    "pt-br": "pt", "pt":    "pt",
    "en":    "en", "en-us": "en", "en-gb": "en",
    "es":    "es", "es-es": "es", "es-mx": "es",
    "fr":    "fr",
    "de":    "de",
    "it":    "it",
    "ja":    "ja",
    "zh":    "zh", "zh-cn": "zh", "zh-tw": "zh",
    "ko":    "ko",
    "ru":    "ru",
    "ar":    "ar",
    "nl":    "nl",
    "pl":    "pl",
    "tr":    "tr",
    "sv":    "sv",
    "da":    "da",
    "fi":    "fi",
    "no":    "no", "nb":    "no",
}

_model = None


def _get_model() -> fasttext.FastText._FastText:
    global _model
    if _model is None:
        if not _MODEL_PATH.exists():
            raise FileNotFoundError(
                f"fastText model not found at {_MODEL_PATH}.\n"
                "Download it with:\n"
                "  curl -L https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin -o lid.176.bin\n"
                f"and place it in {_MODEL_PATH.parent}"
            )
        _model = fasttext.load_model(str(_MODEL_PATH))
    return _model


def _clean(token: str) -> str:
    return re.sub(r"^[^\w]+|[^\w]+$", "", token, flags=re.UNICODE)


def detect_foreign_words(
    text: str,
    extension: str,
    confidence_threshold: float = 0.80,
    min_word_length: int = 4,
) -> list[dict]:
    """
    Detect words in `text` that belong to a different language than `extension`.

    Parameters
    ----------
    text                 : string to analyze
    extension            : file language tag, e.g. "pt-br", "en", "es"
    confidence_threshold : minimum confidence to flag a word (0–1), default 0.80
    min_word_length      : skip words shorter than this to reduce noise, default 4

    Returns
    -------
    list of {"word": str, "detected_lang": str, "confidence": float}
    """
    ext = extension.lstrip(".").lower()
    expected_lang = EXTENSION_TO_LANG.get(ext)
    if not expected_lang:
        raise ValueError(
            f"Unknown extension '{extension}'. "
            f"Supported: {', '.join(EXTENSION_TO_LANG)}"
        )

    model = _get_model()
    tokens = text.split()
    flagged: dict[str, dict] = {}

    # Check the full string first — fastText is far more accurate on sentences
    full_labels, full_probs = model.predict(text, k=1)
    full_lang = full_labels[0].replace("__label__", "")
    full_confidence = float(full_probs[0])

    if full_lang != expected_lang and full_confidence >= confidence_threshold:
        # Entire string is in the wrong language — flag every meaningful word
        for token in tokens:
            word = _clean(token)
            if not word or len(word) < min_word_length:
                continue
            key = word.lower()
            flagged[key] = {
                "word": word,
                "detected_lang": full_lang,
                "confidence": round(full_confidence, 3),
            }
    else:
        # Mixed string — check word by word to find foreign outliers
        for token in tokens:
            word = _clean(token)
            if not word or len(word) < min_word_length:
                continue

            labels, probs = model.predict(word, k=1)
            detected_lang = labels[0].replace("__label__", "")
            confidence = float(probs[0])

            if detected_lang != expected_lang and confidence >= confidence_threshold:
                key = word.lower()
                if key not in flagged or confidence > flagged[key]["confidence"]:
                    flagged[key] = {
                        "word": word,
                        "detected_lang": detected_lang,
                        "confidence": round(confidence, 3),
                    }

    return list(flagged.values())
