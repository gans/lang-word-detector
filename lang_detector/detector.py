import re
from typing import Literal
from lang_detector import _fasttext, _xlmroberta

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

Backend = Literal["fasttext", "xlm-roberta"]


def _clean(token: str) -> str:
    return re.sub(r"^[^\w]+|[^\w]+$", "", token, flags=re.UNICODE)


def _predict(text: str, backend: Backend) -> tuple[str, float]:
    if backend == "fasttext":
        return _fasttext.predict(text)
    if backend == "xlm-roberta":
        return _xlmroberta.predict(text)
    raise ValueError(f"Unknown backend '{backend}'. Choose 'fasttext' or 'xlm-roberta'.")


def detect_foreign_words(
    text: str,
    extension: str,
    backend: Backend = "fasttext",
    confidence_threshold: float = 0.80,
    min_word_length: int = 4,
) -> list[dict]:
    """
    Detect words in `text` that belong to a different language than `extension`.

    Parameters
    ----------
    text                 : string to analyze
    extension            : file language tag, e.g. "pt-br", "en", "es"
    backend              : "fasttext" (default, fast, 176 langs) or
                           "xlm-roberta" (slower, more accurate, 20 langs)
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

    if backend == "xlm-roberta" and expected_lang not in _xlmroberta.SUPPORTED_LANGS:
        raise ValueError(
            f"Language '{expected_lang}' is not supported by the xlm-roberta backend. "
            f"Supported: {', '.join(sorted(_xlmroberta.SUPPORTED_LANGS))}. "
            "Use backend='fasttext' instead."
        )

    tokens = text.split()
    flagged: dict[str, dict] = {}

    full_lang, full_confidence = _predict(text, backend)

    if full_lang != expected_lang and full_confidence >= confidence_threshold:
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
        for token in tokens:
            word = _clean(token)
            if not word or len(word) < min_word_length:
                continue

            word_lang, word_confidence = _predict(word, backend)

            if word_lang != expected_lang and word_confidence >= confidence_threshold:
                key = word.lower()
                if key not in flagged or word_confidence > flagged[key]["confidence"]:
                    flagged[key] = {
                        "word": word,
                        "detected_lang": word_lang,
                        "confidence": round(word_confidence, 3),
                    }

    return list(flagged.values())
