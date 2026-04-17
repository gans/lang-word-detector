from pathlib import Path
import fasttext
import fasttext.util

fasttext.FastText.eprint = lambda x: None

_MODEL_PATH = Path(__file__).parent / "lid.176.bin"
_model = None


def load():
    global _model
    if _model is None:
        if not _MODEL_PATH.exists():
            raise FileNotFoundError(
                f"fastText model not found at {_MODEL_PATH}.\n"
                "Download it with:\n"
                "  curl -L https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin"
                f" -o {_MODEL_PATH}"
            )
        _model = fasttext.load_model(str(_MODEL_PATH))
    return _model


def predict(text: str) -> tuple[str, float]:
    model = load()
    labels, probs = model.predict(text, k=1)
    lang = labels[0].replace("__label__", "")
    return lang, float(probs[0])
