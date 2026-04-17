# lang-word-detector

A Python library that detects words from the wrong language inside localization files.

Given a string and a language extension (e.g. `pt-br`, `en`, `es`), it returns every word that appears to belong to a different language — useful for catching untranslated strings in `.json`, `.md`, `.po`, or any other i18n file format.

## How it works

It uses [fastText](https://fasttext.cc/docs/en/language-identification.html)'s pre-trained language identification model (`lid.176.bin`, 176 languages). Detection runs in two stages:

1. **Full string** — if the entire string is classified as the wrong language, all meaningful words are flagged.
2. **Word by word** — if the string is mixed, each word is checked individually to find the foreign outliers.

## Installation

```bash
pip install lang-detector
```

Or from source:

```bash
git clone https://github.com/your-username/lang-word-detector
cd lang-word-detector
pip install -e .
```

### Download the fastText model

The model file is required but not bundled (1.2 GB). Place it inside the package folder:

```bash
curl -L https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin \
     -o lang_detector/lid.176.bin
```

## Usage

```python
from lang_detector import detect_foreign_words

# Mixed string — only the foreign word is flagged
detect_foreign_words("amanhã vou para minha house", "pt-br")
# → [{"word": "house", "detected_lang": "en", "confidence": 0.923}]

# Fully wrong language — all words are flagged
detect_foreign_words("tomorrow i will go to my house", "pt-br")
# → [
#     {"word": "tomorrow", "detected_lang": "en", "confidence": 0.998},
#     {"word": "will",     "detected_lang": "en", "confidence": 0.998},
#     {"word": "house",    "detected_lang": "en", "confidence": 0.998},
#     ...
#   ]

# Correct language — empty list
detect_foreign_words("amanhã vou para minha casa", "pt-br")
# → []
```

### Parameters

| Parameter | Default | Description |
|---|---|---|
| `text` | — | String to analyze |
| `extension` | — | Language tag from the filename, e.g. `"pt-br"`, `"en"`, `"es"` |
| `confidence_threshold` | `0.80` | Minimum confidence to flag a word (0–1) |
| `min_word_length` | `4` | Skip words shorter than this to reduce noise |

Tune `confidence_threshold` to trade off precision vs. recall for your strings. Start at `0.80` and lower it if real issues are being missed.

### Supported language extensions

| Extension | Language |
|---|---|
| `pt`, `pt-br` | Portuguese |
| `en`, `en-us`, `en-gb` | English |
| `es`, `es-es`, `es-mx` | Spanish |
| `fr` | French |
| `de` | German |
| `it` | Italian |
| `ja` | Japanese |
| `zh`, `zh-cn`, `zh-tw` | Chinese |
| `ko` | Korean |
| `ru` | Russian |
| `ar` | Arabic |
| `nl` | Dutch |
| `pl` | Polish |
| `tr` | Turkish |
| `sv` | Swedish |
| `da` | Danish |
| `fi` | Finnish |
| `no`, `nb` | Norwegian |

Missing a language? Add it to `EXTENSION_TO_LANG` in [`lang_detector/detector.py`](lang_detector/detector.py) using any [ISO 639-1 code](https://en.wikipedia.org/wiki/List_of_ISO_639-1_codes) that fastText supports.

## Requirements

- Python 3.10+
- `fasttext-wheel`
- `numpy<2` (fastText is not yet compatible with NumPy 2.x)

## License

Apache 2.0
