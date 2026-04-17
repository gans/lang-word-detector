# lang-word-detector

A Python library that detects words from the wrong language inside localization files.

Given a string and a language extension (e.g. `pt-br`, `en`, `es`), it returns every word that appears to belong to a different language — useful for catching untranslated strings in `.json`, `.md`, `.po`, or any other i18n file format.

## Backends

The library supports two detection backends. Choose based on your needs:

### fastText (default)

- **Speed:** ~1M strings/sec, no GPU needed
- **Languages:** 176
- **Model size:** 1.2 GB (downloaded separately)
- **Best for:** CI pipelines, large files, languages outside the 20 that XLM-RoBERTa covers

### XLM-RoBERTa

- **Speed:** 8–190ms per string (transformer inference), GPU recommended for large volumes
- **Languages:** 20 (see table below)
- **Model size:** ~1.1 GB (downloaded automatically from HuggingFace on first use)
- **Best for:** when recall matters more than precision and you can tolerate false positives

**Rule of thumb:** start with `fasttext`. It is faster and more precise. Use `xlm-roberta` if you need higher recall and are willing to review more false positives manually.

## Installation

```bash
pip install lang-detector
```

For the XLM-RoBERTa backend:

```bash
pip install "lang-detector[xlm-roberta]"
```

From source:

```bash
git clone https://github.com/your-username/lang-word-detector
cd lang-word-detector
pip install -e .
# or with XLM-RoBERTa support:
pip install -e ".[xlm-roberta]"
```

### Download the fastText model

The model file is required for the fastText backend but not bundled (1.2 GB). Place it inside the package folder:

```bash
curl -L https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin \
     -o lang_detector/lid.176.bin
```

The XLM-RoBERTa model downloads automatically from HuggingFace on first use.

## Usage

```python
from lang_detector import detect_foreign_words

# Default: fastText backend
detect_foreign_words("amanhã vou para minha house", "pt-br")
# → [{"word": "house", "detected_lang": "en", "confidence": 0.923}]

# XLM-RoBERTa backend — better for short/ambiguous strings
detect_foreign_words("amanhã vou para minha house", "pt-br", backend="xlm-roberta")
# → [{"word": "house", "detected_lang": "en", "confidence": 0.991}]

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
| `backend` | `"fasttext"` | `"fasttext"` or `"xlm-roberta"` |
| `confidence_threshold` | `0.80` | Minimum confidence to flag a word (0–1) |
| `min_word_length` | `4` | Skip words shorter than this to reduce noise |

Tune `confidence_threshold` to trade off precision vs. recall. Start at `0.80` and lower it if real issues are being missed.

## Supported languages

### fastText — 176 languages

See the full list at [fasttext.cc](https://fasttext.cc/docs/en/language-identification.html).

### XLM-RoBERTa — 20 languages

| Code | Language | Code | Language |
|---|---|---|---|
| `ar` | Arabic | `ja` | Japanese |
| `bg` | Bulgarian | `nl` | Dutch |
| `de` | German | `pl` | Polish |
| `el` | Greek | `pt` | Portuguese |
| `en` | English | `ru` | Russian |
| `es` | Spanish | `sw` | Swahili |
| `fr` | French | `th` | Thai |
| `hi` | Hindi | `tr` | Turkish |
| `it` | Italian | `ur` | Urdu |
| `vi` | Vietnamese | `zh` | Chinese |

### File extension mapping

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
| `ko` | Korean (fastText only) |
| `ru` | Russian |
| `ar` | Arabic |
| `nl` | Dutch |
| `pl` | Polish |
| `tr` | Turkish |
| `sv` | Swedish (fastText only) |
| `da` | Danish (fastText only) |
| `fi` | Finnish (fastText only) |
| `no`, `nb` | Norwegian (fastText only) |

Missing a language or extension? Add it to `EXTENSION_TO_LANG` in [`lang_detector/detector.py`](lang_detector/detector.py).

## Benchmark results

Measured on 12 test cases (full foreign strings, mixed strings, correct strings, edge cases) across pt-br, en, and es. Run `python benchmarks/run.py` to reproduce.

| | fastText | XLM-RoBERTa |
|---|---|---|
| **Avg time per call** | ~0.0 ms | ~52 ms |
| **Avg precision** | 75% | 50% |
| **Avg recall** | 71% | 88% |

### What each backend gets wrong

**fastText** tends to **miss** words that are:
- Short or common across languages (`vou`, `iré`)
- Accented (`pão`) — character n-grams don't always capture diacritics reliably
- Borrowed terms that appear in both languages (`items`, `servidor`)

**XLM-RoBERTa** tends to produce **false positives** on:
- Words that exist in multiple languages (`clique`, `click`, `servidor`, `envie`)
- Strings where the word-by-word pass fires on clearly correct words in the surrounding context

### Practical guidance

| Scenario | Recommended backend |
|---|---|
| CI pipeline / large file scan | `fasttext` |
| Need to catch as many issues as possible, will review manually | `xlm-roberta` |
| Language not in XLM-RoBERTa's 20 (e.g. `ko`, `sv`, `fi`) | `fasttext` |
| Short strings (< 5 words) | `xlm-roberta` |
| Mixed strings with long correct context | `fasttext` |

Both backends share the same failure cases: very short words (filtered by `min_word_length`), accented characters in isolation, and words borrowed across languages with no good disambiguation signal.

## Requirements

- Python 3.10+
- `fasttext-wheel`
- `numpy<2` (fastText is not yet compatible with NumPy 2.x)
- `transformers>=4.30` + `torch` (optional, XLM-RoBERTa backend only)

## License

Apache 2.0
