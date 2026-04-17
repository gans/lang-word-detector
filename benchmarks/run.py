"""
Benchmark fastText vs XLM-RoBERTa on speed and detection accuracy.

Usage:
    python benchmarks/run.py
    python benchmarks/run.py --backend fasttext
    python benchmarks/run.py --backend xlm-roberta
    python benchmarks/run.py --runs 20
"""

import argparse
import time
from statistics import mean, stdev

from lang_detector import detect_foreign_words

# ---------------------------------------------------------------------------
# Test cases — ground truth: words we expect to be flagged
# ---------------------------------------------------------------------------
TEST_CASES = [
    # --- Fully foreign strings -------------------------------------------------
    {
        "id": "full_en_in_ptbr",
        "description": "Full English sentence tested as pt-br",
        "text": "tomorrow i will go to my house",
        "extension": "pt-br",
        "expected": {"tomorrow", "will", "house"},
    },
    {
        "id": "full_ptbr_in_en",
        "description": "Full Portuguese sentence tested as en",
        "text": "amanhã eu vou para minha casa",
        "extension": "en",
        "expected": {"amanhã", "vou", "para", "minha", "casa"},
    },
    {
        "id": "full_es_in_ptbr",
        "description": "Full Spanish sentence tested as pt-br",
        "text": "mañana iré a mi casa nueva",
        "extension": "pt-br",
        "expected": {"mañana", "iré", "casa", "nueva"},
    },

    # --- Mixed strings ---------------------------------------------------------
    {
        "id": "mixed_en_in_ptbr",
        "description": "Portuguese with scattered English words",
        "text": "amanhã vou para minha house comprar alguns items",
        "extension": "pt-br",
        "expected": {"house", "items"},
    },
    {
        "id": "mixed_ptbr_in_en",
        "description": "English with scattered Portuguese words",
        "text": "tomorrow i will go to the mercado to buy some pão",
        "extension": "en",
        "expected": {"mercado", "pão"},
    },
    {
        "id": "mixed_es_in_en",
        "description": "English with scattered Spanish words",
        "text": "please click the button to download the archivo from the servidor",
        "extension": "en",
        "expected": {"archivo", "servidor"},
    },

    # --- Correct strings (expect no false positives) --------------------------
    {
        "id": "correct_ptbr",
        "description": "Clean Portuguese — expect no flags",
        "text": "clique aqui para fazer o download do arquivo",
        "extension": "pt-br",
        "expected": set(),
    },
    {
        "id": "correct_en",
        "description": "Clean English — expect no flags",
        "text": "click here to download the file from the server",
        "extension": "en",
        "expected": set(),
    },
    {
        "id": "correct_es",
        "description": "Clean Spanish — expect no flags",
        "text": "haga clic aquí para descargar el archivo del servidor",
        "extension": "es",
        "expected": set(),
    },

    # --- Edge cases ------------------------------------------------------------
    {
        "id": "short_mixed",
        "description": "Very short mixed string",
        "text": "minha house",
        "extension": "pt-br",
        "expected": {"house"},
    },
    {
        "id": "long_mixed",
        "description": "Long string with one foreign word buried in the middle",
        "text": (
            "clique aqui para acessar o painel de controle e gerenciar "
            "suas configurações de download e verificar seus arquivos "
            "recentes e também suas preferências de notificação e "
            "outras options de personalização do sistema"
        ),
        "extension": "pt-br",
        "expected": {"options"},
    },
    {
        "id": "technical_terms",
        "description": "Technical/shared words that should NOT be flagged (pt-br)",
        "text": "envie um email para confirmar o download",
        "extension": "pt-br",
        "expected": set(),
    },
]


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def score(detected: list[dict], expected: set[str]) -> dict:
    found = {r["word"].lower() for r in detected}

    if not expected and not found:
        return {"precision": 1.0, "recall": 1.0, "fp": set(), "fn": set()}

    tp = found & expected
    fp = found - expected
    fn = expected - found

    precision = len(tp) / len(found) if found else (1.0 if not expected else 0.0)
    recall    = len(tp) / len(expected) if expected else 1.0

    return {"precision": precision, "recall": recall, "fp": fp, "fn": fn}


def benchmark(backend: str, runs: int) -> list[dict]:
    print(f"\n{'─' * 60}")
    print(f"  Backend: {backend}  |  Warm-up run…")
    print(f"{'─' * 60}")

    # Warm up — model load time excluded from timing
    detect_foreign_words(TEST_CASES[0]["text"], TEST_CASES[0]["extension"], backend=backend)

    results = []
    for case in TEST_CASES:
        times = []
        detected = []
        for _ in range(runs):
            t0 = time.perf_counter()
            detected = detect_foreign_words(
                case["text"], case["extension"], backend=backend
            )
            times.append(time.perf_counter() - t0)

        s = score(detected, case["expected"])
        avg_ms = mean(times) * 1000
        std_ms = stdev(times) * 1000 if len(times) > 1 else 0.0

        results.append({
            "id":          case["id"],
            "description": case["description"],
            "avg_ms":      avg_ms,
            "std_ms":      std_ms,
            "precision":   s["precision"],
            "recall":      s["recall"],
            "fp":          s["fp"],
            "fn":          s["fn"],
            "detected":    detected,
            "expected":    case["expected"],
        })

        status = "✓" if s["precision"] == 1.0 and s["recall"] == 1.0 else "✗"
        print(
            f"  {status} [{avg_ms:6.1f}ms ±{std_ms:4.1f}]  "
            f"P={s['precision']:.0%}  R={s['recall']:.0%}  "
            f"{case['id']}"
        )
        if s["fp"]:
            print(f"      false positives : {s['fp']}")
        if s["fn"]:
            print(f"      missed          : {s['fn']}")

    return results


def print_summary(all_results: dict[str, list[dict]]):
    print(f"\n{'═' * 60}")
    print("  SUMMARY")
    print(f"{'═' * 60}")

    col = 20
    backends = list(all_results.keys())
    header = f"  {'case':<{col}}" + "".join(f"  {b:>18}" for b in backends)
    print(header)
    print(f"  {'─' * (col + 20 * len(backends))}")

    case_ids = [r["id"] for r in all_results[backends[0]]]
    for i, cid in enumerate(case_ids):
        row = f"  {cid:<{col}}"
        for b in backends:
            r = all_results[b][i]
            row += f"  {r['avg_ms']:6.1f}ms  P={r['precision']:.0%} R={r['recall']:.0%}"
        print(row)

    print(f"\n  {'avg time':<{col}}", end="")
    for b in backends:
        avg = mean(r["avg_ms"] for r in all_results[b])
        print(f"  {avg:6.1f}ms {'':>10}", end="")

    print(f"\n  {'avg precision':<{col}}", end="")
    for b in backends:
        avg = mean(r["precision"] for r in all_results[b])
        print(f"  {avg:>6.0%} {'':>12}", end="")

    print(f"\n  {'avg recall':<{col}}", end="")
    for b in backends:
        avg = mean(r["recall"] for r in all_results[b])
        print(f"  {avg:>6.0%} {'':>12}", end="")

    print()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["fasttext", "xlm-roberta", "both"], default="both")
    parser.add_argument("--runs", type=int, default=10, help="Timing runs per test case")
    args = parser.parse_args()

    backends = (
        ["fasttext", "xlm-roberta"] if args.backend == "both"
        else [args.backend]
    )

    # XLM-RoBERTa is much slower — use fewer runs by default to keep it reasonable
    ft_runs  = args.runs
    xlm_runs = max(3, args.runs // 5) if args.runs >= 5 else args.runs

    all_results = {}
    for b in backends:
        runs = xlm_runs if b == "xlm-roberta" else ft_runs
        print(f"\n  ({runs} timed runs per case)")
        all_results[b] = benchmark(b, runs)

    if len(all_results) > 1:
        print_summary(all_results)


if __name__ == "__main__":
    main()
