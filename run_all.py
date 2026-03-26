"""
run_all.py — Master script. Runs the entire project end-to-end.
Usage: python run_all.py
"""
import os
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import RESULTS_DIR
from utils.logger import get_logger

logger = get_logger("run_all")

STEPS = [
    ("STEP 1 — Data Download",        "data.downloader",             "main"),
    ("STEP 2 — Preprocessing",         "preprocessing.preprocess",    "main"),
    ("STEP 3 — Train",                 "training.train",              "main"),
    ("STEP 4 — Evaluate",              "evaluation.truly_real_asr",   "main"),
    ("STEP 5 — Error Analysis",        "analysis.error_analysis",     "main"),
    ("STEP 6 — Cleanup Pipeline",      "cleanup_pipeline",            "main"),
    ("STEP 7 — Spelling Check",        "spelling_check",              "main"),
    ("STEP 8 — Lattice WER",           "lattice_wer",                 "main"),
]

FINAL_FILES = [
    ("outputs/results/wer_comparison.csv",          "WER comparison table"),
    ("outputs/results/error_taxonomy.md",           "Error taxonomy report"),
    ("outputs/results/error_samples_25.csv",        "25 error samples"),
    ("outputs/results/before_after_fix.csv",        "Before/after fix"),
    ("outputs/results/cleanup_examples.csv",        "Cleanup pipeline examples"),
    ("outputs/results/word_classification.csv",     "Word spelling classification"),
    ("outputs/results/lattice_wer_comparison.csv",  "Lattice WER comparison"),
]


def run_step(label: str, module: str, func: str) -> bool:
    print(f"\n{'█'*60}")
    print(f"  {label}")
    print(f"{'█'*60}")
    t0 = time.time()
    try:
        import importlib
        mod = importlib.import_module(module)
        getattr(mod, func)()
        elapsed = time.time() - t0
        logger.info(f"✓ {label} completed in {elapsed:.1f}s")
        return True
    except Exception as e:
        logger.error(f"✗ {label} FAILED: {e}")
        logger.error(traceback.format_exc())
        print(f"\n  ⚠ Step failed but continuing. Error: {e}")
        return False


def print_final_summary():
    print("\n" + "═"*60)
    print("  FINAL DELIVERABLES")
    print("═"*60)
    base = os.path.dirname(os.path.abspath(__file__))
    all_ok = True
    for rel_path, desc in FINAL_FILES:
        full_path = os.path.join(base, rel_path)
        if os.path.exists(full_path):
            size = os.path.getsize(full_path)
            try:
                with open(full_path, encoding="utf-8") as f:
                    lines = sum(1 for _ in f)
                print(f"  ✓ {desc:<38} ({lines} rows, {size} bytes)")
            except Exception:
                print(f"  ✓ {desc:<38} ({size} bytes)")
        else:
            print(f"  ✗ {desc:<38} MISSING")
            all_ok = False

    print("═"*60)
    if all_ok:
        print("  All deliverables generated successfully!")
    else:
        print("  Some files missing — check logs/execution_log.txt")
    print("═"*60 + "\n")


def main():
    print("\n" + "█"*60)
    print("  HINDI ASR PROJECT — FULL PIPELINE")
    print("  Josh Talks AI Researcher Intern Assignment")
    print("█"*60)

    results = {}
    total_start = time.time()

    for label, module, func in STEPS:
        ok = run_step(label, module, func)
        results[label] = "✓ PASS" if ok else "✗ FAIL"

    total_elapsed = (time.time() - total_start) / 60

    print("\n" + "═"*60)
    print("  STEP SUMMARY")
    print("═"*60)
    for label, status in results.items():
        print(f"  {status}  {label}")
    print(f"\n  Total time: {total_elapsed:.1f} minutes")
    print("═"*60)

    print_final_summary()

    # Write final summary file
    summary_path = os.path.join(RESULTS_DIR, "final_summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("Hindi ASR Project — Final Summary\n")
        f.write("="*40 + "\n\n")
        for label, status in results.items():
            f.write(f"{status}  {label}\n")
        f.write(f"\nTotal runtime: {total_elapsed:.1f} minutes\n\n")
        f.write("Output files:\n")
        base = os.path.dirname(os.path.abspath(__file__))
        for rel_path, desc in FINAL_FILES:
            full = os.path.join(base, rel_path)
            exists = "✓" if os.path.exists(full) else "✗"
            f.write(f"  {exists} {rel_path}\n")


if __name__ == "__main__":
    main()
