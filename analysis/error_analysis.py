"""
analysis/error_analysis.py
Samples 25 errors, builds taxonomy, implements number-normalization fix.
Run: python analysis/error_analysis.py
"""
import os
import sys
import re
import json
from typing import List
import pandas as pd
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (RESULTS_DIR, ERROR_SAMPLE_COUNT, RANDOM_SEED)
from utils.logger import get_logger, step_banner, step_done

logger = get_logger("error_analysis")

# ── Number normalization map ───────────────────────────────────────────────
DIGIT_MAP = {
    "शून्य":0,"एक":1,"दो":2,"तीन":3,"चार":4,"पाँच":5,"पांच":5,
    "छह":6,"छे":6,"सात":7,"आठ":8,"नौ":9,"दस":10,
    "ग्यारह":11,"बारह":12,"तेरह":13,"चौदह":14,"पंद्रह":15,
    "सोलह":16,"सत्रह":17,"अठारह":18,"उन्नीस":19,"बीस":20,
    "इक्कीस":21,"बाईस":22,"तेईस":23,"चौबीस":24,"पच्चीस":25,
    "छब्बीस":26,"सत्ताईस":27,"अट्ठाईस":28,"उनतीस":29,"तीस":30,
    "इकतीस":31,"बत्तीस":32,"तैंतीस":33,"चौंतीस":34,"पैंतीस":35,
    "छत्तीस":36,"सैंतीस":37,"अड़तीस":38,"उनतालीस":39,"चालीस":40,
    "इकतालीस":41,"बयालीस":42,"तैंतालीस":43,"चौवालीस":44,"पैंतालीस":45,
    "छियालीस":46,"सैंतालीस":47,"अड़तालीस":48,"उनचास":49,"पचास":50,
    "साठ":60,"सत्तर":70,"अस्सी":80,"नब्बे":90,
    "सौ":100,"हज़ार":1000,"हजार":1000,"लाख":100000,"करोड़":10000000,
}
IDIOM_PATTERNS = re.compile(
    r"(दो[-‐]चार|एक[-‐]दो|तीन[-‐]चार|चार[-‐]पाँच|दो[-‐]तीन)")


def per_utterance_wer(ref: str, hyp: str) -> float:
    """Simple token-level WER for one sentence."""
    r = ref.strip().split()
    h = hyp.strip().split()
    if len(r) == 0:
        return 0.0 if len(h) == 0 else 1.0
    # DP edit distance
    d = np.zeros((len(r)+1, len(h)+1), dtype=int)
    for i in range(len(r)+1): d[i][0] = i
    for j in range(len(h)+1): d[0][j] = j
    for i in range(1, len(r)+1):
        for j in range(1, len(h)+1):
            if r[i-1] == h[j-1]:
                d[i][j] = d[i-1][j-1]
            else:
                d[i][j] = 1 + min(d[i-1][j], d[i][j-1], d[i-1][j-1])
    return d[len(r)][len(h)] / len(r)


def classify_error(ref: str, hyp: str) -> List[str]:
    """Return list of error category tags for one pair."""
    r_toks = ref.strip().split()
    h_toks = hyp.strip().split()
    cats = set()

    # Basic checks
    if len(h_toks) < len(r_toks) * 0.7:
        cats.add("deletion")
    if len(h_toks) > len(r_toks) * 1.3:
        cats.add("insertion")
    if set(r_toks) != set(h_toks) and len(cats) == 0:
        cats.add("substitution")

    # Number error: digit word in ref, digit in hyp or vice versa
    for word in r_toks:
        if word in DIGIT_MAP:
            cats.add("number_error")
            break
    # Code-mixing: Latin chars in prediction
    if re.search(r"[a-zA-Z]", hyp):
        cats.add("code_mixing")
    # Schwa deletion heuristic: short word vs longer
    for rw, hw in zip(r_toks, h_toks):
        if rw != hw and len(rw) - len(hw) >= 2 and rw[:2] == hw[:2]:
            cats.add("schwa_deletion")
    # Proper noun: capitalized in transliteration or names with ा ी endings
    for word in r_toks:
        if len(word) > 5 and word not in DIGIT_MAP:
            cats.add("proper_noun_risk")

    return list(cats) if cats else ["substitution"]


def sample_errors(df: pd.DataFrame, n: int = 25) -> pd.DataFrame:
    """Stratified sampling: low / medium / high WER buckets."""
    df = df.copy()
    df["per_wer"] = df.apply(
        lambda r: per_utterance_wer(str(r["reference"]), str(r["prediction"])), axis=1)
    errors = df[df["per_wer"] > 0].copy().reset_index(drop=True)

    low    = errors[errors["per_wer"] <  0.20]
    medium = errors[(errors["per_wer"] >= 0.20) & (errors["per_wer"] <= 0.50)]
    high   = errors[errors["per_wer"] >  0.50]

    def stride_sample(bucket, quota):
        if len(bucket) == 0:
            return bucket
        step = max(1, len(bucket) // quota)
        return bucket.iloc[::step].head(quota)

    low_n  = n // 3
    high_n = n // 3
    mid_n  = n - low_n - high_n

    sampled = pd.concat([
        stride_sample(low,    low_n).assign(severity_bucket="low"),
        stride_sample(medium, mid_n).assign(severity_bucket="medium"),
        stride_sample(high,   high_n).assign(severity_bucket="high"),
    ]).head(n).reset_index(drop=True)
    sampled["sample_id"] = sampled.index
    return sampled


def build_taxonomy(sampled: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in sampled.iterrows():
        cats = classify_error(str(r["reference"]), str(r["prediction"]))
        for cat in cats:
            rows.append({"sample_id": r["sample_id"],
                         "reference": r["reference"],
                         "prediction": r["prediction"],
                         "category": cat,
                         "per_wer": r["per_wer"]})
    return pd.DataFrame(rows)


def normalize_numbers(text: str) -> str:
    """Apply number normalization — skip idioms."""
    if IDIOM_PATTERNS.search(text):
        return text   # leave idioms as-is

    tokens = text.split()
    out = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        # Try compound: "तीन सौ चौवन"
        if tok in DIGIT_MAP and i+2 < len(tokens) and tokens[i+1] in ("सौ","हज़ार","हजार","लाख"):
            multiplier = DIGIT_MAP[tokens[i+1]]
            base = DIGIT_MAP.get(tok, 0) * multiplier
            addon = DIGIT_MAP.get(tokens[i+2], None)
            if addon is not None and addon < multiplier:
                out.append(str(base + addon))
                i += 3
                continue
            else:
                out.append(str(base))
                i += 2
                continue
        elif tok in DIGIT_MAP:
            out.append(str(DIGIT_MAP[tok]))
        else:
            out.append(tok)
        i += 1
    return " ".join(out)


def implement_fix(sampled: pd.DataFrame) -> pd.DataFrame:
    """Apply number normalization fix to predictions and recompute WER."""
    df = sampled.copy()
    df["after_fix_prediction"] = df["prediction"].apply(
        lambda x: normalize_numbers(str(x)))
    df["wer_before"] = df.apply(
        lambda r: per_utterance_wer(str(r["reference"]), str(r["prediction"])), axis=1)
    df["wer_after"] = df.apply(
        lambda r: per_utterance_wer(str(r["reference"]), str(r["after_fix_prediction"])), axis=1)
    return df


def write_taxonomy_md(tax_df: pd.DataFrame):
    path = os.path.join(RESULTS_DIR, "error_taxonomy.md")
    counts = tax_df.groupby("category").size().reset_index(name="count")
    total  = len(tax_df["sample_id"].unique())
    counts["percentage"] = (counts["count"] / total * 100).round(1)

    lines = ["# Error Taxonomy\n",
             f"Total error samples analysed: {total}\n\n",
             "| Category | Count | % | Example Reference | Example Prediction | Cause |\n",
             "|---|---|---|---|---|---|\n"]

    causes = {
        "substitution":     "Wrong word substituted — acoustic confusion between similar-sounding Hindi words",
        "deletion":         "Word dropped — model skips low-energy or fast-spoken syllables",
        "insertion":        "Extra word added — model hallucinates filler words common in Hindi speech",
        "number_error":     "Number word vs digit form mismatch — Whisper inconsistently transcribes Hindi numerals",
        "code_mixing":      "English word in Hindi sentence transcribed in wrong script or missed entirely",
        "schwa_deletion":   "Inherent vowel dropped — common Hindi pronunciation not reflected in model output",
        "proper_noun_risk": "Named entities (persons/places) transcribed phonetically with wrong spelling",
    }

    for _, row in counts.iterrows():
        cat      = row["category"]
        examples = tax_df[tax_df["category"] == cat].head(1)
        if len(examples):
            ex = examples.iloc[0]
            ref  = str(ex["reference"])[:40]
            pred = str(ex["prediction"])[:40]
        else:
            ref = pred = "—"
        cause = causes.get(cat, "Unknown")
        lines.append(f"| {cat} | {row['count']} | {row['percentage']}% | {ref} | {pred} | {cause} |\n")

    # 3–5 examples per category
    lines.append("\n## Detailed Examples Per Category\n")
    for cat in counts["category"]:
        lines.append(f"\n### {cat}\n")
        examples = tax_df[tax_df["category"] == cat].head(5)
        for _, ex in examples.iterrows():
            lines.append(f"- **Reference**: {ex['reference']}\n")
            lines.append(f"  **Prediction**: {ex['prediction']}\n")
            lines.append(f"  **Cause**: {causes.get(cat,'—')}\n\n")

    with open(path, "w", encoding="utf-8") as f:
        f.writelines(lines)
    logger.info(f"Taxonomy written to {path}")
    return counts


def main():
    step_banner(5, "ERROR ANALYSIS")

    pred_path = os.path.join(RESULTS_DIR, "finetuned_predictions.csv")
    if not os.path.exists(pred_path):
        pred_path = os.path.join(RESULTS_DIR, "baseline_predictions.csv")
    if not os.path.exists(pred_path):
        logger.error("No predictions CSV found. Run evaluate.py first.")
        sys.exit(1)

    df = pd.read_csv(pred_path)
    logger.info(f"Loaded {len(df)} predictions")

    # ── Sample 25 errors ──────────────────────────────────────────────────
    sampled = sample_errors(df, n=ERROR_SAMPLE_COUNT)
    sampled.to_csv(os.path.join(RESULTS_DIR, "error_samples_25.csv"),
                   index=False, encoding="utf-8")
    logger.info(f"Saved {len(sampled)} error samples")

    # ── Taxonomy ──────────────────────────────────────────────────────────
    tax_df = build_taxonomy(sampled)
    counts = write_taxonomy_md(tax_df)
    counts.to_csv(os.path.join(RESULTS_DIR, "error_category_counts.csv"),
                  index=False, encoding="utf-8")

    print("\nTop error categories:")
    for _, r in counts.sort_values("count", ascending=False).head(3).iterrows():
        print(f"  {r['category']}: {r['count']} ({r['percentage']}%)")

    # ── Implement fix ─────────────────────────────────────────────────────
    fixed = implement_fix(sampled)
    fixed[["sample_id","reference","prediction","after_fix_prediction",
           "wer_before","wer_after"]].to_csv(
        os.path.join(RESULTS_DIR, "before_after_fix.csv"),
        index=False, encoding="utf-8")

    avg_before = fixed["wer_before"].mean()
    avg_after  = fixed["wer_after"].mean()
    print(f"\nFix: Number Normalization")
    print(f"  Average WER before: {avg_before:.4f}")
    print(f"  Average WER after : {avg_after:.4f}")
    print(f"  Improvement       : {(avg_before - avg_after):.4f}")

    step_done(5, f"Taxonomy + fix complete. WER {avg_before:.4f} → {avg_after:.4f}")


if __name__ == "__main__":
    main()
