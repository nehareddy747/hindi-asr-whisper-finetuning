"""
lattice_wer.py  (Question 4)
Builds a word-level lattice from 5 model outputs and computes lattice WER.
Run: python lattice_wer.py
"""
import os
import sys
import random
from typing import List, Tuple, Dict
import pandas as pd
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (RESULTS_DIR, RANDOM_SEED)
from utils.logger import get_logger, step_banner, step_done

logger = get_logger("lattice_wer")
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# Common Hindi filler words for synthetic insertions
FILLER_WORDS = ["तो","और","भी","ना","जी","हाँ","अब","फिर","बस","यानी"]

# Phonetically similar substitution pairs
SUBSTITUTION_PAIRS = {
    "है":"हैं","हैं":"है","था":"थे","थे":"था","की":"के","के":"का",
    "में":"पर","पर":"में","से":"को","को":"से","यह":"वह","वह":"यह",
    "एक":"इक","दो":"द्वि","तीन":"तृतीय","बड़ा":"बड़े","अच्छा":"अच्छे",
}


# ═══════════════════════════════════════════════════════════════
# LATTICE CONSTRUCTION
# ═══════════════════════════════════════════════════════════════

def align_sequences(ref: List[str], hyp: List[str]) -> List[Tuple]:
    """
    DP alignment returning list of (ref_word_or_None, hyp_word_or_None).
    Standard edit-distance traceback.
    """
    m, n = len(ref), len(hyp)
    # Build cost matrix
    dp = np.zeros((m+1, n+1), dtype=int)
    for i in range(m+1): dp[i][0] = i
    for j in range(n+1): dp[0][j] = j
    for i in range(1, m+1):
        for j in range(1, n+1):
            if ref[i-1] == hyp[j-1]:
                dp[i][j] = dp[i-1][j-1]
            else:
                dp[i][j] = 1 + min(dp[i-1][j], dp[i][j-1], dp[i-1][j-1])

    # Traceback
    alignment = []
    i, j = m, n
    while i > 0 or j > 0:
        if i > 0 and j > 0 and ref[i-1] == hyp[j-1]:
            alignment.append((ref[i-1], hyp[j-1]))
            i -= 1; j -= 1
        elif i > 0 and j > 0 and dp[i][j] == dp[i-1][j-1] + 1:
            alignment.append((ref[i-1], hyp[j-1]))  # substitution
            i -= 1; j -= 1
        elif j > 0 and dp[i][j] == dp[i][j-1] + 1:
            alignment.append((None, hyp[j-1]))  # insertion
            j -= 1
        else:
            alignment.append((ref[i-1], None))  # deletion
            i -= 1
    return list(reversed(alignment))


def build_lattice(model_outputs: list[list[str]],
                  reference: List[str]) -> List[Dict]:
    """
    Build a lattice from multiple model outputs + reference.
    Each bin = {
        'ref_word': str | None,
        'alternatives': set of words seen at this position,
        'is_optional': bool,       # True if some models skip this position
        'disputed_reference': bool # True if 4+ models disagree with reference
    }
    """
    # Align each model output to the reference
    all_alignments = []
    for hyp in model_outputs:
        alignment = align_sequences(reference, hyp)
        all_alignments.append(alignment)

    # Find max alignment length
    max_len = max(len(a) for a in all_alignments)

    # Pad shorter alignments
    for a in all_alignments:
        while len(a) < max_len:
            a.append((None, None))

    lattice = []
    for pos in range(max_len):
        ref_words = [a[pos][0] for a in all_alignments if pos < len(a)]
        hyp_words = [a[pos][1] for a in all_alignments if pos < len(a)]

        ref_word   = next((w for w in ref_words if w), None)
        alts       = set(w for w in hyp_words if w)
        if ref_word:
            alts.add(ref_word)

        # Count how many models produced a word here
        non_none   = sum(1 for w in hyp_words if w)
        is_optional = non_none < len(model_outputs) * 0.5

        # Disputed reference: 4+ models agree on something different from ref
        hyp_non_none = [w for w in hyp_words if w]
        if hyp_non_none and ref_word:
            majority_word = max(set(hyp_non_none), key=hyp_non_none.count)
            majority_count = hyp_non_none.count(majority_word)
            disputed = (majority_count >= 4 and majority_word != ref_word)
        else:
            disputed = False

        lattice.append({
            "ref_word":           ref_word,
            "alternatives":       alts,
            "is_optional":        is_optional,
            "disputed_reference": disputed,
        })

    return lattice


def standard_wer(hypothesis: list[str], reference: list[str]) -> float:
    """Standard WER via edit distance."""
    m, n = len(reference), len(hypothesis)
    if m == 0:
        return 0.0 if n == 0 else 1.0
    dp = list(range(n+1))
    for i in range(1, m+1):
        prev = dp[:]
        dp[0] = i
        for j in range(1, n+1):
            dp[j] = (prev[j-1] if reference[i-1]==hypothesis[j-1]
                     else 1 + min(prev[j], dp[j-1], prev[j-1]))
    return dp[n] / m


def lattice_wer_score(hypothesis: list[str], lattice: list[dict]) -> float:
    """
    Compute WER using lattice bins.
    A word is 'correct' if it appears in the bin's alternatives.
    Deletions from optional bins are not penalised.
    Disputed reference positions are skipped.
    """
    errors = 0
    total  = 0

    hyp_idx = 0
    for bin_ in lattice:
        if bin_["disputed_reference"]:
            # Don't count this position in either numerator or denominator
            if hyp_idx < len(hypothesis) and hypothesis[hyp_idx] in bin_["alternatives"]:
                hyp_idx += 1
            continue

        if bin_["ref_word"] is None:
            continue  # purely optional insertion position

        total += 1
        if bin_["is_optional"] and hyp_idx >= len(hypothesis):
            continue  # optional word — not penalise deletion

        if hyp_idx < len(hypothesis):
            hyp_word = hypothesis[hyp_idx]
            if hyp_word in bin_["alternatives"]:
                hyp_idx += 1  # correct
            else:
                errors += 1   # substitution
                hyp_idx += 1
        else:
            errors += 1  # deletion

    # Count remaining hypothesis words as insertions
    errors += max(0, len(hypothesis) - hyp_idx)

    return errors / total if total > 0 else 0.0


# ═══════════════════════════════════════════════════════════════
# SIMULATE 5 MODEL OUTPUTS
# ═══════════════════════════════════════════════════════════════

def add_substitutions(words: List[str], rate: float = 0.10) -> List[str]:
    out = []
    for w in words:
        if random.random() < rate and w in SUBSTITUTION_PAIRS:
            out.append(SUBSTITUTION_PAIRS[w])
        else:
            out.append(w)
    return out


def add_deletions(words: List[str], rate: float = 0.08) -> List[str]:
    return [w for w in words if random.random() >= rate]


def add_insertions(words: List[str], rate: float = 0.08) -> List[str]:
    out = []
    for w in words:
        if random.random() < rate:
            out.append(random.choice(FILLER_WORDS))
        out.append(w)
    return out


def simulate_five_outputs(pred1: List[str], pred2: List[str]) -> List[List[str]]:
    """
    model1 = pretrained Whisper
    model2 = fine-tuned Whisper
    model3 = model1 + substitutions
    model4 = model1 + deletions
    model5 = model1 + insertions
    """
    return [
        pred1,
        pred2,
        add_substitutions(pred1.copy()),
        add_deletions(pred1.copy()),
        add_insertions(pred1.copy()),
    ]


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════

def main():
    step_banner(8, "Q4 — LATTICE WER")

    # Load predictions
    base_path  = os.path.join(RESULTS_DIR, "baseline_predictions.csv")
    fine_path  = os.path.join(RESULTS_DIR, "finetuned_predictions.csv")

    if not os.path.exists(base_path):
        logger.error("baseline_predictions.csv not found. Run evaluate.py first.")
        sys.exit(1)

    base_df = pd.read_csv(base_path)
    fine_df = pd.read_csv(fine_path) if os.path.exists(fine_path) else base_df.copy()

    # Merge on recording_id
    merged = base_df.rename(columns={"prediction": "pred_base"}).merge(
        fine_df[["recording_id","prediction"]].rename(
            columns={"prediction": "pred_fine"}),
        on="recording_id", how="left")
    merged["pred_fine"] = merged["pred_fine"].fillna(merged["pred_base"])

    # Save five-model outputs
    five_rows = []
    results   = []

    model_names = ["whisper-pretrained","whisper-finetuned",
                   "whisper-substituted","whisper-deleted","whisper-inserted"]

    all_std_wers    = [[] for _ in range(5)]
    all_lat_wers    = [[] for _ in range(5)]

    for _, row in merged.iterrows():
        ref_str    = str(row["reference"])
        pred1_str  = str(row["pred_base"])
        pred2_str  = str(row["pred_fine"])

        ref   = ref_str.split()
        pred1 = pred1_str.split()
        pred2 = pred2_str.split()

        five = simulate_five_outputs(pred1, pred2)
        row_dict = {
            "recording_id": row["recording_id"],
            "reference": ref_str,
        }
        for i, m in enumerate(model_names):
            row_dict[m] = " ".join(five[i])
        five_rows.append(row_dict)

        # Build lattice
        lattice = build_lattice(five, ref)

        for i, hyp in enumerate(five):
            std = standard_wer(hyp, ref)
            lat = lattice_wer_score(hyp, lattice)
            all_std_wers[i].append(std)
            all_lat_wers[i].append(lat)

    pd.DataFrame(five_rows).to_csv(
        os.path.join(RESULTS_DIR, "five_model_outputs.csv"),
        index=False, encoding="utf-8")

    # Aggregate per model
    comp_rows = []
    for i, name in enumerate(model_names):
        std = round(float(np.mean(all_std_wers[i])), 4)
        lat = round(float(np.mean(all_lat_wers[i])), 4)
        delta = round(lat - std, 4)
        note = ("WER reduced — was unfairly penalized" if delta < -0.005
                else "WER unchanged")
        comp_rows.append({
            "model_name": name,
            "standard_wer": std,
            "lattice_wer": lat,
            "delta": delta,
            "notes": note,
        })

    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(os.path.join(RESULTS_DIR, "lattice_wer_comparison.csv"),
                   index=False, encoding="utf-8")

    # Print table
    print("\n" + "="*70)
    print(f"{'Model':<28} {'Std WER':>9} {'Lat WER':>9} {'Delta':>8}  Notes")
    print("-"*70)
    for _, r in comp_df.iterrows():
        print(f"{r['model_name']:<28} {r['standard_wer']:>9.4f} "
              f"{r['lattice_wer']:>9.4f} {r['delta']:>+8.4f}  {r['notes']}")
    print("="*70)

    reduced = comp_df[comp_df["delta"] < -0.005].shape[0]
    step_done(8, f"Lattice WER computed for 5 models — {reduced}/5 had WER reduced")


if __name__ == "__main__":
    main()
