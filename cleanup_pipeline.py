"""
cleanup_pipeline.py  (Question 2)
Number normalization + English word detection on raw ASR output.
Run: python cleanup_pipeline.py
"""
import os
import sys
import re
from typing import Tuple, List, Dict
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (WHISPER_MODEL, WHISPER_LANGUAGE, WHISPER_TASK,
                    DEVICE, MANIFEST_CSV, RESULTS_DIR)
from utils.logger import get_logger, step_banner, step_done
from evaluate import load as eval_load

logger = get_logger("cleanup")

# ═══════════════════════════════════════════════════════════════
# MODULE A — NUMBER NORMALIZATION
# ═══════════════════════════════════════════════════════════════

ONES = {
    "शून्य":0,"एक":1,"दो":2,"तीन":3,"चार":4,"पाँच":5,"पांच":5,
    "छह":6,"छे":6,"सात":7,"आठ":8,"नौ":9,
}
TEENS = {
    "दस":10,"ग्यारह":11,"बारह":12,"तेरह":13,"चौदह":14,"पंद्रह":15,
    "सोलह":16,"सत्रह":17,"अठारह":18,"उन्नीस":19,
}
TENS = {
    "बीस":20,"तीस":30,"चालीस":40,"पचास":50,"साठ":60,
    "सत्तर":70,"अस्सी":80,"नब्बे":90,
    "इक्कीस":21,"बाईस":22,"तेईस":23,"चौबीस":24,"पच्चीस":25,
    "छब्बीस":26,"सत्ताईस":27,"अट्ठाईस":28,"उनतीस":29,
    "इकतीस":31,"बत्तीस":32,"तैंतीस":33,"चौंतीस":34,"पैंतीस":35,
    "छत्तीस":36,"सैंतीस":37,"अड़तीस":38,"उनतालीस":39,
    "इकतालीस":41,"बयालीस":42,"तैंतालीस":43,"चौवालीस":44,"पैंतालीस":45,
    "छियालीस":46,"सैंतालीस":47,"अड़तालीस":48,"उनचास":49,
}
MULTIPLIERS = {
    "सौ":100,"हज़ार":1000,"हजार":1000,"लाख":100000,"करोड़":10000000,
}
ALL_NUM_WORDS = {**ONES, **TEENS, **TENS, **MULTIPLIERS}

IDIOM_RE = re.compile(
    r"\b(दो[-‐\u2010]चार|एक[-‐\u2010]दो|तीन[-‐\u2010]चार|"
    r"चार[-‐\u2010]पाँच|दो[-‐\u2010]तीन|चार[-‐\u2010]छह)\b")


def normalize_numbers(text: str) -> Tuple[str, List[Dict]]:
    """
    Returns (normalized_text, list_of_changes).
    Skips idiom patterns.
    """
    if IDIOM_RE.search(text):
        return text, [{"action": "skip_idiom", "original": text}]

    tokens = text.split()
    out    = []
    changes = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]

        # Try 3-token compound: "तीन सौ चौवन" → 354
        if (tok in ALL_NUM_WORDS and
                i+2 < len(tokens) and
                tokens[i+1] in MULTIPLIERS and
                tokens[i+2] in ALL_NUM_WORDS):
            base   = ALL_NUM_WORDS[tok] * MULTIPLIERS[tokens[i+1]]
            addon  = ALL_NUM_WORDS[tokens[i+2]]
            if addon < MULTIPLIERS[tokens[i+1]]:
                result = str(base + addon)
                changes.append({"original": f"{tok} {tokens[i+1]} {tokens[i+2]}",
                                 "converted": result})
                out.append(result)
                i += 3
                continue

        # Try 2-token: "एक हज़ार" → 1000
        if (tok in ALL_NUM_WORDS and
                i+1 < len(tokens) and tokens[i+1] in MULTIPLIERS):
            result = str(ALL_NUM_WORDS[tok] * MULTIPLIERS[tokens[i+1]])
            changes.append({"original": f"{tok} {tokens[i+1]}", "converted": result})
            out.append(result)
            i += 2
            continue

        # Single number word
        if tok in ALL_NUM_WORDS:
            result = str(ALL_NUM_WORDS[tok])
            changes.append({"original": tok, "converted": result})
            out.append(result)
        else:
            out.append(tok)
        i += 1

    return " ".join(out), changes


# ═══════════════════════════════════════════════════════════════
# MODULE B — ENGLISH WORD DETECTION
# ═══════════════════════════════════════════════════════════════

DEVANAGARI_ENGLISH_LOANWORDS = {
    "इंटरव्यू","इंटरनेट","कंप्यूटर","मोबाइल","फ़ोन","फोन",
    "वीडियो","ऑफिस","जॉब","प्रॉब्लम","सॉफ्टवेयर","ऐप","ऐप्लिकेशन",
    "मैनेजर","टीम","प्रोजेक्ट","डेटा","सर्वर","नेटवर्क","सिस्टम",
    "लैपटॉप","टैबलेट","स्क्रीन","कीबोर्ड","माउस","प्रिंटर",
    "ईमेल","वेबसाइट","ब्राउज़र","डाउनलोड","अपलोड","क्लाउड",
    "पासवर्ड","लॉगिन","अकाउंट","प्रोफाइल","स्टेटस","अपडेट",
    "बस","ट्रेन","मेट्रो","बाइक","स्कूटर","कार","ट्रक",
    "डॉक्टर","नर्स","हॉस्पिटल","मेडिसिन","ट्रीटमेंट",
    "फिल्म","सीरीज","चैनल","प्रोग्राम","शो","स्टेज",
    "क्रिकेट","फुटबॉल","टेनिस","बैडमिंटन","गोल","मैच","टीम",
}

ROMAN_WORD_RE = re.compile(r"\b[a-zA-Z]{2,}\b")


def tag_english(text: str) -> Tuple[str, List[str]]:
    """
    Tags English words (Roman or Devanagari-transliterated) with [EN][/EN].
    Returns (tagged_text, list_of_detected_words).
    """
    detected = []
    tokens   = text.split()
    out      = []

    for tok in tokens:
        # Case 1: Roman script word
        if ROMAN_WORD_RE.fullmatch(tok):
            out.append(f"[EN]{tok}[/EN]")
            detected.append(tok)
        # Case 2: Known Devanagari loanword
        elif tok in DEVANAGARI_ENGLISH_LOANWORDS:
            out.append(f"[EN]{tok}[/EN]")
            detected.append(tok)
        # Case 3: Mixed (Roman + Devanagari)
        elif ROMAN_WORD_RE.search(tok):
            out.append(f"[EN]{tok}[/EN]")
            detected.append(tok)
        else:
            out.append(tok)

    return " ".join(out), detected


# ═══════════════════════════════════════════════════════════════
# PIPELINE RUNNER
# ═══════════════════════════════════════════════════════════════

def generate_raw_asr(manifest_path: str) -> pd.DataFrame:
    """Run pretrained Whisper on all audio files to get raw ASR output."""
    from transformers import pipeline as hf_pipeline

    df = pd.read_csv(manifest_path)
    df = df[df["preprocessed"] == True].reset_index(drop=True)
    logger.info(f"Generating raw ASR for {len(df)} files")

    device_id = 0 if DEVICE == "cuda" else -1
    asr = hf_pipeline(
        "automatic-speech-recognition",
        model           = WHISPER_MODEL,
        generate_kwargs = {"language": WHISPER_LANGUAGE, "task": WHISPER_TASK},
        device          = device_id,
        chunk_length_s  = 30,
    )

    rows = []
    for _, row in df.iterrows():
        try:
            result = asr(str(row["audio_path"]))
            rows.append({
                "recording_id":  row["recording_id"],
                "raw_prediction": result["text"].strip(),
                "reference":     str(row["transcription_text"]),
            })
        except Exception as e:
            logger.warning(f"ASR failed for {row['recording_id']}: {e}")
            rows.append({
                "recording_id":  row["recording_id"],
                "raw_prediction": "",
                "reference":     str(row["transcription_text"]),
            })

    raw_df = pd.DataFrame(rows)
    raw_df.to_csv(os.path.join(RESULTS_DIR, "raw_asr_output.csv"),
                  index=False, encoding="utf-8")
    return raw_df


def run_pipeline(raw_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in raw_df.iterrows():
        raw   = str(r["raw_prediction"])
        ref   = str(r["reference"])
        normed, _ = normalize_numbers(raw)
        tagged, _ = tag_english(normed)

        rows.append({
            "recording_id":      r["recording_id"],
            "raw_asr":           raw,
            "after_number_norm": normed,
            "after_english_tag": tagged,
            "reference":         ref,
        })
    return pd.DataFrame(rows)


def print_examples(df: pd.DataFrame):
    print("\n── Number Normalization Examples (correct conversions) ──")
    shown = 0
    for _, r in df.iterrows():
        if r["raw_asr"] != r["after_number_norm"] and shown < 5:
            print(f"  Raw  : {r['raw_asr']}")
            print(f"  Normed: {r['after_number_norm']}\n")
            shown += 1

    print("── English Word Detection Examples ──")
    shown = 0
    for _, r in df.iterrows():
        if "[EN]" in str(r["after_english_tag"]) and shown < 5:
            print(f"  Input : {r['after_number_norm']}")
            print(f"  Tagged: {r['after_english_tag']}\n")
            shown += 1

    print("── Edge Cases (idioms NOT converted) ──")
    idiom_tests = [
        "दो-चार बातें करके वह चला गया",
        "एक-दो दिन में काम हो जाएगा",
        "वहाँ तीन-चार लोग खड़े थे",
    ]
    for t in idiom_tests:
        result, _ = normalize_numbers(t)
        print(f"  Input : {t}")
        print(f"  Output: {result}  ← {'KEPT (idiom)' if result == t else 'CONVERTED'}\n")


def main():
    step_banner(6, "Q2 — CLEANUP PIPELINE")

    raw_path = os.path.join(RESULTS_DIR, "raw_asr_output.csv")
    if os.path.exists(raw_path):
        logger.info("Loading existing raw ASR output")
        raw_df = pd.read_csv(raw_path)
    elif os.path.exists(MANIFEST_CSV):
        raw_df = generate_raw_asr(MANIFEST_CSV)
    else:
        logger.error("No manifest.csv or raw_asr_output.csv found")
        sys.exit(1)

    # Run pipeline
    clean_df = run_pipeline(raw_df)
    clean_df.to_csv(os.path.join(RESULTS_DIR, "cleanup_examples.csv"),
                    index=False, encoding="utf-8")

    # WER before / after cleanup
    wer_metric = eval_load("wer")
    valid = clean_df[(clean_df["raw_asr"] != "") & (clean_df["reference"] != "")]
    if len(valid) > 0:
        wer_before = wer_metric.compute(
            predictions=valid["raw_asr"].tolist(),
            references =valid["reference"].tolist())
        wer_after = wer_metric.compute(
            predictions=valid["after_number_norm"].tolist(),
            references =valid["reference"].tolist())
        print(f"\nWER before cleanup : {wer_before:.4f}")
        print(f"WER after cleanup  : {wer_after:.4f}")
        print(f"Delta              : {wer_before - wer_after:+.4f}")

    print_examples(clean_df)
    step_done(6, f"Cleanup pipeline done — {len(clean_df)} rows saved")


if __name__ == "__main__":
    main()
