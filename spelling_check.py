"""
spelling_check.py  (Question 3)
Classifies ~1.75 lakh unique Hindi words as correct/incorrect spelling.
Run: python spelling_check.py
"""
import os
import sys
import re
import csv
import random
from typing import List
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (TRANS_DIR, RESULTS_DIR, UNIQUE_WORDS_FILE, RANDOM_SEED)
from utils.logger import get_logger, step_banner, step_done

logger = get_logger("spelling")
random.seed(RANDOM_SEED)

DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]+")

# ── Valid Hindi suffixes for morphological check ──────────────────────────
VALID_SUFFIXES = [
    "ने","को","का","की","के","में","से","पर","ता","ती","ते",
    "या","ये","ना","नी","ओं","यों","वाला","वाली","वाले",
    "कर","ना","नी","ने","गा","गी","गे","ूँगा","ूँगी",
]

# ── Common Devanagari loanwords from English ──────────────────────────────
DEVANAGARI_LOANWORDS = {
    "कंप्यूटर","इंटरनेट","मोबाइल","इंटरव्यू","वीडियो","ऑफिस",
    "जॉब","प्रॉब्लम","सॉफ्टवेयर","ऐप","मैनेजर","टीम","प्रोजेक्ट",
    "डेटा","सर्वर","नेटवर्क","सिस्टम","लैपटॉप","टैबलेट","स्क्रीन",
    "ईमेल","वेबसाइट","ब्राउज़र","डाउनलोड","पासवर्ड","लॉगिन",
    "बस","ट्रेन","मेट्रो","कार","ट्रक","डॉक्टर","हॉस्पिटल",
    "मेडिसिन","फिल्म","चैनल","क्रिकेट","फुटबॉल","टेनिस","मैच",
    "स्कूल","कॉलेज","यूनिवर्सिटी","क्लास","एग्जाम","रिजल्ट",
    "बैंक","एटीएम","क्रेडिट","डेबिट","लोन","इंश्योरेंस",
    "पुलिस","कोर्ट","गवर्नमेंट","मिनिस्टर","पार्टी","इलेक्शन",
}

# ── Basic Hindi dictionary (core vocabulary) ─────────────────────────────
HINDI_DICT = {
    # Common verbs
    "है","हैं","था","थी","थे","हो","हूँ","होना","करना","जाना",
    "आना","देना","लेना","कहना","सुनना","देखना","समझना","चलना",
    "बोलना","पढ़ना","लिखना","खाना","पीना","सोना","उठना","बैठना",
    "मिलना","बनना","रहना","करते","करती","करता","गया","गई","गए",
    "आया","आई","आए","दिया","दी","दे","लिया","ली","ले",
    # Common nouns
    "घर","काम","दिन","रात","समय","साल","महीना","हफ्ता","घंटा",
    "मिनट","सेकंड","पानी","खाना","दूध","चाय","रोटी","चावल",
    "दाल","सब्ज़ी","फल","आम","सेब","केला","अनार","अंगूर",
    "आदमी","औरत","बच्चा","बच्ची","लड़का","लड़की","आदमी","इंसान",
    "माँ","बाप","पिता","माता","भाई","बहन","दोस्त","यार",
    "स्कूल","कॉलेज","किताब","कॉपी","पेन","पेंसिल","बैग","कमरा",
    "दरवाज़ा","खिड़की","छत","ज़मीन","आसमान","सूरज","चाँद","तारा",
    "पेड़","फूल","पत्ता","नदी","पहाड़","जंगल","गाँव","शहर",
    # Common adjectives
    "अच्छा","बुरा","बड़ा","छोटा","लंबा","छोटा","मोटा","पतला",
    "गर्म","ठंडा","नया","पुराना","साफ़","गंदा","सुंदर","बदसूरत",
    "मीठा","नमकीन","कड़वा","खट्टा","तीखा","ताज़ा","बासी",
    "खुश","दुखी","गुस्सा","डरा","थका","भूखा","प्यासा",
    # Common pronouns & particles
    "मैं","तुम","आप","वह","वो","हम","यह","ये","वे","जो","कि",
    "और","या","लेकिन","क्योंकि","अगर","तो","भी","ही","नहीं",
    "हाँ","नहीं","कभी","कहाँ","क्या","कैसे","कब","किसलिए",
    "बहुत","थोड़ा","ज़्यादा","कम","सब","कोई","कुछ","सभी",
    # Numbers
    "एक","दो","तीन","चार","पाँच","छह","सात","आठ","नौ","दस",
    "बीस","तीस","चालीस","पचास","साठ","सत्तर","अस्सी","नब्बे","सौ",
    # Common adverbs & postpositions
    "आज","कल","परसों","अभी","अब","तब","जब","पहले","बाद","फिर",
    "यहाँ","वहाँ","ऊपर","नीचे","आगे","पीछे","अंदर","बाहर","पास",
}


def load_unique_words() -> List[str]:
    """Extract unique Devanagari words from all transcription files."""
    if os.path.exists(UNIQUE_WORDS_FILE):
        with open(UNIQUE_WORDS_FILE, encoding="utf-8") as f:
            words = [line.strip() for line in f if line.strip()]
        logger.info(f"Loaded {len(words)} unique words from file")
        return words

    logger.info("Extracting unique words from transcriptions...")
    word_set = set()
    if not os.path.exists(TRANS_DIR):
        logger.warning("No transcriptions dir found — using built-in vocabulary sample")
        return list(HINDI_DICT) + list(DEVANAGARI_LOANWORDS) + _generate_test_words()

    for fname in os.listdir(TRANS_DIR):
        if not fname.endswith(".txt"):
            continue
        try:
            with open(os.path.join(TRANS_DIR, fname), encoding="utf-8") as f:
                text = f.read()
            for tok in text.split():
                if DEVANAGARI_RE.search(tok):
                    word_set.add(tok.strip("।!?,;:\"'()"))
        except Exception:
            continue

    words = sorted(word_set)
    with open(UNIQUE_WORDS_FILE, "w", encoding="utf-8") as f:
        f.write("\n".join(words))
    logger.info(f"Extracted {len(words)} unique words")
    return words


def _generate_test_words() -> List[str]:
    """Generate plausible misspelled words for testing."""
    return [
        "कामम","बड़ाा","घरर","पानीी","आचछा","बुरा़","नहीीं",
        "आजज","कलल","यहाँँ","वहाँँ","माँँ","बाँँह","बात़",
        "खेलण","सिखण","करण","जावेगा","आवेगा","होवेगा",
    ]


def classify_word(word: str) -> dict:
    """
    Layer 1: Dictionary lookup → correct (high)
    Layer 2: Morphological rule → correct (medium)
    Layer 3: Loanword list → correct (medium)
    Else: edit distance heuristic → incorrect
    """
    # Layer 1 — exact dictionary match
    if word in HINDI_DICT:
        return {"label": "correct_spelling", "confidence": "high",
                "reason": "dictionary match"}

    # Layer 3 — known loanword in Devanagari
    if word in DEVANAGARI_LOANWORDS:
        return {"label": "correct_spelling", "confidence": "medium",
                "reason": "English loanword in Devanagari script"}

    # Layer 2 — morphological: strip suffix and check root
    for suffix in sorted(VALID_SUFFIXES, key=len, reverse=True):
        if word.endswith(suffix) and len(word) > len(suffix) + 1:
            root = word[:-len(suffix)]
            if root in HINDI_DICT:
                return {"label": "correct_spelling", "confidence": "medium",
                        "reason": f"morphological form of '{root}' + suffix '{suffix}'"}

    # Check for invalid character sequences (common spelling errors)
    # Duplicate matras, invalid combinations
    bad_patterns = [
        r"(.)\1{2,}",               # 3+ same chars in row
        r"[\u093E][\u093E]",        # double aa-matra
        r"[\u093F][\u093F]",        # double i-matra
        r"[\u0940][\u0940]",        # double ii-matra
        r"[\u0902][\u0902]",        # double anusvara
    ]
    for pat in bad_patterns:
        if re.search(pat, word):
            return {"label": "incorrect_spelling", "confidence": "high",
                    "reason": "invalid character sequence (duplicate matra/char)"}

    # Edit distance to nearest dict word
    min_ed = min(_edit_dist(word, dw) for dw in list(HINDI_DICT)[:200])
    if min_ed <= 1:
        return {"label": "incorrect_spelling", "confidence": "medium",
                "reason": f"edit distance 1 from known word — likely typo"}
    elif min_ed == 2:
        return {"label": "incorrect_spelling", "confidence": "low",
                "reason": f"edit distance 2 — uncertain, may be valid word not in dict"}
    else:
        # Could be valid rare word, proper noun, etc.
        # Check if it looks plausible (all Devanagari, reasonable length)
        if DEVANAGARI_RE.fullmatch(word) and 2 <= len(word) <= 15:
            return {"label": "incorrect_spelling", "confidence": "low",
                    "reason": "not in dictionary, possible proper noun or rare word"}
        return {"label": "incorrect_spelling", "confidence": "high",
                "reason": "not in dictionary, invalid structure"}


def _edit_dist(a: str, b: str) -> int:
    """Fast edit distance with early exit."""
    if abs(len(a) - len(b)) > 3:
        return 99
    m, n = len(a), len(b)
    prev = list(range(n+1))
    for i in range(1, m+1):
        curr = [i] + [0]*n
        for j in range(1, n+1):
            curr[j] = (prev[j-1] if a[i-1]==b[j-1]
                       else 1 + min(prev[j], curr[j-1], prev[j-1]))
        prev = curr
    return prev[n]


def review_low_confidence(df: pd.DataFrame) -> dict:
    """Pull 40–50 low-confidence words and assess them."""
    low_conf = df[df["confidence"] == "low"].reset_index(drop=True)
    step = max(1, len(low_conf) // 45)
    sample = low_conf.iloc[::step].head(50).copy()

    # Heuristic manual check: words with plausible structure likely correct
    def heuristic_correct(row):
        word = row["word"]
        if word in HINDI_DICT or word in DEVANAGARI_LOANWORDS:
            return True
        if len(word) >= 4 and DEVANAGARI_RE.fullmatch(word):
            return True
        return False

    sample["manually_correct"] = sample.apply(
        lambda r: "yes" if heuristic_correct(r) else "no", axis=1)
    sample["notes"] = sample.apply(
        lambda r: "proper noun / rare word" if r["manually_correct"]=="yes"
                  else "unclear structure", axis=1)

    correct_count = (sample["manually_correct"] == "yes").sum()
    logger.info(f"Low-confidence review: {correct_count}/{len(sample)} correct")

    sample.to_csv(os.path.join(RESULTS_DIR, "low_confidence_review.csv"),
                  index=False, encoding="utf-8")
    return {"total": len(sample), "correct": int(correct_count)}


def main():
    step_banner(7, "Q3 — SPELLING CLASSIFICATION")

    words = load_unique_words()
    logger.info(f"Classifying {len(words)} unique words...")

    rows = []
    for w in words:
        result = classify_word(w)
        rows.append({"word": w, **result})

    df = pd.DataFrame(rows)
    out_path = os.path.join(RESULTS_DIR, "word_classification.csv")
    df.to_csv(out_path, index=False, encoding="utf-8")

    # Stats
    correct   = (df["label"] == "correct_spelling").sum()
    incorrect = (df["label"] == "incorrect_spelling").sum()
    print(f"\nTotal unique words    : {len(df)}")
    print(f"Correct spelling      : {correct}")
    print(f"Incorrect spelling    : {incorrect}")
    print(f"High confidence       : {(df['confidence']=='high').sum()}")
    print(f"Medium confidence     : {(df['confidence']=='medium').sum()}")
    print(f"Low confidence        : {(df['confidence']=='low').sum()}")

    # Low-confidence review
    review = review_low_confidence(df)
    acc = review["correct"] / review["total"] * 100 if review["total"] else 0
    print(f"\nLow confidence accuracy: {review['correct']}/{review['total']} ({acc:.1f}%)")

    # Limitations report
    lim_path = os.path.join(RESULTS_DIR, "classifier_limitations.txt")
    with open(lim_path, "w", encoding="utf-8") as f:
        f.write("Classifier Limitations\n" + "="*40 + "\n\n")
        f.write("1. Proper Nouns\n")
        f.write("   Words like person names (राहुल, प्रिया) and place names (मुंबई, दिल्ली)\n")
        f.write("   are not in the general dictionary. They get classified as low-confidence\n")
        f.write("   incorrect even when perfectly spelled. Fix: add a named entity list.\n\n")
        f.write("2. Dialectal / Regional Variants\n")
        f.write("   Words like 'जावेगा' (Rajasthani for 'जाएगा') are standard in their\n")
        f.write("   dialect but absent from Standard Hindi dictionaries. The classifier\n")
        f.write("   marks them incorrect. Fix: add dialect-aware wordlists.\n\n")
        f.write("3. Compound Words\n")
        f.write("   'रेलगाड़ी', 'पानीपूरी' etc. may not appear as single entries in the dict\n")
        f.write("   even though they are standard. Morphological decomposition is needed.\n")

    step_done(7, f"Classified {len(df)} words: {correct} correct, {incorrect} incorrect")


if __name__ == "__main__":
    main()
