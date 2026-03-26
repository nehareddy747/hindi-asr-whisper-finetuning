"""
preprocessing/preprocess.py
Resamples, cleans, and filters all audio + transcription files.
Run: python preprocessing/preprocess.py
"""
import os
import sys
import re
import json
from typing import Tuple
import numpy as np
import pandas as pd
import librosa
import soundfile as sf
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (MANIFEST_CSV, AUDIO_DIR, TARGET_SR,
                    MIN_DURATION, RESULTS_DIR)
from utils.logger import get_logger, step_banner, step_done

logger = get_logger("preprocess")
DEVANAGARI_RE = re.compile(r"[^\u0900-\u097F\u0020]+")


def clean_text(text: str) -> str:
    text = text.strip()
    text = DEVANAGARI_RE.sub(" ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def process_audio(path: str) -> Tuple[np.ndarray, bool, str]:
    try:
        audio, sr = librosa.load(path, sr=TARGET_SR, mono=True)
        audio, _ = librosa.effects.trim(audio, top_db=20)
        if len(audio) / TARGET_SR < MIN_DURATION:
            return audio, False, "too short after trim"
        # Normalize
        peak = np.max(np.abs(audio))
        if peak > 0:
            audio = audio / peak
        return audio, True, "ok"
    except Exception as e:
        return np.array([]), False, str(e)


def main():
    step_banner(2, "AUDIO PREPROCESSING")

    if not os.path.exists(MANIFEST_CSV):
        logger.error("manifest.csv not found. Run data/downloader.py first.")
        sys.exit(1)

    df = pd.read_csv(MANIFEST_CSV)
    df["preprocessed"] = False
    df["skip_reason"]  = ""

    stats = {"passed": 0, "skipped": 0, "reasons": {}}

    for idx, row in df.iterrows():
        rec_id     = row["recording_id"]
        audio_path = str(row.get("audio_path", ""))
        trans_path = str(row.get("transcription_path", ""))

        # ── Clean transcription ────────────────────────────────────────────
        raw_text = str(row.get("transcription_text", "")).strip()
        clean = clean_text(raw_text)
        if not clean:
            df.at[idx, "skip_reason"] = "empty transcript after cleaning"
            stats["skipped"] += 1
            stats["reasons"]["empty_transcript"] = stats["reasons"].get("empty_transcript", 0) + 1
            continue

        df.at[idx, "transcription_text"] = clean
        # Overwrite cleaned text file
        try:
            with open(trans_path, "w", encoding="utf-8") as f:
                f.write(clean)
        except Exception:
            pass

        # ── Process audio ──────────────────────────────────────────────────
        if not audio_path or not os.path.exists(audio_path):
            df.at[idx, "skip_reason"] = "audio file missing"
            stats["skipped"] += 1
            stats["reasons"]["missing_audio"] = stats["reasons"].get("missing_audio", 0) + 1
            continue

        audio, ok, reason = process_audio(audio_path)
        if not ok:
            df.at[idx, "skip_reason"] = reason
            stats["skipped"] += 1
            stats["reasons"][reason[:30]] = stats["reasons"].get(reason[:30], 0) + 1
            continue

        # Save cleaned audio
        try:
            sf.write(audio_path, audio, TARGET_SR)
        except Exception as e:
            df.at[idx, "skip_reason"] = f"write error: {e}"
            stats["skipped"] += 1
            continue

        df.at[idx, "preprocessed"] = True
        stats["passed"] += 1

    df.to_csv(MANIFEST_CSV, index=False)

    # ── Write summary ──────────────────────────────────────────────────────
    summary_path = os.path.join(RESULTS_DIR, "preprocessing_summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(f"Preprocessing Summary\n{'='*40}\n")
        f.write(f"Total attempted : {len(df)}\n")
        f.write(f"Passed          : {stats['passed']}\n")
        f.write(f"Skipped         : {stats['skipped']}\n\n")
        f.write("Skip reasons:\n")
        for reason, count in stats["reasons"].items():
            f.write(f"  {reason}: {count}\n")

    logger.info(f"Passed: {stats['passed']} | Skipped: {stats['skipped']}")
    step_done(2, f"{stats['passed']} files preprocessed successfully")


if __name__ == "__main__":
    main()
