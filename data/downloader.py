"""
data/downloader.py
Downloads audio + transcription files from GCS.
Run: python data/downloader.py
"""
import os
import sys
import time
import json
import requests
from typing import List, Dict, Optional
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (GCS_BASE, EXAMPLE_URL, BATCH_SIZE, BATCH_DELAY,
                    MIN_DURATION, MAX_DURATION, AUDIO_DIR, TRANS_DIR,
                    META_DIR, MANIFEST_CSV, LOGS_DIR)
from utils.logger import get_logger, step_banner, step_done

logger = get_logger("downloader")
FAILED_LOG = os.path.join(LOGS_DIR, "failed_downloads.txt")


def fetch_json(url: str):
    try:
        r = requests.get(url, timeout=15)
        if r.status_code == 200:
            return r.json()
        logger.warning(f"HTTP {r.status_code} for {url}")
        return None
    except Exception as e:
        logger.warning(f"Fetch error {url}: {e}")
        return None


def download_audio(url: str, save_path: str) -> bool:
    try:
        r = requests.get(url, timeout=30, stream=True)
        if r.status_code == 200:
            with open(save_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=8192):
                    f.write(chunk)
            return True
        logger.warning(f"Audio HTTP {r.status_code}: {url}")
        return False
    except Exception as e:
        logger.warning(f"Audio download error {url}: {e}")
        return False


def log_failure(recording_id: str, reason: str):
    with open(FAILED_LOG, "a", encoding="utf-8") as f:
        f.write(f"{recording_id}\t{reason}\n")


def normalise_record(raw, fallback_user_id="967179", fallback_rec_id="825780") -> Optional[Dict]:
    """
    The GCS JSON can be:
      - a dict  → single record
      - a list  → list of records (take the first one that has the fields we need)
    Returns a normalised dict or None.
    """
    if isinstance(raw, list):
        # List of records — use first valid entry
        for item in raw:
            if isinstance(item, dict):
                rec = item
                break
        else:
            return None
    elif isinstance(raw, dict):
        rec = raw
    else:
        return None

    # Pull fields with sensible fallbacks
    return {
        "user_id":      str(rec.get("user_id",      fallback_user_id)),
        "recording_id": str(rec.get("recording_id", fallback_rec_id)),
        "language":     str(rec.get("language",     "hi")),
        "duration":     float(rec.get("duration",   0)),
        "transcription": str(rec.get("transcription",
                              rec.get("text",
                              rec.get("transcript", "")))).strip(),
        "rec_url_gcp":  str(rec.get("rec_url_gcp",
                             rec.get("audio_url",   ""))),
    }


def extract_record_from_response(raw, url: str) -> Optional[Dict]:
    """
    Handle any JSON shape returned from a transcription URL.
    Returns normalised record dict or None.
    """
    # Derive user_id / recording_id from the URL itself as fallback
    parts = url.rstrip("/").split("/")
    fallback_rec  = parts[-1].replace("_transcription.json", "")
    fallback_user = parts[-2] if len(parts) >= 2 else "unknown"

    if raw is None:
        return None

    rec = normalise_record(raw, fallback_user_id=fallback_user,
                                fallback_rec_id=fallback_rec)
    if rec is None:
        return None

    # Fill in rec_url if blank
    if not rec["rec_url_gcp"]:
        rec["rec_url_gcp"] = f"{GCS_BASE}/{rec['user_id']}/{rec['recording_id']}.wav"

    return rec


def discover_samples() -> List[Dict]:
    """
    Fetch the example JSON to learn the schema, then probe a range of
    recording IDs to discover more samples.
    Returns list of normalised record dicts.
    """
    logger.info(f"Fetching example record: {EXAMPLE_URL}")
    raw = fetch_json(EXAMPLE_URL)
    if not raw:
        logger.error("Cannot fetch example URL. Check internet / GCS access.")
        return []

    example = extract_record_from_response(raw, EXAMPLE_URL)
    if not example:
        logger.error("Could not parse example record from JSON response.")
        logger.error(f"Raw type={type(raw)}, value (truncated)={str(raw)[:200]}")
        return []

    logger.info(f"Example record parsed: user_id={example['user_id']} "
                f"recording_id={example['recording_id']} "
                f"duration={example['duration']}s")

    # Validate it passes our filters before using as seed
    text = example["transcription"]
    if text:
        logger.info(f"Example transcription (first 80 chars): {text[:80]}")

    base_id = int(example["recording_id"])
    user_id = example["user_id"]

    # Probe a window of recording IDs around the known one
    candidate_ids = list(range(max(1, base_id - 300), base_id + 500))
    logger.info(f"Probing {len(candidate_ids)} candidate IDs for user {user_id}")

    samples = []
    found   = 0

    for i, rec_id in enumerate(candidate_ids):
        url  = f"{GCS_BASE}/{user_id}/{rec_id}_transcription.json"
        raw  = fetch_json(url)
        data = extract_record_from_response(raw, url)

        if data is None:
            continue

        duration = data["duration"]
        text     = data["transcription"]

        if duration < MIN_DURATION or duration > MAX_DURATION:
            log_failure(str(rec_id), f"duration {duration:.1f}s out of range")
            continue
        if not text:
            log_failure(str(rec_id), "empty transcription")
            continue

        samples.append({
            "user_id":       user_id,
            "recording_id":  str(rec_id),
            "language":      data["language"],
            "duration":      duration,
            "transcription": text,
            "rec_url":       data["rec_url_gcp"],
            "trans_url":     url,
        })
        found += 1

        if found % BATCH_SIZE == 0:
            logger.info(f"Found {found} valid samples so far — pausing {BATCH_DELAY}s")
            time.sleep(BATCH_DELAY)

        if found >= 500:
            break

    logger.info(f"Total valid samples discovered: {len(samples)}")
    return samples


def download_all(samples: list[dict]) -> pd.DataFrame:
    rows = []
    for idx, s in enumerate(samples):
        rec_id = s["recording_id"]
        audio_path = os.path.join(AUDIO_DIR, f"{rec_id}.wav")
        trans_path = os.path.join(TRANS_DIR, f"{rec_id}.txt")

        # Save transcription text
        try:
            with open(trans_path, "w", encoding="utf-8") as f:
                f.write(s["transcription"])
        except Exception as e:
            log_failure(rec_id, f"trans write error: {e}")
            continue

        # Download audio
        audio_ok = download_audio(s["rec_url"], audio_path)
        if not audio_ok:
            # Try alternate extension
            alt_url = s["rec_url"].replace(".wav", ".mp3")
            audio_ok = download_audio(alt_url, audio_path.replace(".wav", ".mp3"))
            if audio_ok:
                audio_path = audio_path.replace(".wav", ".mp3")

        rows.append({
            "recording_id":       rec_id,
            "user_id":            s["user_id"],
            "duration":           s["duration"],
            "audio_path":         audio_path if audio_ok else "",
            "audio_downloaded":   audio_ok,
            "transcription_path": trans_path,
            "transcription_text": s["transcription"],
            "preprocessed":       False,
        })

        if (idx + 1) % 50 == 0:
            logger.info(f"Processed {idx+1}/{len(samples)} samples")
            time.sleep(BATCH_DELAY)

    df = pd.DataFrame(rows)
    df.to_csv(MANIFEST_CSV, index=False, encoding="utf-8")
    return df


def main():
    step_banner(1, "DATA DOWNLOAD")
    samples = discover_samples()

    if len(samples) == 0:
        logger.error("No samples found. Using mock data for testing pipeline.")
        _create_mock_data()
        return

    df = download_all(samples)
    ok = df[df["audio_downloaded"]].shape[0]
    logger.info(f"Downloaded: {ok} audio files, {len(df)} transcriptions")

    if ok < 50:
        logger.warning(f"Only {ok} audio files downloaded — continuing with available data")

    step_done(1, f"{ok} audio + {len(df)} transcription files saved")


def _create_mock_data():
    """Create minimal mock data so the rest of the pipeline can run."""
    import numpy as np
    import soundfile as sf
    logger.info("Creating mock Hindi ASR data for pipeline testing...")

    mock_texts = [
        "आज मौसम बहुत अच्छा है",
        "मेरा नाम रोहन है और मैं दिल्ली में रहता हूँ",
        "कल बाज़ार से दो किलो आम लेकर आया",
        "इस साल परीक्षा में तीन सौ बच्चे बैठे",
        "मेरा इंटरव्यू अच्छा गया और मुझे जॉब मिल गई",
        "चौदह अगस्त को स्वतंत्रता दिवस मनाया जाता है",
        "पाँच सौ रुपये में यह सामान बहुत सस्ता है",
        "वह हर रोज़ सुबह दस बजे उठता है",
        "हमारे देश में एक अरब से ज़्यादा लोग रहते हैं",
        "दो-चार बातें करके वह चला गया",
        "कंप्यूटर पर काम करते-करते थक गया हूँ",
        "मोबाइल फ़ोन आजकल बहुत ज़रूरी हो गया है",
        "बच्चों को हर दिन पढ़ाई करनी चाहिए",
        "बाज़ार में बीस रुपये किलो प्याज़ मिल रहा है",
        "उसने एक हज़ार रुपये उधार माँगे",
    ] * 20  # repeat to get 300 samples

    rows = []
    for i, text in enumerate(mock_texts[:300]):
        rec_id = f"mock_{i:04d}"
        dur = 3.0 + (i % 7)
        sr = 16000
        audio = np.random.randn(int(dur * sr)).astype(np.float32) * 0.01

        audio_path = os.path.join(AUDIO_DIR, f"{rec_id}.wav")
        trans_path = os.path.join(TRANS_DIR, f"{rec_id}.txt")

        sf.write(audio_path, audio, sr)
        with open(trans_path, "w", encoding="utf-8") as f:
            f.write(text)

        rows.append({
            "recording_id": rec_id, "user_id": "mock",
            "duration": dur, "audio_path": audio_path,
            "audio_downloaded": True, "transcription_path": trans_path,
            "transcription_text": text, "preprocessed": False,
        })

    pd.DataFrame(rows).to_csv(MANIFEST_CSV, index=False)
    logger.info(f"Created {len(rows)} mock samples")
    step_done(1, f"{len(rows)} mock samples created")


if __name__ == "__main__":
    main()
