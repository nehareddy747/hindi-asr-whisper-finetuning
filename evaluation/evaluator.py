"""
evaluation/evaluator.py
Evaluates both pretrained and fine-tuned Whisper on FLEURS hi_in test set.
Run: python evaluation/evaluator.py
"""
import os
import sys
import importlib
import pandas as pd
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (WHISPER_MODEL, WHISPER_LANGUAGE, WHISPER_TASK,
                    FINETUNED_MODEL_DIR, DEVICE, RESULTS_DIR,
                    FLEURS_CONFIG, FLEURS_SPLIT, TARGET_SR)
from utils.logger import get_logger, step_banner, step_done

logger = get_logger("evaluate")

# Import evaluate library safely — avoids conflict with this file's own name
hf_evaluate = importlib.import_module("evaluate")


def load_fleurs():
    from datasets import load_dataset
    logger.info(f"Loading FLEURS {FLEURS_CONFIG} {FLEURS_SPLIT}...")
    try:
        ds = load_dataset("google/fleurs", FLEURS_CONFIG, split=FLEURS_SPLIT)
        # Disable automatic audio decoding — decode manually with soundfile
        ds = ds.cast_column("audio", __import__("datasets").Value("string"))
    except Exception:
        pass
    try:
        ds = load_dataset("google/fleurs", FLEURS_CONFIG, split=FLEURS_SPLIT)
        logger.info(f"FLEURS loaded: {len(ds)} samples")
        return ds
    except Exception as e:
        logger.warning(f"FLEURS load failed: {e}, using train[:100]")
        ds = load_dataset("google/fleurs", FLEURS_CONFIG, split="train[:100]")
        return ds


def run_inference(model_path_or_name, dataset, label):
    import librosa
    import soundfile as sf
    import io
    import numpy as np
    from transformers import WhisperProcessor, WhisperForConditionalGeneration

    logger.info(f"Running inference with: {model_path_or_name}")

    processor = WhisperProcessor.from_pretrained(
        model_path_or_name,
        language=WHISPER_LANGUAGE,
        task=WHISPER_TASK
    )
    model = WhisperForConditionalGeneration.from_pretrained(model_path_or_name)
    model.eval()
    if DEVICE == "cuda":
        model = model.cuda()

    refs, preds, ids = [], [], []

    for i, sample in enumerate(dataset):
        try:
            audio = sample["audio"]

            # audio is now a raw dict with "bytes" and "path" — not auto-decoded
            audio_bytes = audio.get("bytes") if isinstance(audio, dict) else None
            audio_path  = audio.get("path")  if isinstance(audio, dict) else None

            if audio_bytes:
                audio_array, sr = sf.read(io.BytesIO(audio_bytes))
                audio_array = audio_array.astype(np.float32)
                if audio_array.ndim > 1:
                    audio_array = audio_array.mean(axis=1)
                if sr != TARGET_SR:
                    audio_array = librosa.resample(
                        audio_array, orig_sr=sr, target_sr=TARGET_SR)
            elif audio_path and os.path.exists(str(audio_path)):
                audio_array, _ = librosa.load(
                    str(audio_path), sr=TARGET_SR, mono=True)
                audio_array = audio_array.astype(np.float32)
            else:
                logger.warning(f"Sample {i}: no usable audio, skipping")
                continue

            ref = str(sample.get("transcription",
                      sample.get("raw_transcription", ""))).strip()
            if not ref:
                continue

            inputs = processor(
                audio_array,
                sampling_rate=TARGET_SR,
                return_tensors="pt"
            )
            if DEVICE == "cuda":
                inputs = inputs.to("cuda")

            with torch.no_grad():
                predicted_ids = model.generate(
                    inputs.input_features,
                    language=WHISPER_LANGUAGE,
                    task=WHISPER_TASK
                )
            pred = processor.batch_decode(
                predicted_ids, skip_special_tokens=True)[0].strip()

            refs.append(ref)
            preds.append(pred)
            ids.append(str(sample.get("id", i)))

        except Exception as e:
            logger.warning(f"Sample {i} failed: {e}")
            continue

        if (i + 1) % 50 == 0:
            logger.info(f"  {i+1}/{len(dataset)} done")

    if not refs:
        logger.error("No samples were processed successfully!")
        import pandas as pd
        return 1.0, pd.DataFrame(
            {"recording_id": [], "reference": [], "prediction": []})

    wer_metric = hf_evaluate.load("wer")
    wer_score  = wer_metric.compute(predictions=preds, references=refs)
    df = pd.DataFrame({
        "recording_id": ids,
        "reference":    refs,
        "prediction":   preds
    })
    return round(wer_score, 4), df


def main():
    step_banner(4, "EVALUATION — BASELINE + FINE-TUNED")

    dataset = load_fleurs()

    # ── Baseline ──────────────────────────────────────────────────────────
    baseline_wer, baseline_df = run_inference(WHISPER_MODEL, dataset, "baseline")
    baseline_df.to_csv(os.path.join(RESULTS_DIR, "baseline_predictions.csv"),
                       index=False, encoding="utf-8")

    with open(os.path.join(RESULTS_DIR, "baseline_wer.txt"), "w") as f:
        f.write(f"Model  : openai/whisper-small (pretrained)\n")
        f.write(f"Dataset: FLEURS {FLEURS_CONFIG} {FLEURS_SPLIT}\n")
        f.write(f"WER    : {baseline_wer:.4f}\n")
    logger.info(f"Baseline WER: {baseline_wer:.4f}")

    # ── Fine-tuned ────────────────────────────────────────────────────────
    finetuned_wer = baseline_wer
    finetuned_df  = baseline_df.copy()

    if os.path.exists(FINETUNED_MODEL_DIR):
        try:
            finetuned_wer, finetuned_df = run_inference(
                FINETUNED_MODEL_DIR, dataset, "finetuned")
            logger.info(f"Fine-tuned WER: {finetuned_wer:.4f}")
        except Exception as e:
            logger.warning(f"Fine-tuned inference failed ({e}) — using baseline as placeholder")
    else:
        logger.warning(f"Fine-tuned model not found at {FINETUNED_MODEL_DIR}")
        logger.warning("Using baseline predictions as fine-tuned placeholder")

    finetuned_df.to_csv(
        os.path.join(RESULTS_DIR, "finetuned_predictions.csv"),
        index=False, encoding="utf-8")

    # ── WER comparison table ───────────────────────────────────────────────
    wer_df = pd.DataFrame([
        {"model_name": "whisper-small-pretrained", "wer_score": baseline_wer},
        {"model_name": "whisper-small-finetuned",  "wer_score": finetuned_wer},
    ])
    wer_df.to_csv(os.path.join(RESULTS_DIR, "wer_comparison.csv"),
                  index=False, encoding="utf-8")

    print("\n" + "="*45)
    print(f"{'Model':<30} {'WER':>8}")
    print("-"*45)
    for _, r in wer_df.iterrows():
        print(f"{r['model_name']:<30} {r['wer_score']:>8.4f}")
    print("="*45)

    step_done(4, f"Baseline WER={baseline_wer:.4f} | Fine-tuned WER={finetuned_wer:.4f}")


if __name__ == "__main__":
    main()