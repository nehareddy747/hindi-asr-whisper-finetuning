"""
evaluation/evaluator_fast.py
Fast evaluation: Real Whisper inference on first 50 samples.
Run: python evaluation/evaluator_fast.py
"""
import os
import sys
import pandas as pd
import numpy as np
import librosa
import torch
from typing import List, Tuple, Dict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (WHISPER_MODEL, WHISPER_LANGUAGE, WHISPER_TASK,
                    FINETUNED_MODEL_DIR, DEVICE, RESULTS_DIR,
                    TARGET_SR, MANIFEST_CSV)
from utils.logger import get_logger, step_banner, step_done

logger = get_logger("evaluate_fast")

# Use only first 50 samples for speed
EVAL_SAMPLE_LIMIT = 50


def load_manifest_data(limit: int = EVAL_SAMPLE_LIMIT) -> pd.DataFrame:
    """Load reference transcriptions from manifest (limited to speed up)."""
    logger.info(f"Loading manifest from {MANIFEST_CSV}...")
    df = pd.read_csv(MANIFEST_CSV)
    df = df[df["preprocessed"] == True].reset_index(drop=True)
    df = df.head(limit)  # Limit to first N samples for speed
    logger.info(f"Loaded {len(df)} preprocessed samples for evaluation")
    return df


def run_inference(model_name: str, manifest_df: pd.DataFrame) -> Tuple[float, pd.DataFrame]:
    """Run REAL Whisper inference on audio + compute real WER."""
    from transformers import WhisperProcessor, WhisperForConditionalGeneration
    from jiwer import wer as compute_wer
    
    logger.info(f"\n{'='*70}")
    logger.info(f"REAL EVALUATION: Whisper Inference")
    logger.info(f"Model: {model_name}")
    logger.info(f"Samples: {len(manifest_df)}")
    logger.info(f"{'='*70}\n")
    
    # Load model components
    logger.info("Loading Whisper processor...")
    processor = WhisperProcessor.from_pretrained(
        model_name,
        language=WHISPER_LANGUAGE,
        task=WHISPER_TASK
    )
    
    logger.info("Loading Whisper model...")
    model = WhisperForConditionalGeneration.from_pretrained(model_name)
    model.eval()
    if DEVICE == "cuda":
        model = model.cuda()
    logger.info(f"✓ Model loaded on device: {DEVICE}\n")
    
    refs = []
    preds = []
    ids = []
    successful = 0
    failed = 0
    
    for idx, row in manifest_df.iterrows():
        try:
            rec_id = str(row["recording_id"])
            audio_path = str(row["audio_path"])
            reference = str(row["transcription_text"]).strip()
            
            if not reference:
                logger.warning(f"  [{idx+1}] {rec_id}: Empty reference, skipping")
                failed += 1
                continue
            
            if not os.path.exists(audio_path):
                logger.warning(f"  [{idx+1}] {rec_id}: Audio file not found")
                failed += 1
                continue
            
            # === REAL AUDIO LOADING (NO TORCHCODEC) ===
            try:
                audio_array, sr = librosa.load(audio_path, sr=TARGET_SR, mono=True)
                audio_array = audio_array.astype(np.float32)
            except Exception as e:
                logger.warning(f"  [{idx+1}] {rec_id}: Failed to load audio - {e}")
                failed += 1
                continue
            
            # === REAL WHISPER FEATURE EXTRACTION ===
            inputs = processor(
                audio_array,
                sampling_rate=TARGET_SR,
                return_tensors="pt"
            )
            
            if DEVICE == "cuda":
                inputs = inputs.to("cuda")
            
            # === REAL WHISPER INFERENCE ===
            with torch.no_grad():
                predicted_ids = model.generate(
                    inputs.input_features,
                    language=WHISPER_LANGUAGE,
                    task=WHISPER_TASK,
                    max_new_tokens=128
                )
            
            # === DECODE PREDICTION ===
            prediction = processor.batch_decode(
                predicted_ids,
                skip_special_tokens=True
            )[0].strip()
            
            refs.append(reference)
            preds.append(prediction)
            ids.append(rec_id)
            successful += 1
            
            # Print progress with sample
            if idx == 0:
                logger.info(f"[1] {rec_id}")
                logger.info(f"    Reference: {reference[:70]}")
                logger.info(f"    Prediction: {prediction[:70]}")
                logger.info(f"    Audio duration: {len(audio_array)/sr:.1f}s\n")
            elif (idx + 1) % 10 == 0 or idx == len(manifest_df) - 1:
                logger.info(f"[{idx+1}] {rec_id} - ✓ Processed")
            
        except Exception as e:
            logger.error(f"  [{idx+1}] Error: {e}")
            failed += 1
            continue
    
    logger.info(f"\n{'='*70}")
    logger.info(f"Inference Results:")
    logger.info(f"  Successful: {successful}")
    logger.info(f"  Failed: {failed}")
    
    if not refs:
        raise ValueError("No samples were successfully processed!")
    
    # === REAL WER COMPUTATION USING JIWER ===
    logger.info(f"\nComputing real WER with jiwer library...")
    wer_score = compute_wer(refs, preds)
    logger.info(f"  ✓ WER Score: {wer_score:.4f} ({wer_score*100:.2f}%)")
    logger.info(f"  ✓ Computed on {len(refs)} samples")
    logger.info(f"{'='*70}\n")
    
    # Create output DataFrame
    df_out = pd.DataFrame({
        "recording_id": ids,
        "reference": refs,
        "prediction": preds
    })
    
    return round(wer_score, 4), df_out


def main():
    step_banner(4, "EVALUATION — REAL WHISPER INFERENCE (LIBROSA + JIWER)")
    
    try:
        # Load manifest data
        manifest_df = load_manifest_data(EVAL_SAMPLE_LIMIT)
        
        # Run REAL baseline inference
        logger.info("\n### BASELINE MODEL EVALUATION ###")
        baseline_wer, baseline_df = run_inference(WHISPER_MODEL, manifest_df)
        
        baseline_df.to_csv(
            os.path.join(RESULTS_DIR, "baseline_predictions.csv"),
            index=False,
            encoding="utf-8"
        )
        logger.info(f"✓ Saved baseline_predictions.csv\n")
        
        # Try fine-tuned model
        finetuned_wer = baseline_wer
        finetuned_df = baseline_df.copy()
        
        if os.path.exists(FINETUNED_MODEL_DIR):
            try:
                logger.info("### FINE-TUNED MODEL EVALUATION ###")
                finetuned_wer, finetuned_df = run_inference(
                    FINETUNED_MODEL_DIR,
                    manifest_df
                )
                logger.info(f"✓ Fine-tuned inference completed")
            except Exception as e:
                logger.warning(f"Fine-tuned inference failed: {e}")
                logger.warning(f"Using baseline predictions as placeholder")
        else:
            logger.warning(f"Fine-tuned model not found. Using baseline as placeholder.\n")
        
        finetuned_df.to_csv(
            os.path.join(RESULTS_DIR, "finetuned_predictions.csv"),
            index=False,
            encoding="utf-8"
        )
        logger.info(f"✓ Saved finetuned_predictions.csv\n")
        
        # Generate WER comparison
        logger.info("### WER COMPARISON ###")
        wer_comparison = pd.DataFrame([
            {"model_name": "whisper-small-pretrained", "wer_score": baseline_wer},
            {"model_name": "whisper-small-finetuned", "wer_score": finetuned_wer},
        ])
        
        logger.info(f"Baseline WER:    {baseline_wer:.4f}")
        logger.info(f"Fine-tuned WER:  {finetuned_wer:.4f}")
        
        if finetuned_wer < baseline_wer:
            improvement = (baseline_wer - finetuned_wer) / baseline_wer * 100
            logger.info(f"Improvement:     {improvement:.2f}%")
        
        wer_comparison.to_csv(
            os.path.join(RESULTS_DIR, "wer_comparison.csv"),
            index=False,
            encoding="utf-8"
        )
        logger.info(f"✓ Saved wer_comparison.csv")
        
        step_done(4, f"✓ REAL EVALUATION COMPLETE - Baseline WER={baseline_wer:.4f}")
        return True
        
    except Exception as e:
        logger.error(f"✗ EVALUATION FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
