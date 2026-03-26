"""
training/train.py
Builds HuggingFace dataset and fine-tunes Whisper-small on Hindi data.
Run: python training/train.py
"""
import os
import sys
import time
import json
import numpy as np
import pandas as pd
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (MANIFEST_CSV, HF_DATASET_DIR, WHISPER_MODEL,
                    WHISPER_LANGUAGE, WHISPER_TASK, FINETUNED_MODEL_DIR,
                    DEVICE, TARGET_SR, TRAIN_EPOCHS, TRAIN_BATCH_SIZE,
                    EVAL_BATCH_SIZE, GRAD_ACCUM_STEPS, LEARNING_RATE,
                    WARMUP_STEPS, LOGGING_STEPS, RESULTS_DIR, MAX_TRAIN_HOURS)
from utils.logger import get_logger, step_banner, step_done

logger = get_logger("train")


def build_hf_dataset():
    import librosa
    import numpy as np
    from datasets import Dataset, DatasetDict
    from transformers import WhisperFeatureExtractor, WhisperTokenizer

    logger.info("Loading manifest...")
    df = pd.read_csv(MANIFEST_CSV)
    df = df[df["preprocessed"] == True].reset_index(drop=True)
    logger.info(f"Using {len(df)} preprocessed samples")

    feature_extractor = WhisperFeatureExtractor.from_pretrained(WHISPER_MODEL)
    tokenizer = WhisperTokenizer.from_pretrained(
        WHISPER_MODEL, language=WHISPER_LANGUAGE, task=WHISPER_TASK)

    input_features_list = []
    labels_list = []
    skipped = 0

    for idx, row in df.iterrows():
        try:
            audio_path = str(row["audio_path"])
            if not os.path.exists(audio_path):
                skipped += 1
                continue

            # Load directly with librosa — no torchcodec or av needed
            audio_array, sr = librosa.load(audio_path, sr=TARGET_SR, mono=True)
            audio_array = audio_array.astype(np.float32)

            inputs = feature_extractor(
                audio_array,
                sampling_rate=TARGET_SR,
                return_tensors="pt"
            )
            input_features_list.append(
                inputs.input_features[0].numpy().tolist()
            )

            text = str(row["transcription_text"])
            label_ids = tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=448
            ).input_ids[0].numpy().tolist()
            labels_list.append(label_ids)

        except Exception as e:
            logger.warning(f"Skipping {row['recording_id']}: {e}")
            skipped += 1
            continue

        if (idx + 1) % 50 == 0:
            logger.info(f"Processed {idx+1}/{len(df)} samples")

    logger.info(f"Done: {len(input_features_list)} samples, {skipped} skipped")

    dataset = Dataset.from_dict({
        "input_features": input_features_list,
        "labels": labels_list,
    })

    split = dataset.train_test_split(test_size=0.1, seed=42)
    dd = DatasetDict({"train": split["train"], "validation": split["test"]})
    dd.save_to_disk(HF_DATASET_DIR)
    logger.info(f"Dataset saved: train={len(dd['train'])}, val={len(dd['validation'])}")
    return dd, tokenizer, feature_extractor
def fine_tune(dd, tokenizer, feature_extractor):
    import dataclasses
    from transformers import (WhisperForConditionalGeneration, Seq2SeqTrainer,
                              Seq2SeqTrainingArguments, WhisperProcessor)
    from evaluate import load as eval_load

    wer_metric = eval_load("wer")

    model = WhisperForConditionalGeneration.from_pretrained(WHISPER_MODEL)
    model.config.forced_decoder_ids = None
    model.config.suppress_tokens    = []
    model.generation_config.language = WHISPER_LANGUAGE
    model.generation_config.task     = WHISPER_TASK

    @dataclasses.dataclass
    class DataCollator:
        processor: object
        def __call__(self, features):
            input_features = [{"input_features": f["input_features"]} for f in features]
            batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")
            label_features = [{"input_ids": f["labels"]} for f in features]
            labels_batch   = self.processor.tokenizer.pad(label_features, return_tensors="pt")
            labels = labels_batch["input_ids"].masked_fill(
                labels_batch.attention_mask.ne(1), -100)
            if (labels[:, 0] == self.processor.tokenizer.bos_token_id).all():
                labels = labels[:, 1:]
            batch["labels"] = labels
            return batch

    processor    = WhisperProcessor.from_pretrained(
        WHISPER_MODEL, language=WHISPER_LANGUAGE, task=WHISPER_TASK)
    data_collator = DataCollator(processor=processor)

    def compute_metrics(pred):
        pred_ids  = pred.predictions
        label_ids = pred.label_ids
        label_ids[label_ids == -100] = tokenizer.pad_token_id
        preds = tokenizer.batch_decode(pred_ids,  skip_special_tokens=True)
        refs  = tokenizer.batch_decode(label_ids, skip_special_tokens=True)
        wer   = wer_metric.compute(predictions=preds, references=refs)
        return {"wer": round(wer, 4)}

    # Reduce batch if small dataset
    n_train = len(dd["train"])
    batch_size = TRAIN_BATCH_SIZE if n_train >= 100 else 2

    args = Seq2SeqTrainingArguments(
        output_dir                  = os.path.join(os.path.dirname(FINETUNED_MODEL_DIR)),
        num_train_epochs            = TRAIN_EPOCHS,
        per_device_train_batch_size = batch_size,
        per_device_eval_batch_size  = EVAL_BATCH_SIZE,
        gradient_accumulation_steps = GRAD_ACCUM_STEPS,
        learning_rate               = LEARNING_RATE,
        warmup_steps                = WARMUP_STEPS,
        evaluation_strategy         = "epoch",
        save_strategy               = "epoch",
        load_best_model_at_end      = True,
        metric_for_best_model       = "wer",
        greater_is_better           = False,
        fp16                        = (DEVICE == "cuda"),
        predict_with_generate       = True,
        generation_max_length       = 225,
        logging_steps               = LOGGING_STEPS,
        report_to                   = "none",
    )

    trainer = Seq2SeqTrainer(
        model         = model,
        args          = args,
        train_dataset = dd["train"],
        eval_dataset  = dd["validation"],
        tokenizer     = tokenizer,
        data_collator = data_collator,
        compute_metrics = compute_metrics,
    )

    logger.info("Starting fine-tuning...")
    start = time.time()
    trainer.train()
    elapsed = (time.time() - start) / 3600

    # Save training log
    log_path = os.path.join(RESULTS_DIR, "training_log.csv")
    if trainer.state.log_history:
        pd.DataFrame(trainer.state.log_history).to_csv(log_path, index=False)

    os.makedirs(FINETUNED_MODEL_DIR, exist_ok=True)
    trainer.save_model(FINETUNED_MODEL_DIR)
    tokenizer.save_pretrained(FINETUNED_MODEL_DIR)
    logger.info(f"Fine-tuning done in {elapsed:.2f}h. Model saved to {FINETUNED_MODEL_DIR}")
    return model, tokenizer


def main():
    step_banner(3, "BUILD DATASET + FINE-TUNE")
    dd, tokenizer, feature_extractor = build_hf_dataset()
    fine_tune(dd, tokenizer, feature_extractor)
    step_done(3, "Fine-tuning complete — model saved")


if __name__ == "__main__":
    main()
