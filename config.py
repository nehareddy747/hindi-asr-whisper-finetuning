import os
import torch

# ── Paths ──────────────────────────────────────────────────────────────────
BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
OUTPUTS_DIR     = os.path.join(BASE_DIR, "outputs")
AUDIO_DIR       = os.path.join(OUTPUTS_DIR, "audio")
TRANS_DIR       = os.path.join(OUTPUTS_DIR, "transcriptions")
META_DIR        = os.path.join(OUTPUTS_DIR, "metadata")
MODELS_DIR      = os.path.join(OUTPUTS_DIR, "models")
RESULTS_DIR     = os.path.join(OUTPUTS_DIR, "results")
LOGS_DIR        = os.path.join(OUTPUTS_DIR, "logs")
HF_DATASET_DIR  = os.path.join(OUTPUTS_DIR, "hf_dataset")

MANIFEST_CSV       = os.path.join(OUTPUTS_DIR, "manifest.csv")
UNIQUE_WORDS_FILE  = os.path.join(OUTPUTS_DIR, "unique_words.txt")

# ── Device ─────────────────────────────────────────────────────────────────
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ── Model ──────────────────────────────────────────────────────────────────
WHISPER_MODEL      = "openai/whisper-small"
WHISPER_LANGUAGE   = "hi"
WHISPER_TASK       = "transcribe"
FINETUNED_MODEL_DIR = os.path.join(MODELS_DIR, "whisper-hindi-finetuned", "final")

# ── Data download ──────────────────────────────────────────────────────────
GCS_BASE      = "https://storage.googleapis.com/upload_goai"
EXAMPLE_URL   = f"{GCS_BASE}/967179/825780_transcription.json"
BATCH_SIZE    = 50
BATCH_DELAY   = 1.0   # seconds between batches
MIN_DURATION  = 1.0   # seconds
MAX_DURATION  = 30.0  # seconds
TARGET_SR     = 16000

# ── Training ───────────────────────────────────────────────────────────────
TRAIN_EPOCHS          = 3
TRAIN_BATCH_SIZE      = 8
EVAL_BATCH_SIZE       = 8
GRAD_ACCUM_STEPS      = 2
LEARNING_RATE         = 1e-5
WARMUP_STEPS          = 100
LOGGING_STEPS         = 25
MAX_TRAIN_HOURS       = 2.0   # stop after this if exceeded

# ── FLEURS ─────────────────────────────────────────────────────────────────
FLEURS_CONFIG = "hi_in"
FLEURS_SPLIT  = "test"

# ── Sampling ───────────────────────────────────────────────────────────────
ERROR_SAMPLE_COUNT = 25
RANDOM_SEED        = 42

# Create all dirs on import
for d in [AUDIO_DIR, TRANS_DIR, META_DIR, MODELS_DIR, RESULTS_DIR,
          LOGS_DIR, HF_DATASET_DIR]:
    os.makedirs(d, exist_ok=True)
