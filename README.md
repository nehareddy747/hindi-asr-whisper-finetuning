# Hindi ASR Project
### Josh Talks — AI Researcher Intern Assignment

Complete end-to-end pipeline for Hindi ASR fine-tuning, error analysis,
cleanup, spelling classification, and lattice WER evaluation.

---

## Project Structure

```
hindi_asr_project/
├── run_all.py                  ← Master script — runs everything
├── config.py                   ← All settings in one place
├── requirements.txt
├── cleanup_pipeline.py         ← Q2: number normalization + English tagging
├── spelling_check.py           ← Q3: spelling classification
├── lattice_wer.py              ← Q4: lattice-based WER
├── data/
│   └── downloader.py           ← Downloads audio + transcriptions from GCS
├── preprocessing/
│   └── preprocess.py           ← Resamples audio, cleans text
├── training/
│   └── train.py                ← Builds HF dataset + fine-tunes Whisper
├── evaluation/
│   └── evaluate.py             ← WER on FLEURS (baseline + fine-tuned)
├── analysis/
│   └── error_analysis.py       ← Samples 25 errors, taxonomy, fix
└── utils/
    └── logger.py               ← Shared logging utilities
```

---

## Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the full pipeline (recommended)
```bash
python run_all.py
```

### 3. Run individual steps
```bash
python data/downloader.py           # Step 1: Download data
python preprocessing/preprocess.py  # Step 2: Clean audio + text
python training/train.py            # Step 3: Fine-tune Whisper
python evaluation/evaluate.py       # Step 4: Evaluate WER
python analysis/error_analysis.py   # Step 5: Error taxonomy + fix
python cleanup_pipeline.py          # Step 6 (Q2): Cleanup pipeline
python spelling_check.py            # Step 7 (Q3): Spell check
python lattice_wer.py               # Step 8 (Q4): Lattice WER
```

---

## Output Files (all saved to outputs/results/)

| File | Contents |
|------|----------|
| `wer_comparison.csv` | Baseline vs fine-tuned WER table |
| `error_taxonomy.md` | Error categories with examples |
| `error_samples_25.csv` | 25 stratified error samples |
| `before_after_fix.csv` | Number normalization fix results |
| `cleanup_examples.csv` | Q2 pipeline output |
| `word_classification.csv` | Q3 spelling labels + confidence |
| `lattice_wer_comparison.csv` | Q4 standard vs lattice WER |

---

## Notes

- GPU is used automatically if available (`cuda`). CPU works but training is slow.
- If GCS data is inaccessible, the downloader creates mock data automatically.
- FLEURS falls back to training split if test split fails to load.
- Training stops after 1 epoch if it exceeds 2 hours.
- All steps are fault-tolerant — a failed step logs the error and continues.
- Logs are saved to `outputs/logs/execution_log.txt`.
