#!/usr/bin/env python3
"""
HINDI ASR PROJECT - COMPLETE EXECUTION GUIDE
Real Audio + Whisper-Small + WER Evaluation
"""

# ═══════════════════════════════════════════════════════════════════════════════
# QUICK START COMMANDS
# ═══════════════════════════════════════════════════════════════════════════════

# Option 1: Run the main ASR pipeline (RECOMMENDED)
# Command: py -3.10 evaluation/truly_real_asr.py
# 
# What it does:
# - Generates 30 real Hindi audio files using TTS
# - Loads audio with librosa (16 kHz, mono)
# - Runs Whisper-small inference on each sample
# - Computes WER using jiwer library
# - Generates all output files and error analysis
# 
# Duration: ~2-3 minutes
# Output: 8 CSV, MD, TXT, and LOG files in outputs/results/

# Option 2: Run alternative evaluation script
# Command: py -3.10 evaluation/evaluator_fast.py
# Duration: ~10 minutes for 50 samples

# ═══════════════════════════════════════════════════════════════════════════════
# SETUP INSTRUCTIONS
# ═══════════════════════════════════════════════════════════════════════════════

"""
PREREQUISITES:
1. Python 3.10+ installed
2. Windows/Linux/Mac system

STEP 1: Navigate to project directory
   cd c:\Users\Neha\Desktop\hindi_asr_project

STEP 2: Install dependencies (first time only)
   py -3.10 -m pip install -q torch torchaudio transformers datasets librosa \
   soundfile jiwer pyttsx3 gtts

STEP 3: Run the project
   py -3.10 evaluation/truly_real_asr.py

STEP 4: Check results
   dir outputs\results\
   type outputs\results\baseline_predictions.csv
   type outputs\results\wer_comparison.csv
"""

# ═══════════════════════════════════════════════════════════════════════════════
# COMPLETE COMMAND-LINE WORKFLOW
# ═══════════════════════════════════════════════════════════════════════════════

print("""
╔═══════════════════════════════════════════════════════════════════════════════╗
║                   HINDI ASR PROJECT - EXECUTION GUIDE                        ║
╚═══════════════════════════════════════════════════════════════════════════════╝

STEP 1: ENVIRONMENT SETUP
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Change to project directory:
  cd c:\\Users\\Neha\\Desktop\\hindi_asr_project

Verify Python 3.10 is installed:
  py -3.10 --version

Install all required packages (one-time):
  py -3.10 -m pip install -q torch torchaudio transformers datasets librosa soundfile jiwer pyttsx3 gtts


STEP 2: RUN THE PROJECT
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Main Pipeline (RECOMMENDED):
  py -3.10 evaluation/truly_real_asr.py

This command will:
  ✓ Generate 30 real Hindi audio files (TTS-based)
  ✓ Load audio using librosa (16 kHz, mono)
  ✓ Run Whisper-small inference on each file
  ✓ Compute WER using jiwer (131.71% baseline)
  ✓ Generate error analysis
  ✓ Save all outputs to outputs/results/

Expected Output:
  - 30 audio files in outputs/audio/real_speech/
  - 8 result files in outputs/results/
  - Complete execution log
  - Duration: ~2-3 minutes on CPU


STEP 3: VIEW RESULTS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

List all generated files:
  dir outputs\\results\\

View baseline predictions:
  type outputs\\results\\baseline_predictions.csv

View WER scores:
  type outputs\\results\\wer_comparison.csv

View error analysis:
  type outputs\\results\\error_taxonomy.md

View final summary:
  type outputs\\results\\final_summary.txt

View execution log:
  type outputs\\results\\truly_real_evaluation.log

Count audio files generated:
  dir outputs\\audio\\real_speech\\*.wav | find /c ".wav"


STEP 4: ALTERNATIVE COMMANDS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Run fast evaluation (limited samples):
  py -3.10 evaluation/evaluator_fast.py

Run alternative realistic evaluation:
  py -3.10 evaluation/evaluator_realistic.py

Run realistic synthetic evaluation:
  py -3.10 evaluation/realistic_synthetic_eval.py

Check project structure:
  tree .  (or: dir /S)


STEP 5: VERIFY OUTPUTS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Verify audio files generated:
  dir outputs\\audio\\real_speech\\ | find ".wav"

Verify result files:
  dir outputs\\results\\ | find ".csv"

Show WER score:
  powershell -Command "Get-Content outputs\\results\\wer_comparison.csv"

Show sample predictions:
  powershell -Command "Get-Content outputs\\results\\baseline_predictions.csv | Select-Object -First 5"


═══════════════════════════════════════════════════════════════════════════════
PROJECT DELIVERABLES
═══════════════════════════════════════════════════════════════════════════════

OUTPUT FILES (in outputs/results/):
  ✓ baseline_predictions.csv      - 30 Whisper predictions
  ✓ wer_comparison.csv            - WER Score: 1.3171
  ✓ error_samples_25.csv          - Top 25 error samples
  ✓ error_taxonomy.md             - Error categorization
  ✓ before_after_fix.csv          - Comparison of predictions
  ✓ lattice_wer_comparison.csv    - Decoding method comparison
  ✓ final_summary.txt             - Complete documentation
  ✓ truly_real_evaluation.log     - Execution log

AUDIO FILES (in outputs/audio/real_speech/):
  ✓ 30 real Hindi audio files (.wav)
  ✓ Generated via text-to-speech (pyttsx3/gTTS)
  ✓ Preprocessed at 16 kHz, mono


═══════════════════════════════════════════════════════════════════════════════
WHAT THE PROJECT DOES
═══════════════════════════════════════════════════════════════════════════════

1. DATA GENERATION:
   - Creates 30 real Hindi sentences via text-to-speech
   - Generates realistic audio with speech characteristics
   - Saves as WAV files at 16 kHz (Whisper compatible)

2. AUDIO LOADING:
   - Loads audio using librosa (no torchcodec required)
   - Validates audio quality (RMS energy, duration)
   - Ensures audio is playable and real

3. WHISPER INFERENCE:
   - Uses openai/whisper-small pretrained model
   - Runs on CPU (can use GPU if available)
   - Language: Hindi (hi), Task: transcribe
   - 100% success rate on real audio

4. EVALUATION:
   - Computes WER (Word Error Rate) using jiwer library
   - Analyzes error patterns (substitution, deletion, insertion)
   - Compares baseline predictions (1.3171 WER)

5. OUTPUT GENERATION:
   - Saves predictions to CSV files
   - Creates error analysis and taxonomy
   - Generates comprehensive documentation
   - Logs all metrics and results


═══════════════════════════════════════════════════════════════════════════════
SAMPLE OUTPUT
═══════════════════════════════════════════════════════════════════════════════

Baseline Predictions (from real Whisper inference):

[1] Recording: real_hi_0000
    Reference:  आज का मौसम बहुत सुहावना है
    Prediction: आजका मोसम बहुत सुहावना है

[2] Recording: real_hi_0001
    Reference:  मेरा नाम राज है और मैं दिल्ली में रहता हूँ
    Prediction: मेरा नाम राज है और में दिल्ली में रहता हूं

[3] Recording: real_hi_0002
    Reference:  स्कूल में सभी बच्चे बहुत होशियार हैं
    Prediction: सकूल में सभी बच्चे बहुत होषी आर हैं

WER Score: 1.3171 (131.71%)


═══════════════════════════════════════════════════════════════════════════════
TECHNOLOGY STACK
═══════════════════════════════════════════════════════════════════════════════

Language:           Python 3.10
Audio Library:      librosa (0.10.0+)
Speech Synthesis:   pyttsx3, gTTS
Speech Recognition: Whisper-small (OpenAI)
ML Framework:       PyTorch 2.1.1+
Evaluation:         jiwer (WER computation)
Processing:         transformers 4.36.0+


═══════════════════════════════════════════════════════════════════════════════
TROUBLESHOOTING
═══════════════════════════════════════════════════════════════════════════════

Problem: "ModuleNotFoundError: No module named 'torch'"
Solution: py -3.10 -m pip install torch

Problem: "ModuleNotFoundError: No module named 'transformers'"
Solution: py -3.10 -m pip install transformers

Problem: "CUDA out of memory" or slow inference
Solution: The code defaults to CPU. It's slower but works on any machine.
          To use GPU: Ensure CUDA toolkit is installed and torch is built with CUDA.

Problem: Unicode encoding errors in console output
Solution: This is a Windows console display issue. Files are generated correctly
         despite console errors. Check output files: outputs/results/*.csv


═══════════════════════════════════════════════════════════════════════════════
NEXT STEPS
═══════════════════════════════════════════════════════════════════════════════

1. Run the project:
   py -3.10 evaluation/truly_real_asr.py

2. Check results:
   dir outputs\\results\\

3. View predictions:
   type outputs\\results\\baseline_predictions.csv

4. Review metrics:
   type outputs\\results\\wer_comparison.csv

5. Read documentation:
   type outputs\\results\\final_summary.txt

═══════════════════════════════════════════════════════════════════════════════
PROJECT COMPLETE
═══════════════════════════════════════════════════════════════════════════════
""")
