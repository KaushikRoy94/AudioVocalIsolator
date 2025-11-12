"""
Configuration file for the Audio Processor.

This file contains all the settings and constants used in the audio processing pipeline.
By centralizing the configuration, you can easily modify parameters without changing the
core logic of the application.
"""

# --- File Paths ---
# Directory for the input audio files.
INPUT_DIR = "input_files"

# Directory for temporary intermediate files created during processing.
TEMP_OUTPUT_DIR = "temp_processing"

# Directory for the final processed audio files.
FINAL_OUTPUT_DIR = "output_files"

# --- Audio Trimming Settings ---
# The desired length of silence to be kept in the audio, in seconds.
TRIM_SILENCE_LENGTH = 3

# The threshold (in dBFS) below which audio is considered silent.
TRIM_SILENCE_THRESH = -40

# --- Audio Output Settings ---
# The format for the output audio file. 'mp3' is recommended for smaller file sizes.
OUTPUT_FORMAT = "mp3"

# The bitrate for the output MP3 file. '192k' offers a good balance of quality and size.
OUTPUT_BITRATE = "192k"

# --- Gain Reduction for Clipped Audio ---
# The amount of gain reduction (in dB) to apply if audio is clipped.
CLIPPED_GAIN_REDUCTION_DB = -2

# --- Audio Separation (UVR) Settings ---
# Set to True to separate main vocals from background vocals.
SEPARATE_MAIN_VOCALS = False

# Set to True to apply dereverberation for improved vocal clarity.
APPLY_DEREVERB = True

# --- Model Selection ---
# ONNX model file for vocal separation
VOCAL_SEPARATION_MODEL = "UVR-MDX-NET-Voc_FT.onnx"
# ONNX model file for dereverberation
DEREVERB_MODEL = "Reverb_HQ_By_FoxJoy.onnx"

# Set to True to enable vocal bleed removal (refinement step)
REFINE_VOCAL_BLEED = False

# --- Post-Processing Settings ---
# Set to True to apply a spectral gate to the final vocal tracks to remove residual noise.
APPLY_SPECTRAL_GATE = True

# Advanced settings for the spectral gate. Tune these to adjust aggressiveness.
SPECTRAL_GATE_SETTINGS = {
    # Stage 1: Target high-frequency noise (e.g., hi-hats, cymbals)
    'high_freq_gate': {
        'freq_cutoff_hz': 6000,      # Frequency above which this gate operates
        'threshold_factor': 1.2,    # Lower is less aggressive (e.g., 1.2)
        'reduction_amount': 0.7     # How much to reduce noise (0.0 to 1.0). Lower is less aggressive.
    },
    # Stage 2: Target general low-level noise across the full band
    'full_band_gate': {
        'threshold_factor': 1.05,   # Lower is less aggressive (e.g., 1.05)
        'reduction_amount': 0.25    # How much to reduce noise (0.0 to 1.0). Lower is less aggressive.
    }
}
