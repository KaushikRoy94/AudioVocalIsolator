# AudioSplitter

## Overview

AudioSplitter is a comprehensive Python module for advanced audio processing, designed to automate the extraction, cleanup, and enhancement of vocal and instrumental tracks from music files. It leverages state-of-the-art machine learning models and audio libraries to deliver high-quality results for music producers, researchers, and enthusiasts.

## Features

- **Vocal/Instrumental Separation:** Isolate vocals or background music using ONNX models (MDX-Net, UVR).
- **Dereverberation:** Optional dereverb step for cleaner vocal tracks using dedicated models.
- **Speaker Diarization:** Identifies and separates main/backup vocals with `pyannote.audio`.
- **Silence Trimming:** Removes long silences based on configurable thresholds for a polished output.
- **Spectral Gating:** Two-stage noise reduction for final output using configurable spectral gate settings.
- **Clipping Detection:** Automatically reduces gain if input audio is clipped to prevent distortion.
- **Automatic Model Download:** Downloads required ONNX models if missing.
- **Intermediate File Management:** Cleans up temporary files after processing.

## Directory Structure

```
audioSplitter/
    audioProcessor.py      # Main processing logic
    config.py              # Centralized configuration
    utils.py               # Utility functions
    uvr_mdx_net_service.py # Model-based separation logic
    input_files/           # Place your input audio files here
    output_files/          # Processed files are saved here
    mdx_models/            # ONNX models (downloaded automatically)
    requirements.txt           # dependencies
    README.md              # This documentation
```

## Requirements

- Python 3.8+
- [pydub](https://github.com/jiaaro/pydub)
- [librosa](https://librosa.org/)
- [pyannote.audio](https://github.com/pyannote/pyannote-audio)
- [onnxruntime](https://onnxruntime.ai/)
- [torch](https://pytorch.org/)
- [soundfile](https://pysoundfile.readthedocs.io/)
- Other dependencies as listed in `requirements.txt`

## Installation

1. **Set up a Python virtual environment (recommended):**
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```
2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## Configuration

All settings are managed in `config.py`:
- **Input/output directories:**
  - `INPUT_DIR`: Directory for input audio files (default: `input_files`)
  - `FINAL_OUTPUT_DIR`: Directory for processed files (default: `output_files`)
  - `TEMP_OUTPUT_DIR`: Directory for intermediate files
- **Audio trimming:**
  - `TRIM_SILENCE_LENGTH`: Length of silence to keep (seconds)
  - `TRIM_SILENCE_THRESH`: Silence threshold (dBFS)
- **Output format:**
  - `OUTPUT_FORMAT`: e.g., `mp3`, `wav`
  - `OUTPUT_BITRATE`: e.g., `192k`
- **Model selection:**
  - `VOCAL_SEPARATION_MODEL`, `DEREVERB_MODEL`: ONNX model filenames
- **Processing options:**
  - `SEPARATE_MAIN_VOCALS`: Enable/disable main vocal separation
  - `APPLY_DEREVERB`: Enable/disable dereverberation
  - `APPLY_SPECTRAL_GATE`: Enable/disable spectral gating
  - `SPECTRAL_GATE_SETTINGS`: Advanced spectral gate parameters

## Usage

### 1. Prepare Input Files
Place your audio files (e.g., MP3, WAV) in the `input_files/` directory.

### 2. Run the Processor
Run the main script to process all files:
```bash
python audioProcessor.py
```
- The script will process each file in `input_files/` and save results to `output_files/`.
- Progress and warnings are printed to the console.

### 3. Use in Your Own Scripts
You can use the `AudioProcessor` class directly:
```python
from audioProcessor import AudioProcessor
processor = AudioProcessor()
output_path = processor.process_audio("input_files/song.mp3")
print(f"Processed file saved at: {output_path}")
```

## Output
- Processed files are saved in `output_files/`.
- Intermediate files are managed in `temp_processing/` and cleaned up automatically.
- Model files are stored in `mdx_models/` and downloaded as needed.

## Advanced Options
- **Speaker Diarization:** If enabled, the system uses `pyannote.audio` to detect and separate main/backup vocals.
- **Dereverberation:** Uses a dedicated ONNX model for dereverb if `APPLY_DEREVERB` is set.
- **Spectral Gating:** Two-stage gating for noise reduction, configurable in `config.py`.
- **Clipping Detection:** Gain reduction is applied automatically if input audio is clipped.
