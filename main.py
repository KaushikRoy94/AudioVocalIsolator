import os
import traceback
import librosa
import numpy as np
import soundfile as sf
import torch
import time
import shutil
from pydub import AudioSegment, silence
from uvr_mdx_net_service import process_uvr_task, UVR_MODELS, MDX_DOWNLOAD_LINK, BASE_DIR   # Import from your existing script
from utils import download_manager
from audioProcessor import AudioProcessor
import config as cfg


def isolate_vocals(filepath):
    try:
        audio_processor_obj = AudioProcessor()
        print(f"\n--- Processing file: {file_name} ---")
        op_path = audio_processor_obj.process_audio(
            input_audio_file_path=input_file_path,
        )
        return op_path
    except Exception as error:
        print("isolate_vocals:: ",error)
        raise error


# Example usage
if __name__ == "__main__":
    # Ensure the input directory exists
    if not os.path.isdir(cfg.INPUT_DIR):
        print(f"Error: Input directory not found at '{cfg.INPUT_DIR}'")
    else:
        # Get a list of all files in the input directory
        input_files = [f for f in os.listdir(cfg.INPUT_DIR) if os.path.isfile(os.path.join(cfg.INPUT_DIR, f))]
        if not input_files:
            print(f"No audio files found in '{cfg.INPUT_DIR}'")
        else:
            print(f"Found {len(input_files)} file(s) to process.")
            for file_name in input_files:
                input_file_path = os.path.join(cfg.INPUT_DIR, file_name)
                op_path = isolate_vocals(input_file_path)
                if op_path:
                    print(f"Processing successful for {file_name}!")
                    print(f"Final audio saved at: {op_path}")
                else:
                    print(f"Processing failed for {file_name}.")
            print("\n--- All files processed. ---")
