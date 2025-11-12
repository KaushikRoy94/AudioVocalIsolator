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
import config as cfg
from pyannote.audio import Pipeline

# Initialize the diarization pipeline
# You may need to accept the user agreement for this model on Hugging Face Hub
try:
    diarization_pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-3.1",
        use_auth_token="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"
    )
except Exception as e:
    print(f"Failed to load diarization model: {e}")
    print("Please ensure you have accepted the user agreement for pyannote/speaker-diarization-3.1 on Hugging Face Hub.")
    diarization_pipeline = None

mdxnet_models_dir = os.path.join(BASE_DIR, "mdx_models")

class AudioProcessor:

    def __init__(self):
        self.download_models()
        self.intermediate_files = []

    def download_models(self):
        """Checks for and downloads missing models."""
        os.makedirs(mdxnet_models_dir, exist_ok=True)
        for model_file in UVR_MODELS:
            if not os.path.exists(os.path.join(mdxnet_models_dir, model_file)):
                print(f"Downloading model: {model_file}...")
                download_manager(
                    os.path.join(MDX_DOWNLOAD_LINK, model_file),
                    mdxnet_models_dir
                )

    def separate_audio(self, input_audio, output_dir, stem="vocal", main=False, dereverb=False):
        """
        Processes the given audio file and separates vocals or background music.

        Args:
            input_audio (str): Path to the input audio file.
            output_dir (str): Directory where output files will be saved.
            stem (str): "vocal" to extract vocals, "background" to extract background music.
            main (bool): Whether to separate main vocals from background vocals.
            dereverb (bool): Apply dereverberation to improve clarity.

        Returns:
            str: Path to the processed audio file.
        """
        try:
            if not os.path.exists(input_audio):
                raise FileNotFoundError(f"Audio file '{input_audio}' not found.")

            os.makedirs(output_dir, exist_ok=True)

            if stem == "vocal":
                _, _, _, _, output_audio = process_uvr_task(
                    orig_song_path=input_audio,
                    song_id="output_audio",
                    main_vocals=main,
                    dereverb=dereverb,
                    remove_files_output_dir=False,
                )
            elif stem == "background":
                output_audio, _ = process_uvr_task(
                    orig_song_path=input_audio,
                    song_id="output_audio",
                    only_voiceless=True,
                    remove_files_output_dir=False,
                )
            else:
                raise ValueError("Invalid stem type. Choose 'vocal' or 'background'.")

            return output_audio
        except Exception as error:
            print("separate_audio:: error -", error)
            print("Ensure that the UVR task is correctly set up and the input audio file is valid.", traceback.format_exc())
            return None


    def trim_audio(self, file_path):
        try:
            trim_length_in_ms = cfg.TRIM_SILENCE_LENGTH * 1000
            original_filename = os.path.basename(file_path)
            name, _ = os.path.splitext(original_filename)

            output_file_name = f"{name}_trimmed.{cfg.OUTPUT_FORMAT}"
            output_file_path = os.path.join(os.path.dirname(file_path), output_file_name)

            # Load the audio file
            audio = AudioSegment.from_file(file_path)

            # Detect silent parts
            silent_ranges = silence.detect_silence(
                audio, 
                min_silence_len=trim_length_in_ms, 
                silence_thresh=cfg.TRIM_SILENCE_THRESH
            )

            new_audio = AudioSegment.empty()
            prev_end = 0

            for start, end in silent_ranges:
                new_audio += audio[prev_end:start]
                max_silence = min(trim_length_in_ms, end - start)
                new_audio += audio[start:start + max_silence]
                prev_end = end

            if prev_end < len(audio):
                new_audio += audio[prev_end:]

            # Export the processed file
            new_audio.export(output_file_path, format=cfg.OUTPUT_FORMAT, bitrate=cfg.OUTPUT_BITRATE)

            return output_file_path
        except Exception as error:
            print("trim_audio:: error -", error)
            return None
        
    def process_audio(
        self,
        input_audio_file_path: str,
        is_trim_required: bool = True
    ):
        final_output_path = None
        try:
            # Create a temporary directory for intermediate files
            os.makedirs(cfg.TEMP_OUTPUT_DIR, exist_ok=True)
            
            start_time = time.time()

            # 1. Analyze audio quality first
            audio_metrics = self.analyze_audio(input_audio_file_path)
            print(f"Audio Metrics: {audio_metrics}")
            if audio_metrics.get('quality_warning'):
                print(f"Quality Warning: {audio_metrics['quality_warning']}")

            current_audio_path = input_audio_file_path
            # Pre-process if audio is clipped
            if audio_metrics.get('is_clipped'):
                print("Audio appears to be clipped. Applying gain reduction...")
                try:
                    audio = AudioSegment.from_file(current_audio_path)
                    processed_audio = audio.apply_gain(cfg.CLIPPED_GAIN_REDUCTION_DB) # Reduce gain by 1dB
                    pre_processed_path = os.path.join(cfg.TEMP_OUTPUT_DIR, f"preprocessed_{os.path.basename(current_audio_path)}")
                    processed_audio.export(pre_processed_path, format="wav")
                    current_audio_path = pre_processed_path
                    self._add_to_cleanup(current_audio_path)
                    print(f"Pre-processing complete. Using new file: {current_audio_path}")
                except Exception as e:
                    print(f"Could not apply gain reduction: {e}. Proceeding with original file.")

            if cfg.SEPARATE_MAIN_VOCALS:
                # 2. Perform Speaker Diarization
                diarization_result = self.get_diarization(current_audio_path)
                
                # 3. Separate Audio
                should_separate = self._should_separate_main_vocals(audio_metrics, diarization_result)
            else:
                should_separate = False
            separated_audio_file_path = self.separate_audio(
                current_audio_path,
                cfg.TEMP_OUTPUT_DIR,
                stem="vocal",
                main=should_separate,
                dereverb=cfg.APPLY_DEREVERB
            )
            
            if not separated_audio_file_path:
                raise RuntimeError("Audio separation failed.")
            self._add_to_cleanup(separated_audio_file_path)
                
            print(f"Time for audio separation: {time.time() - start_time:.2f}s")
            
            # 4. Trim Audio (if required)
            trimmed_path = None
            if is_trim_required:
                trim_start_time = time.time()
                trimmed_path = self.trim_audio(separated_audio_file_path)
                
                if not trimmed_path:
                    print("Warning: Trimming failed, using un-trimmed audio.")
                else:
                    self._add_to_cleanup(trimmed_path)
                    print(f"Time for trimming: {time.time() - trim_start_time:.2f}s")
            
            final_vocal_track = trimmed_path if trimmed_path else separated_audio_file_path
            
            # 5. Apply spectral gate for final cleanup if enabled
            if cfg.APPLY_SPECTRAL_GATE:
                gated_path = self.apply_spectral_gate(final_vocal_track)
                if gated_path:
                    self._add_to_cleanup(gated_path)
                    final_vocal_track = gated_path

            # 6. Move final file to a permanent location
            os.makedirs(cfg.FINAL_OUTPUT_DIR, exist_ok=True)
            final_file_name = os.path.basename(final_vocal_track)
            final_output_path = os.path.join(cfg.FINAL_OUTPUT_DIR, final_file_name)
            shutil.move(final_vocal_track, final_output_path)

            print(f"Total processing time: {time.time() - start_time:.2f}s")
            
            return final_output_path
            
        except Exception as error:
            print(f"process_audio error: {error}")
            traceback.print_exc()
            return None
            
        finally:
            self._cleanup_intermediate_files(final_output_path)
            if os.path.exists(cfg.TEMP_OUTPUT_DIR):
                try:
                    # Check if the directory is empty before trying to remove it
                    if not os.listdir(cfg.TEMP_OUTPUT_DIR):
                        shutil.rmtree(cfg.TEMP_OUTPUT_DIR)
                        print("Temporary directory cleaned up.")
                except Exception as e:
                    print(f"Error cleaning up temporary directory: {e}")

    def apply_spectral_gate(self, file_path):
        """
        Applies a two-stage spectral gate to an audio file to remove residual noise.
        """
        try:
            settings = cfg.SPECTRAL_GATE_SETTINGS
            high_freq_gate = settings['high_freq_gate']
            full_band_gate = settings['full_band_gate']

            print(f"Applying two-stage spectral gate to {os.path.basename(file_path)}...")
            y_data, sr = librosa.load(file_path, sr=None)

            # STFT
            s_stft = librosa.stft(y_data)
            
            # --- Stage 1: High-Frequency Gating ---
            print(f"Stage 1: Gating frequencies above {high_freq_gate['freq_cutoff_hz']}Hz...")
            freqs = librosa.fft_frequencies(sr=sr, n_fft=s_stft.shape[0]*2-2)
            high_freq_mask_indices = np.nonzero(freqs > high_freq_gate['freq_cutoff_hz'])[0]
            
            s_high_freq = s_stft[high_freq_mask_indices, :]
            noise_profile_hf = np.mean(np.abs(s_high_freq), axis=1, keepdims=True)
            mask_hf = np.abs(s_high_freq) < (noise_profile_hf * high_freq_gate['threshold_factor'])
            s_high_freq[mask_hf] *= (1 - high_freq_gate['reduction_amount'])
            s_stft[high_freq_mask_indices, :] = s_high_freq

            # --- Stage 2: Full-Band Gating ---
            print("Stage 2: Applying gentle full-band gate...")
            noise_profile_full = np.mean(np.abs(s_stft), axis=1, keepdims=True)
            mask_full = np.abs(s_stft) < (noise_profile_full * full_band_gate['threshold_factor'])
            s_stft[mask_full] *= (1 - full_band_gate['reduction_amount'])
            
            # Inverse STFT
            y_gated = librosa.istft(s_stft)
            
            # Construct output path
            name, ext = os.path.splitext(file_path)
            output_filename = f"{name}_gated{ext}"
            
            # Save the file
            sf.write(output_filename, y_gated, sr)
            
            print("Spectral gate applied successfully.")
            return output_filename

        except Exception as e:
            print(f"Error applying spectral gate: {e}")
            traceback.print_exc()
            return None

    def analyze_audio(self, file_path):
        """Analyzes the audio file to get key metrics."""
        metrics = {}
        try:
            audio = AudioSegment.from_file(file_path)
            metrics['duration_seconds'] = audio.duration_seconds
            metrics['sample_rate'] = audio.frame_rate
            metrics['channels'] = audio.channels
            metrics['bit_depth'] = audio.sample_width * 8
            metrics['max_dBFS'] = audio.max_dBFS
            
            metrics['is_clipped'] = audio.max_dBFS > -0.5
            
            quality_warning = []
            if metrics['is_clipped']:
                quality_warning.append("Audio may be clipped or too loud.")
            if metrics['sample_rate'] < 44100:
                quality_warning.append(f"Sample rate is {metrics['sample_rate']}Hz, which is below the recommended 44100Hz.")
            if metrics['bit_depth'] < 16:
                quality_warning.append(f"Bit depth is {metrics['bit_depth']}-bit, which is below the recommended 16-bit.")
            
            if quality_warning:
                metrics['quality_warning'] = " ".join(quality_warning)

            return metrics
        except Exception as e:
            print(f"Could not analyze audio file: {e}")
            return {}


    def get_diarization(self, file_path):
        """
        Performs speaker diarization and returns the full diarization object.
        Returns None if diarization fails or is not available.
        """
        if not diarization_pipeline:
            print("Diarization pipeline not available.")
            return None

        print("Performing speaker diarization...")
        start_time = time.time()
        try:
            diarization = diarization_pipeline(file_path)
            print(f"Diarization completed in {time.time() - start_time:.2f}s. Found {len(diarization.labels())} vocalist(s).")
            return diarization
        except Exception as e:
            print(f"Error during speaker diarization: {e}.")
            return None

    def _should_separate_main_vocals(self, audio_metrics, diarization_result=None):
        """
        Determines whether to separate main vocals based on various factors.
        """
        # If the source is mono, it's less likely that main/backup vocal separation will be effective.
        if audio_metrics.get('channels') == 1:
            print("Mono source detected. Main vocal separation will be disabled.")
            return False

        if diarization_result:
            num_vocalists = len(diarization_result.labels())
        else:
            # Fallback if diarization failed or was skipped
            return cfg.SEPARATE_MAIN_VOCALS
        
        # If there are 2 or more speakers, it's likely a duet or chorus, so separate.
        return num_vocalists >= 2

    def _cleanup_intermediate_files(self, final_path_to_keep=None):
        """
        Deletes all tracked intermediate files.
        """
        print("Cleaning up intermediate files...")
        
        # Normalize the path of the file to keep, if provided
        if final_path_to_keep:
            final_path_to_keep = os.path.abspath(final_path_to_keep)

        for file_path in self.intermediate_files:
            try:
                # Normalize the path of the file to check
                path_to_check = os.path.abspath(file_path)
                if path_to_check != final_path_to_keep and os.path.exists(path_to_check):
                    print(f"Deleting intermediate file: {os.path.basename(path_to_check)}")
                    os.remove(path_to_check)
            except Exception as e:
                print(f"Error deleting intermediate file {file_path}: {e}")
        
        # Clear the list for the next run
        self.intermediate_files = []

    def _add_to_cleanup(self, file_path):
        """
        Adds a file to the list of intermediate files for cleanup.
        """
        if file_path and os.path.exists(file_path) and file_path not in self.intermediate_files:
            self.intermediate_files.append(file_path)


# Example usage
if __name__ == "__main__":
    audio_processor_obj = AudioProcessor()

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
                print(f"\n--- Processing file: {file_name} ---")

                op_path = audio_processor_obj.process_audio(
                    input_audio_file_path=input_file_path,
                )
                
                if op_path:
                    print(f"Processing successful for {file_name}!")
                    print(f"Final audio saved at: {op_path}")
                else:
                    print(f"Processing failed for {file_name}.")
            
            print("\n--- All files processed. ---")
