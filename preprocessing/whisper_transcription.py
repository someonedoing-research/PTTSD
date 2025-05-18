import os
import torch
import pandas as pd
import numpy as np
import librosa
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

def compute_quality_metrics(segment_audio, sr):
    """
    Compute quality metrics for an audio segment.

    Args:
        segment_audio (numpy.ndarray): Audio signal.
        sr (int): Sampling rate of the audio signal.

    Returns:
        tuple: RMS, spectral flatness, and SNR of the audio segment.
    """
    rms = np.sqrt(np.mean(np.square(segment_audio)))

    # Spectral Flatness (0 = tonal, 1 = noisy)
    S = np.abs(librosa.stft(segment_audio))
    flatness = np.mean(librosa.feature.spectral_flatness(S=S))

    # Signal-to-Noise Ratio (approximate, crude)
    if len(segment_audio) > 1:
        signal_power = np.mean(segment_audio ** 2)
        noise_est = segment_audio - librosa.effects.preemphasis(segment_audio)
        noise_power = np.mean(noise_est ** 2)
        snr = 10 * np.log10(signal_power / (noise_power + 1e-10))
    else:
        snr = 0

    return rms, flatness, snr

def split_audio_into_segments(audio, sr, segment_duration=5):
    """
    Split audio into smaller segments of fixed duration.

    Args:
        audio (numpy.ndarray): Audio signal.
        sr (int): Sampling rate of the audio signal.
        segment_duration (int): Duration of each segment in seconds.

    Returns:
        list: List of audio segments.
    """
    segment_length = int(segment_duration * sr)
    return [audio[i:i + segment_length] for i in range(0, len(audio), segment_length)]

def transcribe_audio_files(pipe, data_dir="data", rms_threshold=0.005, flatness_threshold=0.6, snr_threshold=5, segment_duration=10, check_audio_quality=False):
    """
    Transcribes audio files in the data directory. If check_audio_quality is True, only high-quality segments are transcribed.
    Otherwise, the entire audio file is transcribed.

    Args:
        pipe: The Whisper pipeline for transcription.
        data_dir (str): Path to the data directory containing subdirectories with audio files.
        rms_threshold (float): Minimum RMS value for an audio segment to be considered high quality.
        flatness_threshold (float): Maximum spectral flatness value for an audio segment to be considered high quality.
        snr_threshold (float): Minimum SNR value for an audio segment to be considered high quality.
        segment_duration (int): Duration of each audio segment in seconds.
        check_audio_quality (bool): Whether to check audio quality and split into segments.
    """
    for root, dirs, files in os.walk(data_dir):
        for file in files:
            if file.endswith("_AUDIO.wav"):
                audio_path = os.path.join(root, file)
                transcript_csv_path = os.path.join(root, f"{file.split('_')[0]}_Whisper_Transcript.csv")
                
                print(f"Processing: {audio_path}")
                
                # Load audio
                audio, sr = librosa.load(audio_path, sr=None)

                rows = []

                if check_audio_quality:
                    # Split audio into segments
                    segments = split_audio_into_segments(audio, sr, segment_duration)

                    for i, segment in enumerate(segments):
                        # Compute quality metrics for the segment
                        rms, flatness, snr = compute_quality_metrics(segment, sr)

                        # Check if the segment meets quality thresholds
                        if rms >= rms_threshold and flatness <= flatness_threshold and snr >= snr_threshold:
                            print(f"Processing high-quality segment {i + 1}/{len(segments)}")
                            
                            # Transcribe the segment
                            result = pipe(segment, return_timestamps=True, generate_kwargs={"language": "english"})
                            
                            # Extract segments with timestamps
                            for chunk in result["chunks"]:
                                rows.append({
                                    "Start_Time": chunk["timestamp"][0] + (i * segment_duration),
                                    "End_Time": chunk["timestamp"][1] + (i * segment_duration),
                                    "Text": chunk["text"]
                                })
                        else:
                            print(f"Skipping low-quality segment {i + 1}/{len(segments)}")
                else:
                    # Transcribe the entire audio file
                    print("Transcribing the entire audio file without quality checks.")
                    result = pipe(audio, return_timestamps=True, generate_kwargs={"language": "english"})
                    
                    # Extract transcription with timestamps
                    for chunk in result["chunks"]:
                        rows.append({
                            "Start_Time": chunk["timestamp"][0],
                            "End_Time": chunk["timestamp"][1],
                            "Text": chunk["text"]
                        })

                # Save transcription to CSV
                if rows:
                    df = pd.DataFrame(rows)
                    df = clean_transcription_csv(df)
                    df.to_csv(transcript_csv_path, index=False)
                    print(f"Transcription with timestamps saved to: {transcript_csv_path}")
                else:
                    print("No transcriptions were generated.")

def clean_transcription_csv(df):
    """
    Cleans the transcription CSV by removing empty text entries and fixing timestamp misalignment.
    
    Args:
        df (pandas.DataFrame): DataFrame containing the transcription data.
    """

    # Remove rows with empty or NaN text
    df = df.dropna(subset=["Text"])
    df = df[df["Text"].str.strip() != ""]
    
    # Ensure timestamps are sequential
    cleaned_rows = []
    last_end_time = 0.0
    for _, row in df.iterrows():
        if row["End_Time"] < last_end_time:
            # If the end time is less than the last end time, adjust it
            start_time = round(last_end_time + row["Start_Time"], 2)
            end_time = round(last_end_time + row["End_Time"], 2)
            cleaned_rows.append({"Start_Time": start_time, "End_Time": end_time, "Text": row["Text"]})
            last_end_time = end_time
        elif row["Start_Time"] < last_end_time:
            # If the start time is less than the last end time, adjust it
            start_time = round(last_end_time + row["Start_Time"], 2)
            cleaned_rows.append({"Start_Time": start_time, "End_Time": row["End_Time"], "Text": row["Text"]})
            last_end_time = row["End_Time"]
        else:
            # Otherwise, keep the original row
            cleaned_rows.append(row.to_dict())
            last_end_time = row["End_Time"]
            
    # Create a cleaned DataFrame
    cleaned_df = pd.DataFrame(cleaned_rows)
    
    return cleaned_df

def test_audio_transcription(pipe, test_audio_path="data/300_P/300_AUDIO.wav", rms_threshold=0.01, flatness_threshold=0.5, snr_threshold=10, segment_duration=5, check_audio_quality=False):
    """
    Test the transcription process on a single audio file with or without quality checks.

    Args:
        pipe: The Whisper pipeline for transcription.
        test_audio_path (str): Path to the test audio file.
        rms_threshold (float): Minimum RMS value for an audio segment to be considered high quality.
        flatness_threshold (float): Maximum spectral flatness value for an audio segment to be considered high quality.
        snr_threshold (float): Minimum SNR value for an audio segment to be considered high quality.
        segment_duration (int): Duration of each audio segment in seconds.
        check_audio_quality (bool): Whether to check audio quality and split into segments.
    """

    print(f"Testing transcription on: {test_audio_path}")
    
    # Load the test audio
    audio, sr = librosa.load(test_audio_path, sr=None)

    rows = []
    
    if check_audio_quality:
        # Split audio into segments
        segments = split_audio_into_segments(audio, sr, segment_duration)

        for i, segment in enumerate(segments):
            # Compute quality metrics for the segment
            rms, flatness, snr = compute_quality_metrics(segment, sr)

            # Check if the segment meets quality thresholds
            if rms >= rms_threshold and flatness <= flatness_threshold and snr >= snr_threshold:
                print(f"Processing high-quality segment {i + 1}/{len(segments)}")
                
                # Transcribe the segment
                result = pipe(segment, chunk_length_s=30, return_timestamps=True, generate_kwargs={"language": "english"})
                
                # Extract segments with timestamps
                for chunk in result["chunks"]:
                    rows.append({
                        "Start_Time": chunk["timestamp"][0] + (i * segment_duration),
                        "End_Time": chunk["timestamp"][1] + (i * segment_duration),
                        "Text": chunk["text"]
                    })
            else:
                print(f"Skipping low-quality segment {i + 1}/{len(segments)}")
    else:
        # Transcribe the entire audio file
        print("Transcribing the entire audio file without quality checks.")
        result = pipe(audio, return_timestamps=True, generate_kwargs={"language": "english"})
        
        # Extract transcription with timestamps
        for chunk in result["chunks"]:
            rows.append({
                "Start_Time": chunk["timestamp"][0],
                "End_Time": chunk["timestamp"][1],
                "Text": chunk["text"]
            })

    # Save transcription to CSV
    if rows:
        test_transcript_csv_path = test_audio_path.replace("_AUDIO.wav", "_Whisper_Transcript_TEST.csv")
        df = pd.DataFrame(rows)
        df.to_csv("data/300_P/300_Whisper_Transcript_TEST_orig.csv", index=False)
        df = clean_transcription_csv(df)
        df.to_csv(test_transcript_csv_path, index=False)
        print(f"Transcription with timestamps saved to: {test_transcript_csv_path}")
    else:
        print("No transcriptions were generated.")


if __name__ == "__main__":
    RUN_TEST = True
    
    
    # Set device
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

    # Load the Whisper model and processor
    model_id = "openai/whisper-large-v3-turbo"
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        model_id, torch_dtype=torch_dtype, low_cpu_mem_usage=True, use_safetensors=True
    )
    model.to(device)
    processor = AutoProcessor.from_pretrained(model_id)

    # Create the pipeline
    pipe = pipeline(
        "automatic-speech-recognition",
        model=model,
        tokenizer=processor.tokenizer,
        feature_extractor=processor.feature_extractor,
        torch_dtype=torch_dtype,
        device=device,
    )
    
    if RUN_TEST:
        test_audio_transcription(pipe)
    else:
        # Run the transcription process
        transcribe_audio_files(data_dir="data", pipe=pipe)