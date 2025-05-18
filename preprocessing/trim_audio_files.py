
#!/usr/bin/env python3

import subprocess
import soundfile as sf

import os
import argparse
import pandas as pd
from tqdm import tqdm
import logging

def trim_center_segment(input_wav, output_wav, segment_duration=13):
    """
    Trim audio file to a specified duration from the center of the file.
    
    Args:
        input_wav: Path to input WAV file
        output_wav: Path to output WAV file
        segment_duration: Duration in seconds for the trimmed segment
    """
    # Get audio file duration
    duration = sf.info(input_wav).duration
    
    if duration <= segment_duration:
        print(f"File {input_wav} is already shorter than {segment_duration} seconds. Copying as-is.")
        import shutil
        shutil.copy(input_wav, output_wav)
        return

    # Calculate start time from center
    start_time = (duration - segment_duration) / 2
    
    # Create command - REMOVE the -acodec copy flag which causes trimming issues
    cmd = [
        "ffmpeg", "-y",
        "-ss", str(start_time),
        "-t", str(segment_duration),
        "-i", input_wav,
        # Remove "-acodec", "copy" and let ffmpeg re-encode
        output_wav
    ]
    
    # Run with error checking
    print(f"Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    # Check if command succeeded
    if result.returncode != 0:
        error_message = f"Error trimming {input_wav}: {result.stderr}"
        print(error_message)
        raise RuntimeError(error_message)
    
    # Verify the output file was created and has content
    if os.path.exists(output_wav) and os.path.getsize(output_wav) > 0:
        print(f"Successfully created {output_wav} with {sf.info(output_wav).duration:.2f}s duration")
    else:
        raise RuntimeError(f"Failed to create valid output file {output_wav}")

def setup_logger():
    """Set up logging configuration."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler("audio_trimming.log"),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)

def process_audio_files(csv_path, dataset_dir, segment_duration=13, output_csv=None):
    """
    Process all audio files listed in the CSV and trim them.
    
    Args:
        csv_path: Path to CSV file containing participant IDs
        dataset_dir: Directory containing audio files
        segment_duration: Duration in seconds for trimmed audio
        output_csv: Path to save the list of trimmed audio files
    """
    logger = setup_logger()
    
    # Load the CSV file
    try:
        df = pd.read_csv(csv_path)
        logger.info(f"Loaded CSV file with {len(df)} entries") 
        # Print the first few rows for debugging
        logger.info(f"First 3 rows of CSV: \n{df.head(3)}")
    except Exception as e:
        logger.error(f"Failed to load CSV file: {e}")
        return

    # Extract participant IDs
    if 'Participant' in df.columns:
        participant_ids = df['Participant'].astype(str).tolist()
    else:
        participant_ids = df.iloc[:, 0].astype(str).tolist()
    
    logger.info(f"Found {len(participant_ids)} participants to process")
    
    # Process each participant
    successful = 0
    failed = 0
    
    # Instead of creating a new DataFrame, we'll create a copy of the original
    # and add our new columns to it
    result_df = df.copy()
    
    # Add new columns to the DataFrame
    result_df['original_audio'] = None
    result_df['trimmed_audio'] = None
    result_df['duration'] = None
    
    # Keep track of successful participants
    processed_participants = []
    
    for participant in tqdm(participant_ids, desc="Processing audio files"):
        # Construct input path
        input_path = os.path.join(
            dataset_dir,
            f"{participant}_P",
            f"{participant}_AUDIO.wav"
        )
        
        # Construct output path 
        output_path = os.path.join(
            dataset_dir,
            f"{participant}_P",
            f"{participant}_AUDIO_trimmed.wav"
        )
        
        # Check if input file exists
        if not os.path.exists(input_path):
            logger.warning(f"Audio file not found for participant {participant}: {input_path}")
            failed += 1
            continue
        
        # Trim the audio
        try:
            trim_center_segment(input_path, output_path, segment_duration)
            logger.info(f"Successfully trimmed audio for participant {participant}")
            successful += 1
            
            # Add the information to the DataFrame
            mask = result_df['Participant'].astype(str) == str(participant)
            if mask.any():
                result_df.loc[mask, 'original_audio'] = input_path
                result_df.loc[mask, 'trimmed_audio'] = output_path
                result_df.loc[mask, 'duration'] = sf.info(output_path).duration
                processed_participants.append(participant)
            else:
                logger.warning(f"Participant {participant} not found in original CSV")
            
        except Exception as e:
            logger.error(f"Failed to trim audio for participant {participant}: {e}")
            failed += 1
    
    logger.info(f"Processing complete: {successful} successful, {failed} failed")
    
    # Filter the DataFrame to only include processed participants
    print("Processed participants:", processed_participants)
    result_df = result_df[result_df['Participant'].astype(str).isin(processed_participants)]
    print(result_df)
    
    # Save the result DataFrame to CSV
    if not result_df.empty:
        # Default output path if none provided
        if output_csv is None:
            # Create labels directory if it doesn't exist
            labels_dir = os.path.join(os.path.dirname(dataset_dir), "labels")
            os.makedirs(labels_dir, exist_ok=True)
            output_csv = os.path.join(labels_dir, "trimmed_audio_files.csv")
        
        # Save to CSV
        result_df.to_csv(output_csv, index=False)
        logger.info(f"Saved list of {len(result_df)} trimmed audio files to {output_csv}")
        
    return result_df

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Batch process audio files by trimming center segments")
    parser.add_argument("csv_path", help="Path to the CSV file containing participant IDs")
    parser.add_argument("dataset_dir", help="Directory containing the dataset")
    parser.add_argument("--duration", type=float, default=13.0, help="Duration in seconds for trimmed audio (default: 13.0)")
    parser.add_argument("--output-csv", help="Path to save the CSV file with trimmed audio paths")
    
    args = parser.parse_args()
    
    process_audio_files(args.csv_path, args.dataset_dir, args.duration, args.output_csv)