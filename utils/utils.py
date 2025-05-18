import pandas as pd
import numpy as np
import random
import zipfile
import os
import torch

import os
import subprocess

def download_and_extract_files(start=415, end=718, output_dir="/mnt/d/Data/"):
    os.makedirs(output_dir, exist_ok=True)  # Ensure the directory exists

    for i in range(start, end + 1):
        filename = f"{i}_P.tar.gz"
        url = f"https://dcapswoz.ict.usc.edu/wwwedaic/data/{filename}"

        # Download the file
        print(f"Downloading {filename}...")
        result = subprocess.run(["wget", "-P", output_dir, url], capture_output=True, text=True)

        if result.returncode == 0:
            # Extract the file inside the output directory
            print(f"Extracting {filename}...")
            result = subprocess.run(["tar", "-xzvf", os.path.join(output_dir, filename), "-C", output_dir], capture_output=True, text=True)

            if result.returncode == 0:
                # Remove the tar file after successful extraction
                os.remove(os.path.join(output_dir, filename))
                print(f"Successfully extracted and removed {filename}")
            else:
                print(f"Failed to extract {filename}")
        else:
            print(f"Failed to download {filename}")



def convert_rttm_times(rttm_path: str, csv_path: str):
    # Read the original RTTM file
    df = pd.read_csv(rttm_path, sep=' ', header=None, comment=';', names=['type', 'audio_file', 'unknown', 'start_time', 'duration', 'NA1', 'NA2', 'speaker_id', 'NA3', 'NA4'])

    # Convert start_time and duration to float to perform arithmetic
    df['start_time'] = df['start_time'].astype(float)
    df['end_time'] = df['start_time'] + df['duration']

    # Convert start_time and end_time to minutes and seconds
    df['start_time_min_sec'] = df['start_time'].apply(lambda x: f"{int(x // 60)}:{int(x % 60):02d}")
    df['end_time_min_sec'] = df['end_time'].apply(lambda x: f"{int(x // 60)}:{int(x % 60):02d}")

    # Select relevant columns and save the output as a CSV file
    df_output = df[['audio_file', 'start_time_min_sec', 'end_time_min_sec', 'speaker_id']]
    
    # Write the CSV file
    df_output.to_csv(csv_path, index=False)

def convert_transcript_to_rttm(transcript_path: str, rttm_path: str):
    # Load your CSV file
    df = pd.read_csv(transcript_path, delimiter='\t')

    # Open the RTTM file for writing
    with open(rttm_path, 'w') as rttm_file:
        for _, row in df.iterrows():
            # Write each line in RTTM format
            rttm_file.write(f"SPEAKER {row['speaker']} 1 {row['start_time']} {row['stop_time'] - row['start_time']} <NA> <NA> {row['speaker']} <NA> <NA>\n")

def extract_zip_files(start: int, end: int, directory: str = "."):
    """
    Extracts ZIP files(dataset) named in the format "{number}_P.zip" within a given range.

    Parameters:
    - start (int): Starting number of the ZIP file range (e.g., 300 for "300_P.zip").
    - end (int): Ending number of the ZIP file range (e.g., 492 for "492_P.zip").
    - directory (str): Path to the folder containing the ZIP files (default: current directory).

    Each ZIP file will be extracted into a corresponding folder named "{number}_P/".
    """
    for i in range(start, end + 1):  # Iterate through the specified range
        zip_filename = f"{i}_P.zip"  # Construct the ZIP file name
        extract_to = os.path.join(directory, f"{i}_P")  # Define extraction folder
        zip_path = os.path.join(directory, zip_filename)  # Full path to ZIP file

        if os.path.exists(zip_path):  # Check if ZIP file exists before extracting
            os.makedirs(extract_to, exist_ok=True)  # Ensure the extraction folder exists
            try:
                with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                    zip_ref.extractall(extract_to)  # Extract contents
                print(f"[INFO] Successfully extracted {zip_filename} to {extract_to}")
            except zipfile.BadZipFile:
                print(f"[ERROR] Corrupted ZIP file: {zip_filename}")
            except Exception as e:
                print(f"[ERROR] Failed to extract {zip_filename}: {e}")
        else:
            print(f"[WARNING] File not found: {zip_filename}")


def check_if_gpu_is_available():
    # Check if CUDA (NVIDIA GPU) is available
    print("CUDA available:", torch.cuda.is_available())

    # Check the current device
    if torch.cuda.is_available():
        print("Current device:", torch.cuda.current_device())
        print("Device name:", torch.cuda.get_device_name(torch.cuda.current_device()))
        print("PyTorch is using GPU:", torch.cuda.device_count() > 0)
    else:
        print("Running on CPU")
        
def set_seed(seed=42):
    """
    Set random seeds for reproducibility across all libraries.
    
    Args:
        seed: Integer seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # For deterministic behavior (may impact performance)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)
        
if __name__ == "__main__":
    # number = 301
    # rttm_path = f'D:/ICT/Data/{number}_P/{number}_AUDIO.rttm'
    # csv_path = f'D:/ICT/Data/{number}_P/{number}_AUDIO.csv'
    # convert_rttm_times(rttm_path, csv_path)

    # extract_zip_files(454, 492, directory="/mnt/d/ICT/Data")
    download_and_extract_files()