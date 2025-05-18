# preprocessing/data_preprocessing.py
import ffmpeg
import os

def extract_audio_video(input_file, output_name):
    """
    Extracts audio and video from the input .mp4 file and saves them separately.
    
    Args:
    - input_file (str): The input video file path (e.g., "data/video/input.mp4").
    - output_name (str): The base name for the output files (e.g., "output_name").
    
    Returns:
    - None
    """
    # Define output directories for videos and audio
    video_output_dir = "data/Video"
    audio_output_dir = "data/Audio"

    # Combine the directory with the output filename using os.path.join for platform compatibility
    video_output = os.path.join(video_output_dir, f"{output_name}.mp4")
    audio_output = os.path.join(audio_output_dir, f"{output_name}.wav")

    # Extract video without audio
    ffmpeg.input(input_file).output(video_output, an=None).run()

    # Extract audio as WAV
    ffmpeg.input(input_file).output(audio_output, acodec="pcm_s16le").run()

    print(f"Processing complete! Video saved to {video_output}, Audio saved to {audio_output}.")

