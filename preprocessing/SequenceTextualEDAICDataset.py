import os
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModel
import re

class SequenceTextualEDAICDataset(Dataset):
    """
    Each index corresponds to exactly one participant:
      - A list of all utterances from that participant
      - A participant-level PHQ-8 label vector (or sum)
      - Optionally replicate the label for each utterance if label_per_utterance=True
    
    Supports both EDAIC and DAIC datasets:
      - EDAIC: Uses PHQ8_1_NoInterest, PHQ8_2_Depressed, etc.
      - DAIC: Uses PHQ8_NoInterest, PHQ8_Depressed, etc. and has PHQ8_Score column
    """

    def __init__(self,
                 split="train",
                 dataset_dir="/mnt/d/EDAIC/Data",
                 label_file_path="/mnt/d/EDAIC/labels/detailed_lables.csv",
                 sum_labels=True,
                 label_per_utterance=False,
                 dataset_type="auto",
                 use_sliding_window=False,
                 window_size=30,
                 window_stride=15):
        """
        Args:
          split (str): e.g. 'train', 'dev', or 'test'
          dataset_dir (str): path to your data
          label_file_path (str): path to CSV with participant-level labels
          sum_labels (bool): if True, sum the PHQ-8 items into a single label
          label_per_utterance (bool): if True, replicate participant label for each utterance
                                      if False, store one label for the entire sequence
          dataset_type (str): "edaic", "daic", or "auto" to auto-detect
          use_sliding_window (bool): if True, create sliding windows from sequences
          window_size (int): Size of each sliding window
          window_stride (int): Step size between windows
        """
        self.dataset_dir = dataset_dir
        self.label_file_path = label_file_path
        self.split = split
        self.sum_labels = sum_labels
        self.label_per_utterance = label_per_utterance
        self.dataset_type = dataset_type
        self.use_sliding_window = use_sliding_window
        self.window_size = window_size
        self.window_stride = window_stride

        # Auto-detect dataset type if not specified
        if self.dataset_type == "auto":
            self.dataset_type = self._detect_dataset_type()

        # Set relevant columns based on dataset type
        if self.dataset_type == "edaic":
            self.relevant_columns = [
                "PHQ8_1_NoInterest", "PHQ8_2_Depressed", "PHQ8_3_Sleep", "PHQ8_4_Tired",
                "PHQ8_5_Appetite", "PHQ8_6_Failure", "PHQ8_7_Concentration", "PHQ8_8_Psychomotor"
            ]
        elif self.dataset_type == "daic":
            self.relevant_columns = [
                "PHQ8_NoInterest", "PHQ8_Depressed", "PHQ8_Sleep", "PHQ8_Tired",
                "PHQ8_Appetite", "PHQ8_Failure", "PHQ8_Concentrating", "PHQ8_Moving"
            ]
        else:
            raise ValueError(f"Unknown dataset_type: {self.dataset_type}")
        
        # Instead of separate arrays for every utterance, we store participant-level items:
        # self.data will be a list of tuples: [(list_of_utterances, label_vector), ...]
        # If using sliding windows, it will contain multiple windows per participant
        self.data = []

        self.load_data()

    def _detect_dataset_type(self):
        """Auto-detect dataset type based on label file path or content"""
        # Force EDAIC for E-DAIC directory structure
        if "E-DAIC" in self.dataset_dir:
            return "edaic"
            
        if "DAIC" in self.label_file_path.upper():
            return "daic"
        elif "EDAIC" in self.label_file_path.upper():
            return "edaic"
        else:
            # Try to detect based on column names
            try:
                labels_df = pd.read_csv(self.label_file_path, header=0)
                labels_df.columns = labels_df.columns.str.strip()
                
                if "PHQ8_Score" in labels_df.columns:
                    return "daic"
                elif "PHQ8_1_NoInterest" in labels_df.columns:
                    return "edaic"
                else:
                    print("Warning: Could not auto-detect dataset type, defaulting to EDAIC")
                    return "edaic"
            except Exception as e:
                print(f"Warning: Could not read label file for auto-detection: {e}")
                return "edaic"
    
    def create_sliding_windows(self, utterances, labels):
        """
        Create sliding windows from utterance sequences.
        
        Args:
            utterances: List of utterance strings
            labels: Label tensor (either [label_dim] or [seq_len, label_dim])
        
        Returns:
            List of (windowed_utterances, windowed_labels) tuples
        """
        if len(utterances) <= self.window_size:
            # If sequence is shorter than window, return as-is
            return [(utterances, labels)]
        
        windows = []
        for start_idx in range(0, len(utterances) - self.window_size + 1, self.window_stride):
            end_idx = start_idx + self.window_size
            
            # Extract utterance window
            window_utterances = utterances[start_idx:end_idx]
            
            # Handle labels based on their structure
            if labels.dim() == 1:
                # Participant-level label - replicate for window if label_per_utterance
                if self.label_per_utterance:
                    # Create labels for this window: [window_size, label_dim]
                    label_dim = labels.shape[0]
                    window_labels = labels.unsqueeze(0).repeat(self.window_size, 1)
                else:
                    # Keep participant-level label as-is
                    window_labels = labels
            else:
                # Per-utterance labels - extract corresponding window
                window_labels = labels[start_idx:end_idx]
            
            windows.append((window_utterances, window_labels))
        
        return windows

    def load_data(self):
        labels_df = pd.read_csv(self.label_file_path, header=0)
        labels_df.columns = labels_df.columns.str.strip()
        
        # Filter by split
        labels_df = labels_df[labels_df["split"] == self.split]        
                        
        # If "NISQA" is in the path, filter by mos_pred > 2.5
        print(f"Labels DataFrame shape ({self.split}): {labels_df.shape}")
        if "NISQA" in self.label_file_path and "mos_pred" in labels_df.columns and self.split == "train":
            # Filter out low-quality samples
            labels_df = labels_df[labels_df["mos_pred"] > 2.5]
            print(f"Filtered Labels DataFrame shape ({self.split}): {labels_df.shape}")

        total_windows = 0
        for _, row in labels_df.iterrows():
            participant = row["Participant"]
            transcripts = self.load_textual_features(participant)
            if transcripts is None or len(transcripts) == 0:
                continue

            # The label is participant-level
            if self.sum_labels:
                if self.dataset_type == "daic" and "PHQ8_Score" in row.index:
                    # Use pre-computed sum for DAIC
                    label_values = np.array([row["PHQ8_Score"]], dtype=np.float32)
                else:
                    # Compute sum from individual items
                    relevant_values = row[self.relevant_columns]
                    label_values = np.array([relevant_values.sum()], dtype=np.float32)
            else:
                # shape [8], storing all items
                relevant_values = row[self.relevant_columns]
                label_values = relevant_values.to_numpy(dtype=np.float32)

            # Convert to tensor for easier manipulation
            label_tensor = torch.tensor(label_values, dtype=torch.float32)
            
            # Handle label replication for utterances
            if self.label_per_utterance:
                # Replicate the participant label for each utterance
                T = len(transcripts)
                label_dim = label_tensor.shape[0]  # 1 or 8
                # repeated_labels: [T, label_dim]
                repeated_labels = label_tensor.unsqueeze(0).repeat(T, 1)
                utterance_labels = repeated_labels
            else:
                # Keep participant-level labels
                utterance_labels = label_tensor
            
            # Apply sliding window if enabled
            if self.use_sliding_window:
                windows = self.create_sliding_windows(transcripts, utterance_labels)
                for window_utterances, window_labels in windows:
                    self.data.append((participant, window_utterances, window_labels))
                    total_windows += 1
            else:
                # Store original sequence
                self.data.append((participant, transcripts, utterance_labels))
                total_windows += 1
        
        if self.use_sliding_window:
            print(f"Created {total_windows} windows from {len(labels_df)} participants "
                  f"(window_size={self.window_size}, stride={self.window_stride})")
        else:
            print(f"Loaded {total_windows} sequences")
            
    def clean_utterance(self, utterance):
        """
        Clean utterance by removing non-text tags and normalizing text for DAIC dataset.
        
        Args:
            utterance (str): Raw utterance text
            
        Returns:
            str: Cleaned utterance text
        """
        if not utterance or not isinstance(utterance, str):
            return ""
        
        # Remove non-text tags like <laughter>, <cough>, <clears throat>, <sigh>, etc.
        utterance = re.sub(r'<[^>]*>', '', utterance)
        
        # Remove system tags like [sync], [laughter] (square brackets)
        utterance = re.sub(r'\[[^\]]*\]', '', utterance)
        
        # Remove "scrubbed_entry" - these are redacted/censored content
        utterance = re.sub(r'\bscrubbed_entry\b', '', utterance, flags=re.IGNORECASE)
        
        # Remove filler words and partial words that don't add semantic meaning
        # Examples: "uh", "um", "eh", "mm", "mhm", "hm"
        utterance = re.sub(r'\b(uh|um|eh|mm|mhm|hm)\b', '', utterance, flags=re.IGNORECASE)
        
        # Remove repeated partial words like "so <so>", "disci <disci>", "difft <difft>"
        # Pattern: word <partial_word> where partial_word is substring of word
        utterance = re.sub(r'\b(\w+)\s+<[^>]*>\b', r'\1', utterance)
        
        # Remove standalone partial words in angle brackets like "<wi>", "<he>", "<argu>"
        utterance = re.sub(r'<\w+>', '', utterance)
        
        # Clean up stutters and false starts (repeated words at beginning)
        # Example: "i i remember" -> "i remember"
        words = utterance.split()
        if len(words) > 1:
            # Remove immediate repetitions at start of utterance
            cleaned_words = []
            i = 0
            while i < len(words):
                if i < len(words) - 1 and words[i].lower() == words[i + 1].lower():
                    # Skip the first occurrence of repeated word
                    i += 1
                else:
                    cleaned_words.append(words[i])
                    i += 1
            utterance = ' '.join(cleaned_words)
        
        # Remove extra whitespace and normalize
        utterance = ' '.join(utterance.split())
        
        # Remove utterances that are too short or contain only non-word characters
        if len(utterance.strip()) < 3 or not re.search(r'\w', utterance):
            return ""
        
        # Remove utterances that are mostly just agreement/acknowledgment
        if utterance.lower().strip() in ['yes', 'no', 'okay', 'ok', 'yeah', 'yep', 'nope', 'mhm', 'uh huh', 'alright']:
            return ""
            
        return utterance.strip()
            
    def load_textual_features(self, participant):
        """
        Loads the textual transcripts of a participant from their CSV file.
        Returns a list of cleaned utterances (strings) or an empty list if file is unavailable.
        """
        if self.dataset_type == "daic":
            # For DAIC, look for various transcript file patterns
            possible_patterns = [
                # f"{participant}_WhisperX_Transcript.csv",
                # f"{participant}_transcript.csv",
                # f"{participant}_Transcript.csv",
                # f"transcript_{participant}.csv",
                f"{participant}_TRANSCRIPT.csv"
            ]
            
            transcript_path = None
            for pattern in possible_patterns:
                candidate_path = os.path.join(self.dataset_dir, f"{participant}_P", pattern)
                if os.path.exists(candidate_path):
                    transcript_path = candidate_path
                    break
            
            if transcript_path is None:
                print(f"WARNING: No transcript file found for participant {participant} in DAIC format")
                return []
                
        else:  # EDAIC
            transcript_path = os.path.join(
                self.dataset_dir,
                f"{participant}_P",
                f"{participant}_WhisperX_Transcript.csv"
            )
        
        # Check if file exists
        if not os.path.exists(transcript_path):
            print(f"WARNING: Transcript file for participant {participant} does not exist: {transcript_path}")
            return []
        
        try:
            # Try to read the CSV file
            df = pd.read_csv(transcript_path, header=0, sep='\t' if self.dataset_type == "daic" else ',')
            df.columns = df.columns.str.strip()
            
            if self.dataset_type == "daic":
                # DAIC format: columns are start_time, stop_time, speaker, value
                # Filter for only Participant utterances and extract the 'value' column
                if "speaker" not in df.columns or "value" not in df.columns:
                    print(f"ERROR: Missing required columns in DAIC transcript file for participant {participant}")
                    return []
                
                # Filter for participant utterances only
                participant_df = df[df["speaker"] == "Participant"]
                
                # Extract the text from the 'value' column
                raw_utterances = participant_df["value"].tolist()
                
                # Clean utterances and filter out empty ones
                cleaned_utterances = []
                removed_count = 0
                original_count = len(raw_utterances)
                
                for utterance in raw_utterances:
                    cleaned = self.clean_utterance(utterance)
                    if cleaned:
                        cleaned_utterances.append(cleaned)
                    else:
                        removed_count += 1
                
                print(f"Participant {participant}: {original_count} original -> {len(cleaned_utterances)} cleaned utterances ({removed_count} removed)")
                
                if len(cleaned_utterances) == 0:
                    print(f"WARNING: No valid utterances found for participant {participant} after cleaning")
                    return []
                
                return cleaned_utterances
                
            else:  # EDAIC format
                # Check if the Text column exists
                if "Text" not in df.columns:
                    print(f"ERROR: Missing 'Text' column in transcript file for participant {participant}")
                    return []
                
                # Only filter by confidence threshold if not a Whisper transcript
                if "Whisper" not in transcript_path and "Confidence" in df.columns:
                    df = df[df["Confidence"] >= 0.9]
                
                # Extract raw utterances
                raw_utterances = df["Text"].tolist()
                
                # For EDAIC, apply basic cleaning (less aggressive than DAIC)
                cleaned_utterances = []
                removed_count = 0
                original_count = len(raw_utterances)
                
                for utterance in raw_utterances:
                    if not utterance or not isinstance(utterance, str):
                        removed_count += 1
                        continue
                        
                    # Basic cleaning for EDAIC - just remove extra whitespace and very short utterances
                    cleaned = ' '.join(str(utterance).split()).strip()
                    
                    if len(cleaned) >= 3:  # Keep utterances with at least 3 characters
                        cleaned_utterances.append(cleaned)
                    else:
                        removed_count += 1
                
                print(f"Participant {participant}: {original_count} original -> {len(cleaned_utterances)} cleaned utterances ({removed_count} removed)")
                
                if len(cleaned_utterances) == 0:
                    print(f"WARNING: No valid utterances found for participant {participant} after cleaning")
                    return []
                
                return cleaned_utterances

        except Exception as e:
            # Catch any exception during file reading or processing
            print(f"ERROR processing transcript for participant {participant}: {str(e)}")
            return []

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        """
        Returns:
          utterances: list of strings (the participant's utterances or window)
          label_tensor: shape depends on label_per_utterance and windowing
            - if label_per_utterance=False: shape = [label_dim] (e.g., [1] if sum, or [8] if full items)
            - if label_per_utterance=True: shape = [T, label_dim], with T=window_size or sequence_length
        """
        participant_id, utterances, labels = self.data[idx]
        # print(f"Loading participant {participant_id} with {len(utterances)} utterances")
        # print(f"Utterances: {utterances}")
        # labels is already a tensor from load_data
        return participant_id, utterances, labels

def sequence_collate_fn(batch, model, model_type="sentence_transformer", device="cpu", seq2seq=True):
    """
    Collate function that can handle:
      - Sentence Transformers or regular Transformers (e.g., BERT, RoBERTa).
      - label_per_utterance=False => each label is 1D (e.g. [1] or [8])
      - label_per_utterance=True  => each label is 2D ([seq_len, label_dim])
      - seq2seq vs seq2one modes
    
    Args:
        batch: List of tuples (participant_id, utterances, labels).
        model: The embedding model (Sentence Transformer or regular Transformer).
        model_type: "sentence_transformer" or "transformer".
        device: Device to perform computations on ("cpu" or "cuda").
        seq2seq: Whether using sequence-to-sequence (True) or sequence-to-one (False) mode.
    
    Returns:
        Tuple of (participant_ids, embeddings_tensor, labels_tensor, attention_masks, utterances_list)
    """
    all_ids = [item[0] for item in batch]         # participant IDs
    all_utterances = [item[1] for item in batch]  # each is a list of strings
    all_labels = [item[2] for item in batch]      # each can be shape [label_dim] or [T, label_dim]
    
    # Determine max sequence length in this batch
    max_seq_len = max(len(utt_list) for utt_list in all_utterances)

    batch_embeddings = []
    batch_label_tensors = []
    batch_utterances = []  # Store raw utterances

    for utt_list, label_data in zip(all_utterances, all_labels):
        embeddings = []
        if model_type == "sentence_transformer":
            # Use Sentence Transformer to encode each utterance
            embeddings = [
                model.encode(utt, convert_to_tensor=True, device=device)
                for utt in utt_list
            ]
        elif model_type == "transformer":
            # Use regular Transformer (e.g., BERT) to tokenize and encode each utterance
            tokenizer = AutoTokenizer.from_pretrained(model.name_or_path)
            for utt in utt_list:
                inputs = tokenizer(utt, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
                with torch.no_grad():
                    outputs = model(**inputs)
                # Use the [CLS] token embedding as the sentence embedding
                cls_embedding = outputs.last_hidden_state[:, 0, :]  # [batch_size=1, hidden_dim]
                embeddings.append(cls_embedding.squeeze(0))  # [hidden_dim]

        seq_len = len(embeddings)
        embed_dim = embeddings[0].shape[0] if seq_len > 0 else model.config.hidden_size

        # Pad embeddings
        if seq_len < max_seq_len:
            to_pad = max_seq_len - seq_len
            for _ in range(to_pad):
                embeddings.append(torch.zeros(embed_dim, device=device))
        seq_tensor = torch.stack(embeddings, dim=0)  # [max_seq_len, embed_dim]
        batch_embeddings.append(seq_tensor)

        # Handle utterances - pad with empty strings
        padded_utterances = utt_list.copy()
        if len(padded_utterances) < max_seq_len:
            to_pad = max_seq_len - len(padded_utterances)
            padded_utterances.extend([""] * to_pad)  # Pad with empty strings
        batch_utterances.append(padded_utterances)

        # Handle labels based on seq2seq mode
        if not seq2seq:
            # For seq2one mode, we want participant-level labels
            if label_data.dim() == 1:
                # Already participant-level
                label_tensor = label_data.to(device)
            else:
                # Per-utterance labels - take the last valid one or use the label of the last utterance
                label_tensor = label_data[-1].to(device) if len(label_data) > 0 else torch.zeros(1, device=device)
        else:
            # Seq2seq mode - handle normally
            if label_data.dim() == 1:
                # Means shape [label_dim], i.e. one label
                label_tensor = label_data.to(device)
            else:
                # Already 2D => shape [T, label_dim]
                T, label_dim = label_data.shape
                label_tensor = label_data.to(device)
                # Pad with NaNs for seq2seq mode
                if T < max_seq_len:
                    to_pad = max_seq_len - T
                    pad_size = (to_pad, label_dim)
                    pad_tensor = torch.full(pad_size, float('nan'), device=device)
                    label_tensor = torch.cat([label_tensor, pad_tensor], dim=0)

        batch_label_tensors.append(label_tensor)
        
    # Create attention masks (True for valid positions, False for padding)
    attention_masks = []
    for utt_list in all_utterances:
        # 1 for real positions, 0 for padding
        mask = torch.ones(max_seq_len, dtype=torch.bool, device=device)
        if len(utt_list) < max_seq_len:
            mask[len(utt_list):] = False  # False for padding
        attention_masks.append(mask)
    
    attention_masks = torch.stack(attention_masks, dim=0)

    # Finally stack across the batch dimension
    X = torch.stack(batch_embeddings, dim=0)       # [batch_size, max_seq_len, embed_dim]
    
    # Handle Y stacking based on seq2seq mode
    if not seq2seq:
        # For seq2one, all labels should have same shape
        Y = torch.stack(batch_label_tensors, dim=0)  # [batch_size, label_dim]
        # Add a dummy sequence dimension for consistency: [batch_size, 1, label_dim]
        Y = Y.unsqueeze(1)
    else:
        # Seq2seq mode
        Y = torch.stack(batch_label_tensors, dim=0)    # [batch_size, max_seq_len, label_dim]
    
    # Return participant IDs, embeddings, labels, attention masks, AND utterances
    return all_ids, X, Y, attention_masks, batch_utterances


def get_sequence_dataloader(batch_size=4,
                            split="train",
                            shuffle=False,
                            dataset_dir="/mnt/d/EDAIC/Data",
                            label_file_path="/mnt/d/EDAIC/labels/detailed_lables.csv",
                            model_name="sentence-transformers/all-MiniLM-L6-v2",
                            model_type="sentence_transformer",
                            sum_labels=True,
                            label_per_utterance=False,
                            use_sliding_window=False,
                            window_size=30,
                            window_stride=15,
                            seq2seq=True):  # NEW parameter
    """
    Returns a DataLoader that loads each participant as a single sequence of utterances.
    Dynamically fetches the model (Sentence Transformer or regular Transformer) based on model_type.
    
    Args:
        batch_size: Number of samples per batch.
        split: Dataset split ("train", "val", "test").
        shuffle: Whether to shuffle the dataset.
        dataset_dir: Path to the dataset directory.
        label_file_path: Path to the label file.
        model_name: Name of the model (e.g., "sentence-transformers/all-MiniLM-L6-v2" or "bert-base-uncased").
        model_type: "sentence_transformer" or "transformer".
        sum_labels: Whether to sum labels.
        label_per_utterance: Whether labels are per utterance.
        use_sliding_window: Whether to use sliding window approach.
        window_size: Size of sliding windows.
        window_stride: Stride for sliding windows.
        seq2seq: Whether using sequence-to-sequence (True) or sequence-to-one (False) mode.

    Returns:
        DataLoader: A DataLoader object for the dataset that returns (ids, X, Y, attention_masks, utterances).
    """
    # Load the dataset
    dataset = SequenceTextualEDAICDataset(
        split=split,
        dataset_dir=dataset_dir,
        label_file_path=label_file_path,
        sum_labels=sum_labels,
        label_per_utterance=label_per_utterance,
        use_sliding_window=use_sliding_window,
        window_size=window_size,
        window_stride=window_stride
    )

    # Determine the device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using dataset device: {device}")

    # Dynamically load the model based on model_type
    if model_type == "sentence_transformer":
        model = SentenceTransformer(model_name, device=str(device))
    elif model_type == "transformer":
        model = AutoModel.from_pretrained(model_name).to(device)
    else:
        raise ValueError(f"Invalid model_type: {model_type}. Must be 'sentence_transformer' or 'transformer'.")

    # Define the collate function
    def collate_fn_wrapper(batch):
        return sequence_collate_fn(batch, model=model, model_type=model_type, device=str(device), seq2seq=seq2seq)

    # Create and return the DataLoader
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_fn_wrapper
    )
    return dataloader

if __name__ == "__main__":
    # Parameters
    batch_size = 4
    split = "train"
    window_size = 30
    stride = 30
    dataset_dir = "data/E-DAIC/"
    label_file_path = "data/E-DAIC/labels/detailed_labels.csv"
    
    # Create DataLoader
    dataloader = get_sequence_dataloader(
        batch_size=batch_size,
        split=split,
        shuffle=False,
        dataset_dir=dataset_dir,
        label_file_path=label_file_path,
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_type="sentence_transformer",
        sum_labels=True,
        label_per_utterance=True
    )

    # Iterate through the DataLoader
    for i, (sample_id, features, labels, attention_masks, utterances) in enumerate(dataloader):
        print(f"Batch {i + 1}")
        print(f"Sample IDs: {sample_id}")
        print(f"Features shape: {features.shape}")
        print(f"Labels shape: {labels.shape}")
        print(f"Attention Masks shape: {attention_masks.shape}")
        print(f"Utterances: {utterances}")  # NEW: Print utterances
        print(f"Number of utterances per sample: {[len(utt_list) for utt_list in utterances]}")
        
        if i == 2:  # Limit to 3 batches for testing
            break