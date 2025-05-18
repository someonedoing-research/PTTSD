import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import os
import inspect

class SequenceTextualEDAICDataset(Dataset):
    """
    Each index corresponds to exactly one participant:
      - A list of all utterances from that participant
      - A participant-level PHQ-8 label vector (or sum)
      - Optionally replicate the label for each utterance if label_per_utterance=True
    """

    def __init__(self,
                 split="train",
                 dataset_dir="/mnt/d/EDAIC/Data",
                 label_file_path="/mnt/d/EDAIC/labels/detailed_lables.csv",
                 sum_labels=True,
                 label_per_utterance=False):
        """
        Args:
          split (str): e.g. 'train', 'dev', or 'test'
          dataset_dir (str): path to your data
          label_file_path (str): path to CSV with participant-level labels
          sum_labels (bool): if True, sum the PHQ-8 items into a single label
          label_per_utterance (bool): if True, replicate participant label for each utterance
                                      if False, store one label for the entire sequence
        """
        self.dataset_dir = dataset_dir
        self.label_file_path = label_file_path
        self.split = split
        self.sum_labels = sum_labels
        self.label_per_utterance = label_per_utterance

        self.relevant_columns = [
            "PHQ8_1_NoInterest", "PHQ8_2_Depressed", "PHQ8_3_Sleep", "PHQ8_4_Tired",
            "PHQ8_5_Appetite", "PHQ8_6_Failure", "PHQ8_7_Concentration", "PHQ8_8_Psychomotor"
        ]
        
        # Instead of separate arrays for every utterance, we store participant-level items:
        # self.data will be a list of tuples: [(list_of_utterances, label_vector), ...]
        self.data = []

        self.load_data()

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

        for _, row in labels_df.iterrows():
            participant = row["Participant"]
            transcripts = self.load_textual_features(participant)
            if transcripts is None:
                continue

            # The label is participant-level
            if self.sum_labels:
                # shape [1], storing the sum
                label_values = np.array([row[self.relevant_columns].sum()], dtype=np.float32)
            else:
                # shape [8], storing all items
                label_values = row[self.relevant_columns].to_numpy(dtype=np.float32)

            # Store (list_of_utterances, label_vector, participant_id)
            self.data.append((participant, transcripts, label_values))

    def load_textual_features(self, participant):
        """
        Loads the textual transcripts of a participant from their CSV file.
        Returns a list of utterances (strings) or an empty list if file is unavailable.
        """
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
            df = pd.read_csv(transcript_path, header=0)
            df.columns = df.columns.str.strip()
            
            # Check if the Text column exists
            if "Text" not in df.columns:
                print(f"ERROR: Missing 'Text' column in transcript file for participant {participant}")
                return []
            
            # Only filter by confidence threshold if not a Whisper transcript
            if "Whisper" not in transcript_path and "Confidence" in df.columns:
                df = df[df["Confidence"] >= 0.9]
            
            return df["Text"].tolist()
    
        except Exception as e:
            # Catch any exception during file reading or processing
            print(f"ERROR processing transcript for participant {participant}: {str(e)}")
            return []

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        """
        Returns:
          utterances: list of strings (the participant's utterances)
          label_tensor: shape depends on label_per_utterance
            - if False, shape = [label_dim] (e.g., [1] if sum, or [8] if full items)
            - if True, shape = [T, label_dim], with T=number_of_utterances
        """
        participant_id, utterances, participant_label = self.data[idx]
        # e.g. participant_label is shape [1] or [8], depending on sum_labels

        if not self.label_per_utterance:
            # Just return as is
            return participant_id, utterances, torch.tensor(participant_label, dtype=torch.float32)
        else:
            # Replicate the participant label for each utterance
            T = len(utterances)
            # participant_label might be shape [1] or [8]
            label_dim = participant_label.shape[0]  # 1 or 8
            # replicate -> shape [T, label_dim]
            repeated_labels = np.repeat(participant_label[np.newaxis, :], T, axis=0)
            # repeated_labels: [T, label_dim]
            return participant_id, utterances, torch.tensor(repeated_labels, dtype=torch.float32)

import torch.nn.functional as F
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModel
import torch

def sequence_collate_fn(batch, model, model_type="sentence_transformer", device="cpu"):
    """
    Collate function that can handle:
      - Sentence Transformers or regular Transformers (e.g., BERT, RoBERTa).
      - label_per_utterance=False => each label is 1D (e.g. [1] or [8])
      - label_per_utterance=True  => each label is 2D ([seq_len, label_dim])
    
    Args:
        batch: List of tuples (utterances, labels).
        model: The embedding model (Sentence Transformer or regular Transformer).
        model_type: "sentence_transformer" or "transformer".
        device: Device to perform computations on ("cpu" or "cuda").
    """
    all_ids = [item[0] for item in batch]         # participant IDs
    all_utterances = [item[1] for item in batch]  # each is a list of strings
    all_labels = [item[2] for item in batch]      # each can be shape [label_dim] or [T, label_dim]
    
    # Determine max sequence length in this batch
    max_seq_len = max(len(utt_list) for utt_list in all_utterances)

    batch_embeddings = []
    batch_label_tensors = []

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

        # Pad labels (if needed)
        if label_data.dim() == 1:
            # Means shape [label_dim], i.e. one label
            label_tensor = label_data.to(device)
        else:
            # Already 2D => shape [T, label_dim]
            T, label_dim = label_data.shape
            label_tensor = label_data.to(device)
            # Replace in sequence_collate_fn function:
            if T < max_seq_len:
                # pad with NaNs instead of zeros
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
    Y = torch.stack(batch_label_tensors, dim=0)    # [batch_size, max_seq_len, label_dim]
    
    return all_ids, X, Y, attention_masks



def get_sequence_dataloader(batch_size=4,
                            split="train",
                            shuffle=False,
                            dataset_dir="/mnt/d/EDAIC/Data",
                            label_file_path="/mnt/d/EDAIC/labels/detailed_lables.csv",
                            model_name="sentence-transformers/all-MiniLM-L6-v2",
                            model_type="sentence_transformer",
                            sum_labels=True,
                            label_per_utterance=False):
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

    Returns:
        DataLoader: A DataLoader object for the dataset.
    """
    # Load the dataset
    dataset = SequenceTextualEDAICDataset(
        split=split,
        dataset_dir=dataset_dir,
        label_file_path=label_file_path,
        sum_labels=sum_labels,
        label_per_utterance=label_per_utterance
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
        return sequence_collate_fn(batch, model=model, model_type=model_type, device=str(device))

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
    dataset_dir = "data/"
    label_file_path = "data/labels/detailed_lables.csv"
    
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
    for i, (sample_id, features, labels, attention_masks) in enumerate(dataloader):
        print(f"Batch {i + 1}")
        print(f"Features shape: {features.shape}")
        print(f"Labels shape: {labels.shape}")
        labels_transposed = labels.transpose(1, 2)
        print(f"Transposed Labels: {labels_transposed}")
        print(f"Attention Masks shape: {attention_masks.shape}")
        print(f"Attention Masks: {attention_masks}")
        # Flatten the features tensor and print its last 10 values
        # print("Last element of the second features dimension:")
        # print(features[:, -1, :])
        if i == 2:  # Limit to 3 batches for testing
            break