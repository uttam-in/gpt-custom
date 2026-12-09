"""
Reusable data pipeline from Chapter 2 (Listings 2.5 and 2.6).
Import it from other scripts:  from gpt_data import GPTDatasetV1, create_dataloader_v1
"""
import tiktoken
import torch
from torch.utils.data import Dataset, DataLoader


class GPTDatasetV1(Dataset):
    """Cuts one long text into overlapping (input, target) chunks with a sliding window."""

    def __init__(self, txt, tokenizer, max_length, stride):
        self.input_ids = []
        self.target_ids = []

        token_ids = tokenizer.encode(txt)                      # whole text -> IDs

        # Slide a window of `max_length` tokens across the text, moving `stride` each time
        for i in range(0, len(token_ids) - max_length, stride):
            input_chunk = token_ids[i:i + max_length]          # e.g. tokens 0..3
            target_chunk = token_ids[i + 1:i + max_length + 1]  # same, shifted by 1: 1..4
            self.input_ids.append(torch.tensor(input_chunk))
            self.target_ids.append(torch.tensor(target_chunk))

    def __len__(self):
        """How many (input, target) rows exist."""
        return len(self.input_ids)

    def __getitem__(self, idx):
        """Return row number `idx`."""
        return self.input_ids[idx], self.target_ids[idx]


def create_dataloader_v1(txt, batch_size=4, max_length=256, stride=128,
                         shuffle=True, drop_last=True, num_workers=0):
    tokenizer = tiktoken.get_encoding("gpt2")
    dataset = GPTDatasetV1(txt, tokenizer, max_length, stride)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,     # rows per batch
        shuffle=shuffle,           # random order each epoch (good for training)
        drop_last=drop_last,       # drop a short final batch (avoids loss spikes)
        num_workers=num_workers,   # CPU processes for loading (0 = main process)
    )
    return dataloader
