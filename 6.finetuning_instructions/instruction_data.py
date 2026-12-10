"""
Reusable instruction fine-tuning helpers from Chapter 7 (Listings 7.1 - 7.6, 7.10, 7.11).
Import them from other notebooks/scripts:
    from instruction_data import (load_instruction_data, format_input, split_data,
                                  InstructionDataset, custom_collate_fn, create_instruction_loaders,
                                  query_model, generate_model_scores, ollama_status)
"""
import json
import os
import urllib.request
from functools import partial

import torch
from torch.utils.data import DataLoader, Dataset

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_URL = ("https://raw.githubusercontent.com/rasbt/LLMs-from-scratch"
            "/main/ch07/01_main-chapter-code/instruction-data.json")
DATA_PATH = os.path.join(HERE, "instruction-data.json")


# --------------------------------------------------------------------------- 7.2 dataset
def download_and_load_file(file_path, url):
    """Listing 7.1 - download the JSON once, then read it from disk."""
    if not os.path.exists(file_path):
        with urllib.request.urlopen(url) as response:
            text_data = response.read().decode("utf-8")
        with open(file_path, "w", encoding="utf-8") as file:
            file.write(text_data)
    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)


def load_instruction_data():
    """The 1,100-entry instruction dataset used in the chapter."""
    return download_and_load_file(DATA_PATH, DATA_URL)


def format_input(entry):
    """Listing 7.2 - Alpaca-style prompt (the ### Input: section is skipped when input is empty)."""
    instruction_text = (
        f"Below is an instruction that describes a task. "
        f"Write a response that appropriately completes the request."
        f"\n\n### Instruction:\n{entry['instruction']}"
    )
    input_text = f"\n\n### Input:\n{entry['input']}" if entry["input"] else ""
    return instruction_text + input_text


def split_data(data):
    """Listing 7.3 - 85% train, 10% test, remaining 5% validation."""
    train_portion = int(len(data) * 0.85)
    test_portion = int(len(data) * 0.1)
    train_data = data[:train_portion]
    test_data = data[train_portion:train_portion + test_portion]
    val_data = data[train_portion + test_portion:]
    return train_data, val_data, test_data


# --------------------------------------------------------------------------- 7.3 batching
class InstructionDataset(Dataset):
    """Listing 7.4 - format + pretokenize every entry (prompt + '### Response:' + answer)."""

    def __init__(self, data, tokenizer):
        self.data = data
        self.encoded_texts = []
        for entry in data:
            instruction_plus_input = format_input(entry)
            response_text = f"\n\n### Response:\n{entry['output']}"
            full_text = instruction_plus_input + response_text
            self.encoded_texts.append(tokenizer.encode(full_text))

    def __getitem__(self, index):
        return self.encoded_texts[index]

    def __len__(self):
        return len(self.data)


def custom_collate_fn(batch, pad_token_id=50256, ignore_index=-100,
                      allowed_max_length=None, device="cpu"):
    """Listing 7.5 - pad to the longest item in the batch, shift targets by 1,
    and replace all but the first padding token in each target with ignore_index (-100)."""
    batch_max_length = max(len(item) + 1 for item in batch)
    inputs_lst, targets_lst = [], []

    for item in batch:
        new_item = item.copy()
        new_item += [pad_token_id]
        padded = new_item + [pad_token_id] * (batch_max_length - len(new_item))
        inputs = torch.tensor(padded[:-1])          # drop the last token for inputs
        targets = torch.tensor(padded[1:])          # shift +1 for targets

        mask = targets == pad_token_id
        indices = torch.nonzero(mask).squeeze()
        if indices.numel() > 1:                     # keep the first end-of-text, mask the rest
            targets[indices[1:]] = ignore_index

        if allowed_max_length is not None:          # optional truncation
            inputs = inputs[:allowed_max_length]
            targets = targets[:allowed_max_length]

        inputs_lst.append(inputs)
        targets_lst.append(targets)

    return torch.stack(inputs_lst).to(device), torch.stack(targets_lst).to(device)


# --------------------------------------------------------------------------- 7.4 data loaders
def create_instruction_loaders(train_data, val_data, test_data, tokenizer, device,
                               batch_size=8, num_workers=0, allowed_max_length=1024):
    """Listing 7.6 - the three data loaders (seed 123 is set right before building them, as in the book)."""
    collate = partial(custom_collate_fn, device=device, allowed_max_length=allowed_max_length)

    torch.manual_seed(123)
    train_loader = DataLoader(InstructionDataset(train_data, tokenizer), batch_size=batch_size,
                              collate_fn=collate, shuffle=True, drop_last=True, num_workers=num_workers)
    val_loader = DataLoader(InstructionDataset(val_data, tokenizer), batch_size=batch_size,
                            collate_fn=collate, shuffle=False, drop_last=False, num_workers=num_workers)
    test_loader = DataLoader(InstructionDataset(test_data, tokenizer), batch_size=batch_size,
                             collate_fn=collate, shuffle=False, drop_last=False, num_workers=num_workers)
    return train_loader, val_loader, test_loader


# --------------------------------------------------------------------------- 7.8 scoring with Ollama
OLLAMA_URL = "http://localhost:11434"


def ollama_status(model="llama3", base_url=OLLAMA_URL):
    """Return (server_running, model_available, available_model_names)."""
    try:
        with urllib.request.urlopen(f"{base_url}/api/tags", timeout=3) as response:
            names = [m["name"] for m in json.load(response).get("models", [])]
    except OSError:
        return False, False, []
    available = any(n == model or n.split(":")[0] == model for n in names)
    return True, available, names


def query_model(prompt, model="llama3", url=f"{OLLAMA_URL}/api/chat"):
    """Listing 7.10 - send one chat message to a local Ollama model (deterministic settings)."""
    data = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "options": {"seed": 123, "temperature": 0, "num_ctx": 2048},
    }
    payload = json.dumps(data).encode("utf-8")
    request = urllib.request.Request(url, data=payload, method="POST")
    request.add_header("Content-Type", "application/json")

    response_data = ""
    with urllib.request.urlopen(request) as response:
        while True:                                  # Ollama streams one JSON object per line
            line = response.readline().decode("utf-8")
            if not line:
                break
            response_json = json.loads(line)
            response_data += response_json["message"]["content"]
    return response_data


def generate_model_scores(json_data, json_key, model="llama3"):
    """Listing 7.11 - ask the judge model for an integer 0-100 score per entry."""
    from tqdm import tqdm

    scores = []
    for entry in tqdm(json_data, desc="Scoring entries"):
        prompt = (
            f"Given the input `{format_input(entry)}` "
            f"and correct output `{entry['output']}`, "
            f"score the model response `{entry[json_key]}`"
            f" on a scale from 0 to 100, where 100 is the best score. "
            f"Respond with the integer number only."
        )
        score = query_model(prompt, model)
        try:
            scores.append(int(score))
        except ValueError:
            print(f"Could not convert score: {score}")
            continue
    return scores
