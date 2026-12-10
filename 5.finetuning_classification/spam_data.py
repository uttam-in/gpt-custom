"""
Reusable spam-classification code from Chapter 6 (Listings 6.1 - 6.12).
Import it from other notebooks/scripts:
    from spam_data import (download_and_unzip_spam_data, create_balanced_dataset, random_split,
                           SpamDataset, create_spam_loaders, build_spam_classifier,
                           calc_accuracy_loader, calc_loss_batch, calc_loss_loader,
                           train_classifier_simple, evaluate_model, plot_values, classify_review)

Importing this also puts the chapter 2-5 folders on sys.path (via gpt_train), so you can use
    from gpt_train import load_pretrained_gpt2, text_to_token_ids, token_ids_to_text
"""
import os
import sys
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / "4.pretraining"))
import gpt_train  # noqa: E402,F401  (adds chapters 2-4 to sys.path)

URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
ZIP_PATH = HERE / "sms_spam_collection.zip"
EXTRACTED_PATH = HERE / "sms_spam_collection"
DATA_FILE_PATH = EXTRACTED_PATH / "SMSSpamCollection.tsv"
TRAIN_CSV, VAL_CSV, TEST_CSV = HERE / "train.csv", HERE / "validation.csv", HERE / "test.csv"
CHECKPOINT_PATH = HERE / "review_classifier.pth"


# --------------------------------------------------------------------------- 6.2 dataset
def download_and_unzip_spam_data(url=URL, zip_path=ZIP_PATH, extracted_path=EXTRACTED_PATH,
                                 data_file_path=DATA_FILE_PATH):
    """Listing 6.1 - download the UCI SMS Spam Collection and save it as a .tsv."""
    if Path(data_file_path).exists():
        print(f"{data_file_path} already exists. Skipping download and extraction.")
        return
    with urllib.request.urlopen(url) as response:          # download
        with open(zip_path, "wb") as out_file:
            out_file.write(response.read())
    with zipfile.ZipFile(zip_path, "r") as zip_ref:         # unzip
        zip_ref.extractall(extracted_path)
    os.rename(Path(extracted_path) / "SMSSpamCollection", data_file_path)   # add .tsv extension
    print(f"File downloaded and saved as {data_file_path}")


def create_balanced_dataset(df):
    """Listing 6.2 - undersample 'ham' to the number of 'spam' messages."""
    num_spam = df[df["Label"] == "spam"].shape[0]
    ham_subset = df[df["Label"] == "ham"].sample(num_spam, random_state=123)
    return pd.concat([ham_subset, df[df["Label"] == "spam"]])


def random_split(df, train_frac, validation_frac):
    """Listing 6.3 - shuffle, then split into train / validation / test (rest)."""
    df = df.sample(frac=1, random_state=123).reset_index(drop=True)
    train_end = int(len(df) * train_frac)
    validation_end = train_end + int(len(df) * validation_frac)
    return df[:train_end], df[train_end:validation_end], df[validation_end:]


def prepare_spam_csvs():
    """Run all of section 6.2 end-to-end: download, balance, label-encode, split, save CSVs."""
    download_and_unzip_spam_data()
    df = pd.read_csv(DATA_FILE_PATH, sep="\t", header=None, names=["Label", "Text"])
    balanced_df = create_balanced_dataset(df)
    balanced_df["Label"] = balanced_df["Label"].map({"ham": 0, "spam": 1})
    train_df, validation_df, test_df = random_split(balanced_df, 0.7, 0.1)
    train_df.to_csv(TRAIN_CSV, index=None)
    validation_df.to_csv(VAL_CSV, index=None)
    test_df.to_csv(TEST_CSV, index=None)


# --------------------------------------------------------------------------- 6.3 data loaders
class SpamDataset(Dataset):
    """Listing 6.4 - tokenize every message and pad (or truncate) to one common length."""

    def __init__(self, csv_file, tokenizer, max_length=None, pad_token_id=50256):
        self.data = pd.read_csv(csv_file)
        self.encoded_texts = [tokenizer.encode(text) for text in self.data["Text"]]   # pretokenize

        if max_length is None:
            self.max_length = self._longest_encoded_length()
        else:
            self.max_length = max_length
            self.encoded_texts = [t[:self.max_length] for t in self.encoded_texts]      # truncate

        self.encoded_texts = [t + [pad_token_id] * (self.max_length - len(t))         # pad
                              for t in self.encoded_texts]

    def __getitem__(self, index):
        encoded = self.encoded_texts[index]
        label = self.data.iloc[index]["Label"]
        return torch.tensor(encoded, dtype=torch.long), torch.tensor(label, dtype=torch.long)

    def __len__(self):
        return len(self.data)

    def _longest_encoded_length(self):
        return max(len(t) for t in self.encoded_texts)


def create_spam_loaders(tokenizer, batch_size=8, num_workers=0):
    """Listing 6.5 - datasets + loaders (val/test padded to the train set's longest message)."""
    if not TRAIN_CSV.exists():
        prepare_spam_csvs()
    train_dataset = SpamDataset(TRAIN_CSV, max_length=None, tokenizer=tokenizer)
    val_dataset = SpamDataset(VAL_CSV, max_length=train_dataset.max_length, tokenizer=tokenizer)
    test_dataset = SpamDataset(TEST_CSV, max_length=train_dataset.max_length, tokenizer=tokenizer)

    torch.manual_seed(123)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, num_workers=num_workers, drop_last=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, num_workers=num_workers, drop_last=False)
    return train_dataset, train_loader, val_loader, test_loader


# --------------------------------------------------------------------------- 6.4 / 6.5 model
def build_spam_classifier(choose_model="gpt2-small (124M)", num_classes=2, device="cpu"):
    """Sections 6.4-6.5 - load GPT-2, freeze it, swap in a 2-class head, unfreeze last block + final norm."""
    model, cfg = gpt_train.load_pretrained_gpt2(choose_model, drop_rate=0.0, device="cpu")
    for param in model.parameters():                       # freeze everything
        param.requires_grad = False
    torch.manual_seed(123)
    model.out_head = torch.nn.Linear(in_features=cfg["emb_dim"], out_features=num_classes)  # Listing 6.7
    for param in model.trf_blocks[-1].parameters():        # last transformer block trainable
        param.requires_grad = True
    for param in model.final_norm.parameters():            # final LayerNorm trainable
        param.requires_grad = True
    return model.to(device), cfg


# --------------------------------------------------------------------------- 6.6 loss / accuracy
def calc_accuracy_loader(data_loader, model, device, num_batches=None):
    """Listing 6.8 - fraction of correct argmax predictions on the LAST token's logits."""
    model.eval()
    correct_predictions, num_examples = 0, 0
    num_batches = len(data_loader) if num_batches is None else min(num_batches, len(data_loader))
    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i < num_batches:
            input_batch, target_batch = input_batch.to(device), target_batch.to(device)
            with torch.no_grad():
                logits = model(input_batch)[:, -1, :]      # logits of last output token
            predicted_labels = torch.argmax(logits, dim=-1)
            num_examples += predicted_labels.shape[0]
            correct_predictions += (predicted_labels == target_batch).sum().item()
        else:
            break
    return correct_predictions / num_examples


def calc_loss_batch(input_batch, target_batch, model, device):
    """Cross-entropy on the last token's logits only."""
    input_batch, target_batch = input_batch.to(device), target_batch.to(device)
    logits = model(input_batch)[:, -1, :]
    return torch.nn.functional.cross_entropy(logits, target_batch)


def calc_loss_loader(data_loader, model, device, num_batches=None):
    """Listing 6.9 - average classification loss over (the first num_batches of) a loader."""
    total_loss = 0.
    if len(data_loader) == 0:
        return float("nan")
    num_batches = len(data_loader) if num_batches is None else min(num_batches, len(data_loader))
    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i < num_batches:
            total_loss += calc_loss_batch(input_batch, target_batch, model, device).item()
        else:
            break
    return total_loss / num_batches


# --------------------------------------------------------------------------- 6.7 fine-tuning
def evaluate_model(model, train_loader, val_loader, device, eval_iter):
    model.eval()
    with torch.no_grad():
        train_loss = calc_loss_loader(train_loader, model, device, num_batches=eval_iter)
        val_loss = calc_loss_loader(val_loader, model, device, num_batches=eval_iter)
    model.train()
    return train_loss, val_loss


def train_classifier_simple(model, train_loader, val_loader, optimizer, device,
                            num_epochs, eval_freq, eval_iter):
    """Listing 6.10 - like train_model_simple, but tracks examples seen and accuracy per epoch."""
    train_losses, val_losses, train_accs, val_accs = [], [], [], []
    examples_seen, global_step = 0, -1

    for epoch in range(num_epochs):
        model.train()
        for input_batch, target_batch in train_loader:
            optimizer.zero_grad()
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            loss.backward()
            optimizer.step()
            examples_seen += input_batch.shape[0]          # examples, not tokens
            global_step += 1

            if global_step % eval_freq == 0:
                train_loss, val_loss = evaluate_model(model, train_loader, val_loader, device, eval_iter)
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                print(f"Ep {epoch+1} (Step {global_step:06d}): "
                      f"Train loss {train_loss:.3f}, Val loss {val_loss:.3f}")

        train_accuracy = calc_accuracy_loader(train_loader, model, device, num_batches=eval_iter)
        val_accuracy = calc_accuracy_loader(val_loader, model, device, num_batches=eval_iter)
        print(f"Training accuracy: {train_accuracy*100:.2f}% | ", end="")
        print(f"Validation accuracy: {val_accuracy*100:.2f}%")
        train_accs.append(train_accuracy)
        val_accs.append(val_accuracy)

    return train_losses, val_losses, train_accs, val_accs, examples_seen


def plot_values(epochs_seen, examples_seen, train_values, val_values, label="loss", save_dir=HERE):
    """Listing 6.11 - train vs validation curve with a second x-axis for examples seen."""
    import matplotlib.pyplot as plt

    fig, ax1 = plt.subplots(figsize=(5, 3))
    ax1.plot(epochs_seen, train_values, label=f"Training {label}")
    ax1.plot(epochs_seen, val_values, linestyle="-.", label=f"Validation {label}")
    ax1.set_xlabel("Epochs")
    ax1.set_ylabel(label.capitalize())
    ax1.legend()
    ax2 = ax1.twiny()
    ax2.plot(examples_seen, train_values, alpha=0)          # invisible, aligns the ticks
    ax2.set_xlabel("Examples seen")
    fig.tight_layout()
    fig.savefig(Path(save_dir) / f"{label}-plot.pdf")
    return fig


# --------------------------------------------------------------------------- 6.8 inference
def classify_review(text, model, tokenizer, device, max_length=None, pad_token_id=50256):
    """
    Listing 6.12 - classify one message as 'spam' / 'not spam'.
    Fix vs the printed listing: the context length is pos_emb.weight.shape[0] (1024), not shape[1]
    (that's emb_dim); and max_length=None falls back to the context length.
    """
    model.eval()
    input_ids = tokenizer.encode(text)
    supported_context_length = model.pos_emb.weight.shape[0]
    if max_length is None:
        max_length = supported_context_length
    input_ids = input_ids[:min(max_length, supported_context_length)]     # truncate
    input_ids += [pad_token_id] * (max_length - len(input_ids))            # pad
    input_tensor = torch.tensor(input_ids, device=device).unsqueeze(0)    # add batch dim
    with torch.no_grad():
        logits = model(input_tensor)[:, -1, :]
    predicted_label = torch.argmax(logits, dim=-1).item()
    return "spam" if predicted_label == 1 else "not spam"
