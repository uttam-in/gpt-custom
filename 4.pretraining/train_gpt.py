"""
Section 5.2 - Training an LLM (pretraining GPT-124M from scratch on "The Verdict").

This is a script (not a notebook) because it is the long-running training job.

Run from anywhere:
    .venv/bin/python 4.pretraining/train_gpt.py                 # 10 epochs, book settings
    .venv/bin/python 4.pretraining/train_gpt.py --epochs 2      # quick run
    .venv/bin/python 4.pretraining/train_gpt.py --device cpu    # force CPU (book numbers were on CPU)

Writes next to this file (unless --out is given):
    model_and_optimizer.pth   model + AdamW state + loss history   (used by s5_2 / s5_3 / s5_4 notebooks)
    loss-plot.pdf             training vs validation loss (Figure 5.12)
"""
import argparse
import os
import time

import tiktoken
import torch

import gpt_train  # noqa: F401  (puts chapters 2-4 folders on sys.path)
from gpt_data import create_dataloader_v1
from gpt_model import GPT_CONFIG_124M as BASE_CONFIG, GPTModel
from gpt_train import VERDICT_PATH, plot_losses, train_model_simple

HERE = os.path.dirname(os.path.abspath(__file__))

# Same as chapter 4's config, but with a shorter context (1024 -> 256) to train on a laptop
GPT_CONFIG_124M = {**BASE_CONFIG, "context_length": 256}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--out", default=os.path.join(HERE, "model_and_optimizer.pth"))
    parser.add_argument("--plot", default=os.path.join(HERE, "loss-plot.pdf"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    device = torch.device(args.device)
    print(f"Device: {device}")

    # ---- data: 90% train / 10% validation (section 5.1.3)
    with open(VERDICT_PATH, "r", encoding="utf-8") as f:
        text_data = f.read()
    split_idx = int(0.90 * len(text_data))
    train_data, val_data = text_data[:split_idx], text_data[split_idx:]

    torch.manual_seed(123)
    ctx = GPT_CONFIG_124M["context_length"]
    train_loader = create_dataloader_v1(train_data, batch_size=2, max_length=ctx, stride=ctx,
                                        drop_last=True, shuffle=True, num_workers=0)
    val_loader = create_dataloader_v1(val_data, batch_size=2, max_length=ctx, stride=ctx,
                                      drop_last=False, shuffle=False, num_workers=0)
    print(f"Train batches: {len(train_loader)}   Val batches: {len(val_loader)}")

    # ---- model + optimizer (book settings)
    torch.manual_seed(123)
    model = GPTModel(GPT_CONFIG_124M)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0004, weight_decay=0.1)
    tokenizer = tiktoken.get_encoding("gpt2")

    # ---- train
    start = time.time()
    train_losses, val_losses, tokens_seen = train_model_simple(
        model, train_loader, val_loader, optimizer, device,
        num_epochs=args.epochs, eval_freq=5, eval_iter=5,
        start_context="Every effort moves you", tokenizer=tokenizer,
    )
    minutes = (time.time() - start) / 60
    print(f"Training completed in {minutes:.2f} minutes.")

    # ---- save model + optimizer (section 5.4) and the loss history for the notebooks
    torch.save({
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "config": GPT_CONFIG_124M,
        "history": {"train_losses": train_losses, "val_losses": val_losses,
                    "tokens_seen": tokens_seen, "num_epochs": args.epochs},
    }, args.out)
    print(f"Saved {args.out}")

    # ---- loss plot (Figure 5.12)
    epochs_tensor = torch.linspace(0, args.epochs, len(train_losses))
    plot_losses(epochs_tensor, tokens_seen, train_losses, val_losses, save_path=args.plot)
    print(f"Saved {args.plot}")


if __name__ == "__main__":
    main()
