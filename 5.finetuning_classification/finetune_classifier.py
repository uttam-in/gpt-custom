"""
Section 6.7 - Fine-tune GPT-2 (124M) as a spam classifier.

Run from anywhere (uses the GPU automatically if one is available):
    .venv/bin/python 5.finetuning_classification/finetune_classifier.py            # 5 epochs, like the book
    .venv/bin/python 5.finetuning_classification/finetune_classifier.py --epochs 2

Outputs, written next to this script:
    review_classifier.pth   fine-tuned weights (loaded by s6_8_spam_classifier.ipynb)
    loss-plot.pdf           training vs validation loss
    accuracy-plot.pdf       training vs validation accuracy
"""
import argparse
import json
import time

import tiktoken
import torch

from spam_data import (CHECKPOINT_PATH, HERE, build_spam_classifier, calc_accuracy_loader,
                       create_spam_loaders, plot_values, train_classifier_simple)


def main():
    parser = argparse.ArgumentParser(description="Fine-tune GPT-2 small for spam classification (chapter 6.7)")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    # Data (section 6.2/6.3) and model (section 6.4/6.5)
    tokenizer = tiktoken.get_encoding("gpt2")
    train_dataset, train_loader, val_loader, test_loader = create_spam_loaders(tokenizer, batch_size=args.batch_size)
    model, cfg = build_spam_classifier(device=device)

    # Fine-tune (Listing 6.10 usage)
    start_time = time.time()
    torch.manual_seed(123)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1)
    train_losses, val_losses, train_accs, val_accs, examples_seen = train_classifier_simple(
        model, train_loader, val_loader, optimizer, device,
        num_epochs=args.epochs, eval_freq=50, eval_iter=5,
    )
    execution_time_minutes = (time.time() - start_time) / 60
    print(f"Training completed in {execution_time_minutes:.2f} minutes.")

    # Plots (Listing 6.11)
    epochs_tensor = torch.linspace(0, args.epochs, len(train_losses))
    examples_seen_tensor = torch.linspace(0, examples_seen, len(train_losses))
    plot_values(epochs_tensor, examples_seen_tensor, train_losses, val_losses, label="loss")
    epochs_tensor = torch.linspace(0, args.epochs, len(train_accs))
    examples_seen_tensor = torch.linspace(0, examples_seen, len(train_accs))
    plot_values(epochs_tensor, examples_seen_tensor, train_accs, val_accs, label="accuracy")

    # Accuracy on the FULL datasets (no eval_iter limit)
    train_accuracy = calc_accuracy_loader(train_loader, model, device)
    val_accuracy = calc_accuracy_loader(val_loader, model, device)
    test_accuracy = calc_accuracy_loader(test_loader, model, device)
    print(f"Training accuracy: {train_accuracy*100:.2f}%")
    print(f"Validation accuracy: {val_accuracy*100:.2f}%")
    print(f"Test accuracy: {test_accuracy*100:.2f}%")

    torch.save(model.state_dict(), CHECKPOINT_PATH)
    print(f"Saved {CHECKPOINT_PATH}")

    # Small summary the s6_8 notebook can show without re-training
    with open(HERE / "finetune_results.json", "w") as f:
        json.dump({"epochs": args.epochs, "minutes": round(execution_time_minutes, 2), "device": str(device),
                   "train_accuracy": train_accuracy, "val_accuracy": val_accuracy, "test_accuracy": test_accuracy,
                   "max_length": train_dataset.max_length}, f, indent=2)


if __name__ == "__main__":
    main()
