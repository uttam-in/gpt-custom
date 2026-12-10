"""
Sections 7.6 + 7.7 - instruction fine-tune GPT-2 medium (355M), then generate and save test set responses.

Run from anywhere:
    .venv/bin/python 6.finetuning_instructions/finetune_instructions.py            # 2 epochs (book setting)
    .venv/bin/python 6.finetuning_instructions/finetune_instructions.py --epochs 1
    .venv/bin/python 6.finetuning_instructions/finetune_instructions.py --model "gpt2-small (124M)"

Writes next to this script:
    gpt2-medium355M-sft.pth              fine-tuned weights (state_dict)
    loss-plot.pdf                        training vs validation loss
    instruction-data-with-response.json  test set entries + "model_response"

Book reference: ~0.9 min on an A100, ~16 min on an M3 MacBook Air CPU (training only).
"""
import argparse
import json
import os
import re
import sys
import time

import tiktoken
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, "..", "4.pretraining"))

from gpt_train import (load_pretrained_gpt2, generate, text_to_token_ids,  # noqa: E402
                       token_ids_to_text, calc_loss_loader, train_model_simple, plot_losses)
from instruction_data import (load_instruction_data, split_data, format_input,  # noqa: E402
                              create_instruction_loaders)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--model", default="gpt2-medium (355M)",
                        choices=["gpt2-small (124M)", "gpt2-medium (355M)", "gpt2-large (774M)", "gpt2-xl (1558M)"])
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-5)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    tokenizer = tiktoken.get_encoding("gpt2")

    # ---- 7.2-7.4 data
    data = load_instruction_data()
    train_data, val_data, test_data = split_data(data)
    print(f"Train {len(train_data)} | Val {len(val_data)} | Test {len(test_data)}")
    train_loader, val_loader, _ = create_instruction_loaders(
        train_data, val_data, test_data, tokenizer, device, batch_size=args.batch_size)

    # ---- 7.5 pretrained model
    model, cfg = load_pretrained_gpt2(args.model, drop_rate=0.0, device=device)
    print(f"Loaded {args.model}")

    # ---- 7.6 fine-tuning
    torch.manual_seed(123)
    with torch.no_grad():
        train_loss = calc_loss_loader(train_loader, model, device, num_batches=5)
        val_loss = calc_loss_loader(val_loader, model, device, num_batches=5)
    print("Initial training loss:", train_loss)
    print("Initial validation loss:", val_loss)

    start_time = time.time()
    torch.manual_seed(123)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1)
    train_losses, val_losses, tokens_seen = train_model_simple(
        model, train_loader, val_loader, optimizer, device,
        num_epochs=args.epochs, eval_freq=5, eval_iter=5,
        start_context=format_input(val_data[0]), tokenizer=tokenizer)
    print(f"Training completed in {(time.time() - start_time) / 60:.2f} minutes.")

    epochs_tensor = torch.linspace(0, args.epochs, len(train_losses))
    plot_path = os.path.join(HERE, "loss-plot.pdf")
    plot_losses(epochs_tensor, tokens_seen, train_losses, val_losses, save_path=plot_path)
    print("Loss plot saved as", plot_path)

    # ---- 7.7 extract and save responses (Listing 7.9)
    from tqdm import tqdm
    model.eval()
    torch.manual_seed(123)
    start_time = time.time()
    for i, entry in tqdm(enumerate(test_data), total=len(test_data)):
        input_text = format_input(entry)
        token_ids = generate(model=model, idx=text_to_token_ids(input_text, tokenizer).to(device),
                             max_new_tokens=256, context_size=cfg["context_length"], eos_id=50256)
        generated_text = token_ids_to_text(token_ids, tokenizer)
        test_data[i]["model_response"] = generated_text[len(input_text):].replace("### Response:", "").strip()
    print(f"Generated {len(test_data)} responses in {(time.time() - start_time) / 60:.2f} minutes.")

    responses_path = os.path.join(HERE, "instruction-data-with-response.json")
    with open(responses_path, "w") as file:
        json.dump(test_data, file, indent=4)
    print("Responses saved as", responses_path)

    for entry in test_data[:3]:
        print(f"\n{format_input(entry)}\n\nCorrect response:\n>> {entry['output']}"
              f"\n\nModel response:\n>> {entry['model_response']}\n-------------------------------------")

    file_name = os.path.join(HERE, f"{re.sub(r'[ ()]', '', args.model)}-sft.pth")
    torch.save(model.state_dict(), file_name)
    print(f"Model saved as {file_name}")


if __name__ == "__main__":
    main()
