"""
Reusable pretraining utilities from Chapter 5 (Listings 5.1 - 5.5).
Import them from other notebooks/scripts:
    from gpt_train import (text_to_token_ids, token_ids_to_text, calc_loss_batch, calc_loss_loader,
                           train_model_simple, generate, plot_losses,
                           download_and_load_gpt2, load_weights_into_gpt, MODEL_CONFIGS)

Pulls in the earlier chapters' modules too, so after `import gpt_train` you can also do
    from gpt_data import create_dataloader_v1
    from gpt_model import GPTModel, GPT_CONFIG_124M, generate_text_simple
"""
import json
import os
import struct
import sys
import urllib.request

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, ".."))
for folder in ["1.data_preparation", "2.attention_mechanisms", "3.gpt_model"]:
    path = os.path.join(REPO_ROOT, folder)
    if path not in sys.path:
        sys.path.append(path)

from gpt_model import generate_text_simple  # noqa: E402

VERDICT_PATH = os.path.join(REPO_ROOT, "1.data_preparation", "the-verdict.txt")
GPT2_DIR = os.path.join(REPO_ROOT, "gpt2")   # downloaded OpenAI GPT-2 weights live here


# --------------------------------------------------------------------------- 5.1 text <-> ids, loss
def text_to_token_ids(text, tokenizer):
    """Listing 5.1 - text -> (1, n_tokens) tensor."""
    encoded = tokenizer.encode(text, allowed_special={"<|endoftext|>"})
    return torch.tensor(encoded).unsqueeze(0)          # add batch dimension


def token_ids_to_text(token_ids, tokenizer):
    """Listing 5.1 - (1, n_tokens) tensor -> text."""
    flat = token_ids.squeeze(0)                        # remove batch dimension
    return tokenizer.decode(flat.tolist())


def calc_loss_batch(input_batch, target_batch, model, device):
    """Cross-entropy of one batch: (b, T, vocab) logits vs (b, T) targets."""
    input_batch = input_batch.to(device)
    target_batch = target_batch.to(device)
    logits = model(input_batch)
    return torch.nn.functional.cross_entropy(logits.flatten(0, 1), target_batch.flatten())


def calc_loss_loader(data_loader, model, device, num_batches=None):
    """Listing 5.2 - average loss over (the first num_batches of) a data loader."""
    total_loss = 0.
    if len(data_loader) == 0:
        return float("nan")
    elif num_batches is None:
        num_batches = len(data_loader)
    else:
        num_batches = min(num_batches, len(data_loader))
    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i < num_batches:
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            total_loss += loss.item()
        else:
            break
    return total_loss / num_batches


# --------------------------------------------------------------------------- 5.2 training loop
def evaluate_model(model, train_loader, val_loader, device, eval_iter):
    """Train/val loss with dropout off and no gradient tracking."""
    model.eval()
    with torch.no_grad():
        train_loss = calc_loss_loader(train_loader, model, device, num_batches=eval_iter)
        val_loss = calc_loss_loader(val_loader, model, device, num_batches=eval_iter)
    model.train()
    return train_loss, val_loss


def generate_and_print_sample(model, tokenizer, device, start_context):
    """Greedy-generate 50 tokens from start_context and print them on one line."""
    model.eval()
    context_size = model.pos_emb.weight.shape[0]
    encoded = text_to_token_ids(start_context, tokenizer).to(device)
    with torch.no_grad():
        token_ids = generate_text_simple(model=model, idx=encoded,
                                         max_new_tokens=50, context_size=context_size)
    decoded_text = token_ids_to_text(token_ids, tokenizer)
    print(decoded_text.replace("\n", " "))
    model.train()


def train_model_simple(model, train_loader, val_loader, optimizer, device, num_epochs,
                       eval_freq, eval_iter, start_context, tokenizer):
    """Listing 5.3 - the main pretraining loop."""
    train_losses, val_losses, track_tokens_seen = [], [], []
    tokens_seen, global_step = 0, -1

    for epoch in range(num_epochs):
        model.train()
        for input_batch, target_batch in train_loader:
            optimizer.zero_grad()                                  # reset gradients
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            loss.backward()                                        # compute gradients
            optimizer.step()                                       # update weights
            tokens_seen += input_batch.numel()
            global_step += 1

            if global_step % eval_freq == 0:                       # optional evaluation step
                train_loss, val_loss = evaluate_model(model, train_loader, val_loader, device, eval_iter)
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                track_tokens_seen.append(tokens_seen)
                print(f"Ep {epoch+1} (Step {global_step:06d}): "
                      f"Train loss {train_loss:.3f}, Val loss {val_loss:.3f}")

        generate_and_print_sample(model, tokenizer, device, start_context)   # sample after each epoch
    return train_losses, val_losses, track_tokens_seen


def plot_losses(epochs_seen, tokens_seen, train_losses, val_losses, save_path=None):
    """Training vs validation loss, with a second x-axis for tokens seen."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    fig, ax1 = plt.subplots(figsize=(5, 3))
    ax1.plot(epochs_seen, train_losses, label="Training loss")
    ax1.plot(epochs_seen, val_losses, linestyle="-.", label="Validation loss")
    ax1.set_xlabel("Epochs")
    ax1.set_ylabel("Loss")
    ax1.legend(loc="upper right")
    ax1.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax2 = ax1.twiny()
    ax2.plot(tokens_seen, train_losses, alpha=0)                   # invisible, just aligns the ticks
    ax2.set_xlabel("Tokens seen")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path)
    return fig


# --------------------------------------------------------------------------- 5.3 decoding strategies
def generate(model, idx, max_new_tokens, context_size, temperature=0.0, top_k=None, eos_id=None):
    """Listing 5.4 - generation with temperature scaling, top-k sampling and early stopping."""
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_size:]
        with torch.no_grad():
            logits = model(idx_cond)
        logits = logits[:, -1, :]

        if top_k is not None:                                      # keep only the top-k logits
            top_logits, _ = torch.topk(logits, top_k)
            min_val = top_logits[:, -1]
            logits = torch.where(logits < min_val,
                                 torch.tensor(float("-inf")).to(logits.device), logits)

        if temperature > 0.0:                                      # sample
            logits = logits / temperature
            probs = torch.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
        else:                                                      # greedy
            idx_next = torch.argmax(logits, dim=-1, keepdim=True)

        if idx_next == eos_id:                                     # stop at end-of-sequence
            break
        idx = torch.cat((idx, idx_next), dim=1)
    return idx


# --------------------------------------------------------------------------- 5.5 OpenAI GPT-2 weights
MODEL_CONFIGS = {
    "gpt2-small (124M)": {"emb_dim": 768, "n_layers": 12, "n_heads": 12},
    "gpt2-medium (355M)": {"emb_dim": 1024, "n_layers": 24, "n_heads": 16},
    "gpt2-large (774M)": {"emb_dim": 1280, "n_layers": 36, "n_heads": 20},
    "gpt2-xl (1558M)": {"emb_dim": 1600, "n_layers": 48, "n_heads": 25},
}

_HF_REPOS = {"124M": "gpt2", "355M": "gpt2-medium", "774M": "gpt2-large", "1558M": "gpt2-xl"}


def _read_safetensors(path):
    """Minimal safetensors reader (8-byte header size, JSON header, raw float32 bytes) - no extra package."""
    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len))
        data = f.read()
    tensors = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        assert info["dtype"] == "F32", f"unexpected dtype {info['dtype']} for {name}"
        start, end = info["data_offsets"]
        tensors[name] = np.frombuffer(data[start:end], dtype=np.float32).reshape(info["shape"])
    return tensors


def download_and_load_gpt2(model_size="124M", models_dir=GPT2_DIR):
    """
    Same interface as the book's gpt_download.py: returns (settings, params) with the same nested
    `params` layout (wte, wpe, blocks[i].attn.c_attn.w, ..., g, b).
    Difference: the weights come from Hugging Face's safetensors copy of OpenAI's GPT-2 checkpoint,
    so TensorFlow is not needed.
    """
    if model_size not in _HF_REPOS:
        raise ValueError(f"model_size must be one of {list(_HF_REPOS)}")
    model_dir = os.path.join(models_dir, model_size)
    file_path = os.path.join(model_dir, "model.safetensors")
    if not os.path.exists(file_path):
        os.makedirs(model_dir, exist_ok=True)
        url = f"https://huggingface.co/openai-community/{_HF_REPOS[model_size]}/resolve/main/model.safetensors"
        print(f"Downloading {url} ...")
        urllib.request.urlretrieve(url, file_path)

    raw = {k.removeprefix("transformer."): v for k, v in _read_safetensors(file_path).items()}
    n_layer = 1 + max(int(k.split(".")[1]) for k in raw if k.startswith("h."))

    params = {"wte": raw["wte.weight"], "wpe": raw["wpe.weight"],
              "g": raw["ln_f.weight"], "b": raw["ln_f.bias"], "blocks": []}
    for i in range(n_layer):
        p = f"h.{i}."
        params["blocks"].append({
            "attn": {"c_attn": {"w": raw[p + "attn.c_attn.weight"], "b": raw[p + "attn.c_attn.bias"]},
                     "c_proj": {"w": raw[p + "attn.c_proj.weight"], "b": raw[p + "attn.c_proj.bias"]}},
            "mlp": {"c_fc": {"w": raw[p + "mlp.c_fc.weight"], "b": raw[p + "mlp.c_fc.bias"]},
                    "c_proj": {"w": raw[p + "mlp.c_proj.weight"], "b": raw[p + "mlp.c_proj.bias"]}},
            "ln_1": {"g": raw[p + "ln_1.weight"], "b": raw[p + "ln_1.bias"]},
            "ln_2": {"g": raw[p + "ln_2.weight"], "b": raw[p + "ln_2.bias"]},
        })

    emb_dim = params["wte"].shape[1]
    settings = {"n_vocab": params["wte"].shape[0], "n_ctx": params["wpe"].shape[0],
                "n_embd": emb_dim, "n_layer": n_layer, "n_head": emb_dim // 64}
    return settings, params


def assign(left, right):
    """Copy a numpy array into a Parameter, refusing silently mismatched shapes."""
    if left.shape != right.shape:
        raise ValueError(f"Shape mismatch. Left: {left.shape}, Right: {right.shape}")
    return torch.nn.Parameter(torch.tensor(right))


def load_weights_into_gpt(gpt, params):
    """Listing 5.5 - map OpenAI's GPT-2 parameter names onto our GPTModel."""
    gpt.pos_emb.weight = assign(gpt.pos_emb.weight, params["wpe"])
    gpt.tok_emb.weight = assign(gpt.tok_emb.weight, params["wte"])

    for b in range(len(params["blocks"])):
        blk, att = params["blocks"][b], gpt.trf_blocks[b].att

        q_w, k_w, v_w = np.split(blk["attn"]["c_attn"]["w"], 3, axis=-1)   # fused QKV -> 3 parts
        att.W_query.weight = assign(att.W_query.weight, q_w.T)
        att.W_key.weight = assign(att.W_key.weight, k_w.T)
        att.W_value.weight = assign(att.W_value.weight, v_w.T)

        q_b, k_b, v_b = np.split(blk["attn"]["c_attn"]["b"], 3, axis=-1)
        att.W_query.bias = assign(att.W_query.bias, q_b)
        att.W_key.bias = assign(att.W_key.bias, k_b)
        att.W_value.bias = assign(att.W_value.bias, v_b)

        att.out_proj.weight = assign(att.out_proj.weight, blk["attn"]["c_proj"]["w"].T)
        att.out_proj.bias = assign(att.out_proj.bias, blk["attn"]["c_proj"]["b"])

        ff = gpt.trf_blocks[b].ff.layers
        ff[0].weight = assign(ff[0].weight, blk["mlp"]["c_fc"]["w"].T)
        ff[0].bias = assign(ff[0].bias, blk["mlp"]["c_fc"]["b"])
        ff[2].weight = assign(ff[2].weight, blk["mlp"]["c_proj"]["w"].T)
        ff[2].bias = assign(ff[2].bias, blk["mlp"]["c_proj"]["b"])

        gpt.trf_blocks[b].norm1.scale = assign(gpt.trf_blocks[b].norm1.scale, blk["ln_1"]["g"])
        gpt.trf_blocks[b].norm1.shift = assign(gpt.trf_blocks[b].norm1.shift, blk["ln_1"]["b"])
        gpt.trf_blocks[b].norm2.scale = assign(gpt.trf_blocks[b].norm2.scale, blk["ln_2"]["g"])
        gpt.trf_blocks[b].norm2.shift = assign(gpt.trf_blocks[b].norm2.shift, blk["ln_2"]["b"])

    gpt.final_norm.scale = assign(gpt.final_norm.scale, params["g"])
    gpt.final_norm.shift = assign(gpt.final_norm.shift, params["b"])
    gpt.out_head.weight = assign(gpt.out_head.weight, params["wte"])    # weight tying


def load_pretrained_gpt2(choose_model="gpt2-small (124M)", drop_rate=0.0, device="cpu"):
    """Convenience for chapters 6/7: build GPTModel with GPT-2 settings and load OpenAI weights."""
    from gpt_model import GPT_CONFIG_124M, GPTModel
    cfg = GPT_CONFIG_124M.copy()
    cfg.update(MODEL_CONFIGS[choose_model])
    cfg.update({"context_length": 1024, "qkv_bias": True, "drop_rate": drop_rate})
    model_size = choose_model.split(" ")[-1].lstrip("(").rstrip(")")
    _, params = download_and_load_gpt2(model_size=model_size)
    model = GPTModel(cfg)
    load_weights_into_gpt(model, params)
    model.to(device).eval()
    return model, cfg
