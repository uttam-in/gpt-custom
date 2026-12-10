# gpt-custom

Personal research into how attention mechanisms, and self-attention in particular, work inside large language models. The project builds a GPT-style model from scratch in PyTorch, one concept at a time. It follows the architectures that published LLMs are built on, with each idea re-derived in code and checked numerically.

## Research focus: attention

Most of the repo leads up to, or builds on, attention. The notebooks in [2.attention_mechanisms/](2.attention_mechanisms/) go through it in stages:

1. **Simplified self-attention.** Each token is scored against every other token with dot products, and the scores are normalized with softmax. The output for each token is a "context vector": a weighted mix of all the input vectors.
2. **Scaled dot-product attention.** Trainable query, key and value projections are added (W_q, W_k, W_v). Scores are divided by √d_k so that softmax doesn't saturate and stop the model learning.
3. **Causal (masked) attention.** Future tokens are hidden with a −∞ mask before softmax, so each token only sees the past. Dropout is applied to the attention weights.
4. **Multi-head attention.** Several attention heads run in parallel. They are implemented first as separate stacked modules, then as one projection split into heads with batched matrix multiplication, which is how production models do it.

Each step includes checks rather than just assertions. For example:
- the masked-and-renormalized weights equal a softmax over only the visible tokens
- changing a future token leaves earlier outputs unchanged
- the stacked-heads version and the split-weights version produce identical results

## Reference architectures

The model follows established, published designs. Nothing here is a novel architecture.

| Component | Reference |
|---|---|
| Scaled dot-product and multi-head attention | Transformer (Vaswani et al., 2017, *Attention Is All You Need*) |
| Decoder-only GPT model: token and position embeddings, stacked transformer blocks, next-token prediction | GPT-2 (Radford et al., 2019, *Language Models are Unsupervised Multitask Learners*) |
| Layer normalization before attention and before the feed-forward layer (pre-LayerNorm) | GPT-2 |
| GELU activation, 4× feed-forward expansion, shortcut (residual) connections | GPT-2 |
| Pretrained weights for the 124M and 355M models | OpenAI GPT-2 release (loaded from the Hugging Face copy) |
| Alpaca-style instruction prompts | Stanford Alpaca (Taori et al., 2023) |

The model is checked against these designs: after loading OpenAI's GPT-2 weights into the from-scratch code, it generates coherent text, which it couldn't do if the layers didn't match.

The structure and code follow Sebastian Raschka, *Build a Large Language Model (From Scratch)*, Manning, 2024 ([companion repository](https://github.com/rasbt/LLMs-from-scratch)).

## Repository layout

| Folder | Topic | Shared module |
|---|---|---|
| [1.data_preparation/](1.data_preparation/) | Tokenization, byte-pair encoding, sliding-window datasets, token and position embeddings | `gpt_data.py` |
| [2.attention_mechanisms/](2.attention_mechanisms/) | Self-attention, causal attention, multi-head attention | `gpt_attention.py` |
| [3.gpt_model/](3.gpt_model/) | LayerNorm, GELU, transformer block, full GPT model, text generation | `gpt_model.py` |
| [4.pretraining/](4.pretraining/) | Loss and perplexity, training loop, decoding strategies, loading GPT-2 weights | `gpt_train.py` |
| [5.finetuning_classification/](5.finetuning_classification/) | Fine-tuning GPT-2 124M as an SMS spam classifier | `spam_data.py` |
| [6.finetuning_instructions/](6.finetuning_instructions/) | Instruction fine-tuning GPT-2 355M, evaluation with a local LLM | `instruction_data.py` |

Notebooks are named by section (for example `s3_5a_causal_mask.ipynb`). Each folder's shared module holds the final version of its classes and functions, and later folders import from it.

Long training jobs are standalone scripts rather than notebooks: [train_gpt.py](4.pretraining/train_gpt.py), [finetune_classifier.py](5.finetuning_classification/finetune_classifier.py) and [finetune_instructions.py](6.finetuning_instructions/finetune_instructions.py). Each saves its checkpoint and plots next to itself, and the notebooks in the same folder load those results.

## Running it

Requires Python 3.12 with `torch`, `tiktoken`, `numpy`, `matplotlib`, `pandas`, `tqdm` and Jupyter.

```bash
python -m venv .venv
.venv/bin/pip install torch tiktoken numpy matplotlib pandas tqdm jupyter

# Train or fine-tune first; later notebooks in each folder load these checkpoints
cd 4.pretraining && ../.venv/bin/python train_gpt.py
cd ../5.finetuning_classification && ../.venv/bin/python finetune_classifier.py
cd ../6.finetuning_instructions && ../.venv/bin/python finetune_instructions.py
```

The GPT-2 weights (about 2 GB) are downloaded to `gpt2/` on first use. They, and the trained checkpoints (`*.pth`), are kept out of git.

Optional: section 7.8 scores the instruction-tuned model's answers with a local [Ollama](https://ollama.com) model:

```bash
ollama pull llama3
cd 6.finetuning_instructions && ../.venv/bin/python evaluate_with_ollama.py
```

## Results

| Experiment | Result |
|---|---|
| Spam classifier (GPT-2 124M) | 95.67% test accuracy after 5 epochs, about 1 minute on GPU |
| Instruction fine-tuning (GPT-2 355M) | Validation loss 3.76 → 0.66 after 2 epochs, about 2 minutes on GPU |
| Pretraining on a short story | Training loss 9.78 → 0.39 on CPU; the validation loss stays high, which shows overfitting on a tiny corpus |
