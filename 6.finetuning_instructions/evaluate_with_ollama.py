"""
Section 7.8 - score the fine-tuned model's test set responses (0-100) with a local Ollama judge model.

Prerequisites:
    1. Run finetune_instructions.py first (creates instruction-data-with-response.json).
    2. Start Ollama (`ollama serve` in another terminal) and pull a judge model once:
           ollama pull llama3        # ~4.7 GB, needs ~16 GB RAM  (or: ollama pull phi3 for ~8 GB RAM)

Run:
    .venv/bin/python 6.finetuning_instructions/evaluate_with_ollama.py
    .venv/bin/python 6.finetuning_instructions/evaluate_with_ollama.py --model phi3 --verbose 3

Book reference: average score 50.32 with llama3 (Ollama is not fully deterministic, expect some variation).
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(HERE)

from instruction_data import format_input, generate_model_scores, ollama_status, query_model  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="llama3", help="Ollama judge model (default: llama3)")
    parser.add_argument("--file", default=os.path.join(HERE, "instruction-data-with-response.json"))
    parser.add_argument("--json-key", default="model_response")
    parser.add_argument("--verbose", type=int, default=0,
                        help="also print the judge's full reasoning for the first N entries")
    args = parser.parse_args()

    if not os.path.exists(args.file):
        sys.exit(f"{args.file} not found - run finetune_instructions.py first.")

    running, available, names = ollama_status(args.model)
    if not running:
        sys.exit("Ollama server is not reachable on localhost:11434. Start it with `ollama serve`.")
    if not available:
        sys.exit(f"Ollama model '{args.model}' is not pulled (available: {names or 'none'}).\n"
                 f"Pull it once with:  ollama pull {args.model}")

    with open(args.file) as f:
        test_data = json.load(f)

    for entry in test_data[:args.verbose]:
        prompt = (f"Given the input `{format_input(entry)}` "
                  f"and correct output `{entry['output']}`, "
                  f"score the model response `{entry[args.json_key]}`"
                  f" on a scale from 0 to 100, where 100 is the best score. ")
        print(f"\nDataset response:\n>> {entry['output']}\n\nModel response:\n>> {entry[args.json_key]}")
        print(f"\nScore:\n>> {query_model(prompt, args.model)}\n\n-------------------------")

    scores = generate_model_scores(test_data, args.json_key, model=args.model)
    print(f"Number of scores: {len(scores)} of {len(test_data)}")
    if scores:
        print(f"Average score: {sum(scores) / len(scores):.2f}\n")


if __name__ == "__main__":
    main()
