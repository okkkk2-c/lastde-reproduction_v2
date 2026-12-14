"""Reproduce the token probability and Lastde score plots in Figure 1."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "Lastde_Detector"
sys.path.insert(0, str(REPO / "py_scripts" / "baselines"))
from scoring_methods.fastMDE import get_tau_multiscale_DE


def score_text(model, tokenizer, text):
    inputs = tokenizer(text, return_tensors="pt", return_token_type_ids=False)
    embedding_device = model.get_input_embeddings().weight.device
    inputs = inputs.to(embedding_device)
    logits = model(**inputs, use_cache=False).logits[:, :-1]
    labels = inputs.input_ids[:, 1:].to(logits.device)
    log_probs = logits.float().log_softmax(dim=-1).gather(-1, labels.unsqueeze(-1)).cpu()
    mean_log_prob = log_probs.mean()
    local_statistic = get_tau_multiscale_DE(
        ori_data=log_probs, embed_size=3, epsilon=10 * log_probs.shape[1], tau_prime=5
    )
    score = (mean_log_prob / local_statistic).item()
    if not np.isfinite(score):
        raise ValueError("Lastde score is not finite")
    return {
        "mean_log_probability": mean_log_prob.item(),
        "agg_mde": local_statistic.item(),
        "lastde": score,
        "token_log_probabilities": log_probs.flatten().tolist(),
    }


def save_plot(rows, out, precision):
    human = np.array([row["human"]["lastde"] for row in rows])
    generated = np.array([row["generated"]["lastde"] for row in rows])
    order = generated[:, None] - human[None, :]
    auc = float(np.mean((order > 0) + 0.5 * (order == 0)))
    fig, (series, scores) = plt.subplots(1, 2, figsize=(11, 4))
    groups = (("human", "Human", "#2469a0"), ("generated", "OPT-2.7B", "#b44913"))
    for key, label, color in groups:
        values = rows[0][key]["token_log_probabilities"]
        series.plot(range(1, len(values) + 1), values, label=label, color=color, linewidth=0.9)
    series.set(xlabel="Token position", ylabel="Log probability", title="Token probabilities for pair 1")
    series.legend()
    bins = np.histogram_bin_edges(np.concatenate((human, generated)), bins="auto")
    for values, (_, label, color) in zip((human, generated), groups):
        scores.hist(values, bins=bins, alpha=0.55, label=label, color=color)
    scores.set(xlabel="Lastde score", ylabel="Count", title=f"Lastde scores ({len(rows)} pairs, AUROC {auc:.2%})")
    scores.legend()
    fig.suptitle(f"WritingPrompts / OPT-2.7B ({precision})")
    fig.tight_layout()
    fig.savefig(out / "figure1.png", dpi=180)
    plt.close(fig)
    return auc


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--precision", choices=["fp32", "fp16"], default="fp32")
    parser.add_argument("--limit", type=int, default=150)
    parser.add_argument("--gpu-memory", default="4900MiB")
    parser.add_argument("--cpu-memory", default="1GiB")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    dataset_path = REPO / "datasets/human_llm_data_for_experiment/writing_opt_2.7b.raw_data.json"
    model_path = ROOT / ".models/opt-2.7b"
    data = json.loads(dataset_path.read_text(encoding="utf-8"))
    if not 1 <= args.limit <= len(data["original"]) == len(data["sampled"]):
        parser.error("--limit must be between 1 and the number of complete pairs")
    args.output.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    dtype = {"fp32": torch.float32, "fp16": torch.float16}[args.precision]
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        local_files_only=True,
        dtype=dtype,
        device_map="auto",
        max_memory={0: args.gpu_memory, "cpu": args.cpu_memory},
        offload_folder=str(ROOT / ".models" / f"offload-{args.precision}"),
    ).eval()
    embedding_device = model.get_input_embeddings().weight.device
    device_map = getattr(model, "hf_device_map", None)
    print(f"Input embeddings: {embedding_device}; device map: {device_map}", flush=True)

    rows = []
    paired_texts = zip(data["original"][:args.limit], data["sampled"][:args.limit])
    with (args.output / "scores.jsonl").open("w", encoding="utf-8") as stream:
        for index, (original, sampled) in enumerate(paired_texts, start=1):
            row = {
                "pair": index,
                "human": score_text(model, tokenizer, original),
                "generated": score_text(model, tokenizer, sampled),
            }
            rows.append(row)
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()
            if index == 1 or index % 10 == 0 or index == args.limit:
                print(f"Scored {index}/{args.limit} pairs", flush=True)

    auc = save_plot(rows, args.output, args.precision)
    summary = {
        "pairs": len(rows),
        "lastde_auroc": auc,
        "precision": args.precision,
        "weights": "facebook/opt-2.7b@905a4b602cda5c501f1b3a2650a4152680238254",
        "dataset_sha256": hashlib.sha256(dataset_path.read_bytes()).hexdigest(),
        "author_commit": subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip(),
        "torch": torch.__version__,
        "lastde": {"embed_size": 3, "epsilon_per_token": 10, "tau_prime": 5, "aggregation": "Std"},
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
