"""Run or summarize the representative Lastde runs using the authors' release."""

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
BLACK = (
    ("xsum_gpt2_xl", "M2_xsum_gpt2xl_gptj_black"),
    ("xsum_gpt4turbo", "M2_xsum_gpt4turbo_gptj_black"),
    ("xsum_opt_2.7b", "M2_xsum_opt_2.7b_gptj_black"),
    ("reddit_gpt2_xl", "M2_reddit_gpt2_xl_gptj_black"),
    ("reddit_opt_2.7b", "M2_reddit_opt_2.7b_gptj_black"),
)
WHITE = (
    ("xsum_gpt2_xl", "M1_xsum_gpt2xl_white"),
    ("squad_gpt2_xl", "M1_squad_gpt2xl_white"),
    ("xsum_opt_2.7b", "M1_xsum_opt27_white"),
    ("squad_opt_2.7b", "M1_squad_opt27_white"),
)
METHODS = (
    ("Lastde", "statistic_detect.py", "stat", "lastde", []),
    ("Fast-DetectGPT", "fast_detect_gpt.py", "fast", "sampling_discrepancy",
     ["--n_samples", "10000", "--seed", "0"]),
    ("Lastde++", "lastde_doubleplus.py", "lastdepp", "lastde_doubleplus",
     ["--n_samples", "100", "--embed_size", "4", "--epsilon", "8",
      "--tau_prime", "15", "--seed", "0"]),
)


def load_auc(path):
    result = json.loads(path.read_text(encoding="utf-8"))
    pred = result["predictions"]
    if len(pred["real"]) != 150 or len(pred["samples"]) != 150:
        raise ValueError(f"Expected 150 scores per class: {path}")
    return result["metrics"]["roc_auc"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--author-repo", type=Path, default=ROOT / "Lastde_Detector")
    parser.add_argument("--results", type=Path, default=ROOT / "reproduction/results")
    parser.add_argument("--scope", choices=["white", "black", "all"], default="all")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--summarize-only", action="store_true")
    action.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    author = args.author_repo.resolve()
    results = args.results.resolve()
    rows = []
    for setting, experiments in (("white", WHITE), ("black", BLACK)):
        if args.scope not in ("all", setting):
            continue
        for dataset_id, folder in experiments:
            dataset, source = dataset_id.split("_", 1)
            scorer = source if setting == "white" else "gptj_6b"
            data = author / "datasets/human_llm_data_for_experiment" / dataset_id
            for name, script, prefix, suffix, options in METHODS:
                out = results / folder
                path = out / f"{prefix}.{suffix}.json"
                cmd = [
                    sys.executable, "-u", str(author / "py_scripts/baselines" / script),
                    "--dataset_file", str(data), "--output_file", str(out / prefix),
                    "--scoring_model_name", scorer,
                ]
                if options:
                    cmd.extend(["--reference_model_name", scorer, *options])
                if args.dry_run:
                    print(" ".join(cmd))
                    continue
                if not args.summarize_only and not path.exists():
                    out.mkdir(parents=True, exist_ok=True)
                    with (out / f"{prefix}.log").open("w", encoding="utf-8") as log:
                        print(f"Running {dataset_id}: {name}", flush=True)
                        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
                auc = load_auc(path)
                rows.append((setting, dataset, source, scorer, name, auc, 150))
                print(f"{setting:5s} {dataset_id:21s} {name:14s} {auc:.2%}  150 pairs")
    if not args.dry_run:
        with (results / f"official_subset_{args.scope}.csv").open(
            "w", newline="", encoding="utf-8"
        ) as stream:
            writer = csv.writer(stream)
            writer.writerow(("setting", "dataset", "source", "scorer", "method", "auroc", "pairs"))
            writer.writerows(rows)


if __name__ == "__main__":
    main()
