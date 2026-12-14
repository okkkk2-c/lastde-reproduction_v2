"""Build a matched 50/50 WritingPrompts mixture for a representative S16 run."""

import argparse
from collections import defaultdict
import json
from pathlib import Path


def index_pairs(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    indexed = defaultdict(list)
    for human, generated in zip(data["original"], data["sampled"], strict=True):
        human = " ".join(human.split())
        generated = " ".join(generated.split())
        indexed[tuple(human.split()[:18])].append((human, generated))
    return {key: pairs[0] for key, pairs in indexed.items() if len(pairs) == 1}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    first, second = (
        index_pairs(args.data_dir / f"writing_{model}.raw_data.json")
        for model in ("llama2_13b", "opt_13b")
    )
    result = {"original": [], "sampled": []}
    for key in sorted(first.keys() & second.keys()):
        human_a, generated_a = first[key]
        human_b, generated_b = second[key]
        if not (human_a.startswith(human_b) or human_b.startswith(human_a)):
            continue
        length = min(map(len, (human_a, human_b, generated_a, generated_b)))
        half = length // 2
        mixed = generated_a[:half].rstrip() + " " + generated_b[length-half:length].lstrip()
        result["original"].append(human_a[:length])
        result["sampled"].append(mixed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    print(f"Matched {len(result['original'])} pairs")


if __name__ == "__main__":
    main()
