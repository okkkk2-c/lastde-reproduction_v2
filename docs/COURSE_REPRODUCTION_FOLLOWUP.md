# Course reproduction follow-up

This follow-up covers a representative subset on the authors' released paired texts. Earlier self-generated runs in this repository remain useful as a separate comparison.

## Results and presentation assets

- [Main results CSV](../results/course_evidence/official_subset_all.csv): four white-box and five black-box combinations, each with 150 pairs. The three highlighted methods are Lastde, Fast-DetectGPT, and Lastde++.
- [Main results terminal screenshot](../results/course_evidence/main_results_terminal.jpeg)
- [S1 token probability and Lastde distributions](../results/course_evidence/S1_full_fp32/figure1.png): WritingPrompts, OPT-2.7B, 150 pairs, 99.80% AUROC. The trace shows the first released pair.
- [S2 multiscale entropy](../results/course_evidence/S2_multiscale_entropy/multiscale_entropy.png): the first three released WritingPrompts/OPT-2.7B pairs, scales 1–15, window size 3, and one histogram bin per scored token. This is a representative example using the method of Figure 9.
- [S4 SQuAD score distributions](../results/course_evidence/S4_squad_score_distributions/squad_lastde_vs_lastdepp.png)
- [S6 contrast sample count](../results/course_evidence/S6_opt27_xsum_sampling/sampling_vs_auroc.png): XSum, OPT-2.7B, 150 fixed pairs, with 10, 20, 50, or 100 contrast samples per text.
- [S16 mixed text](../results/course_evidence/S16_writing_mixture/summary.csv) and [terminal screenshot](../results/course_evidence/S16_mixture_terminal.jpeg): 140 matched WritingPrompts pairs, a 50/50 character mix of the beginning of a Llama 2-13B completion and the end of an OPT-13B completion at a common length, scored with GPT-J-6B. The reported TPR is measured descriptively on the same evaluation scores at empirical FPR at most 5%. This uses released data and a representative reconstruction of the experiment.
- [S17 low-FPR evaluation](../results/course_evidence/S17_low_fpr_whitebox/summary.csv): descriptive TPR at empirical FPR at most 1% on the four white-box cells, without applying a threshold calibrated on an independent set.

The nine main cells use the authors' released pairing, FP32 for the two white-box models and the official GPT-J-6B FP16 checkpoint (Hugging Face revision b71ae8bc86cac13154e03e92b5855203086b722e) for black-box scoring. Fast-DetectGPT uses 10,000 samples and Lastde++ uses 100 (window 4, epsilon multiplier 8, maximum scale 15). Sampling uses seed 0. Lastde uses the unmodified upstream default (window 3, epsilon multiplier 10, maximum scale 5), including in the GPT-4-Turbo run; Appendix D reports a separate tuned Lastde configuration for closed-source texts.

## Run again

Clone the authors' repository into this checkout as Lastde_Detector and use commit ead6939e0e9382f9ce5aa1b33b936ee6c4e0605d. Use a CUDA PyTorch environment with Transformers, Accelerate, NumPy, Matplotlib, and scikit-learn. The authors' detectors expect model directories named gpt2-xl, opt-2.7b, and gpt-j-6b under /pretrain_models (symlinks work). For Figure 1 the OPT-2.7B directory is .models/opt-2.7b in this checkout.

    python scripts/reproduce_figure1.py --precision fp32 --gpu-memory 20GiB --limit 150 --output reproduction/results/S1_full_fp32
    python scripts/run_official_subset.py --scope black --dry-run
    python scripts/run_official_subset.py --scope all

The runner preserves existing JSON, checks for 150 scores per class, and writes official_subset_all.csv when run with --scope all. To rebuild the S16 input:

    python scripts/build_writing_mixture.py Lastde_Detector/datasets/human_llm_data_for_experiment reproduction/results/S16_writing_mixture/mixture.raw_data.json

For S16, pass the output path without .raw_data.json to the authors' same three scoring scripts and use gptj_6b as the scoring and reference model, with the sampling settings above.

This follow-up leaves the full 12-model tables, all heavy baselines, and the full third-party, TOCSIN, and style-mimicking studies outside its representative coverage.
