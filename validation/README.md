# Checking the judge

1. `python validation/make_label_sheet.py --dataset maleCNS --hypotheses <csv>` makes
   100 (inference, claim) pairs: half with the type's own claims, half with panel claims.
2. In `label_sheet.csv`, set `covered` to 1 or 0 by the rule in `score.py`'s prompt
   (blank if unsure); don't look at `label_key.csv` until done.
3. `sbatch run_with_llama.sh validation/check_judge.py` judges the pairs and prints the
   agreement with the hand labels.

`judge_labels.csv` holds the judge's verdicts on the same pairs (Qwen3-30B-A3B-Instruct-2507,
the prompt in `score.py`): it agrees with the hand labels on 82 of 99 pairs (Cohen's kappa
0.52), and is more lenient (covers 44% of own and 18% of panel claims; by hand 31% and 10%).
