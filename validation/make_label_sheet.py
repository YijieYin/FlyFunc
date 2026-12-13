"""Make a sheet of (inferred function, claim) pairs to label by hand.

Half the pairs match a cell type's inferred function with one of its own claims;
the other half with a claim of a type from the dataset's false-cover panel, as the
scoring does. Which is which is kept in a separate key file, so it cannot sway the
labelling.

The hand labels are the reference for choosing and checking the LLM judge.

Usage, from the repo root:
    python validation/make_label_sheet.py --dataset maleCNS \
        --hypotheses ../llm_circuit_analysis/neuron_interpretation/hypotheses/hypotheses_170726.csv
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import DATASETS  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--dataset", required=True, choices=list(DATASETS),
                   help="Dataset the hypotheses were made from; sets targets and panel")
    p.add_argument("--hypotheses", required=True,
                   help="CSV of inferred functions, one or more rows per cell_type")
    p.add_argument("--column", default="inferred_computation",
                   help="Column holding the inferred function")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--n-pairs", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", default="validation")
    return p.parse_args()


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)

    hyp = pd.read_csv(args.hypotheses, usecols=lambda c: c in {"cell_type", args.column, "add_function"})
    if "add_function" in hyp:
        hyp = hyp[hyp.add_function.astype(str) == "True"]
    hyp = hyp[hyp[args.column].notna() & (hyp[args.column].str.strip() != "insufficient_info")]
    inferred = hyp.groupby("cell_type")[args.column].first()

    claims = pd.read_csv(os.path.join(args.data_dir, "claims.csv")).dropna(subset=["claim"])
    targets = pd.read_csv(os.path.join(args.data_dir, args.dataset, "targets.csv")).cell_type
    panel = pd.read_csv(os.path.join(args.data_dir, args.dataset, "panel.csv")).cell_type
    types = np.array(sorted(set(targets) & set(inferred.index)))
    panel = panel.to_numpy()
    print(f"{len(types)} target types have an inferred function")

    n_true = args.n_pairs // 2
    sampled = rng.choice(types, size=args.n_pairs, replace=len(types) < args.n_pairs)
    rows = []
    for i, target in enumerate(sampled):
        is_true = i < n_true
        if is_true:
            pool = claims[claims.cell_type == target]
        else:
            pool = claims[claims.cell_type == rng.choice(panel[panel != target])]
        claim = pool.iloc[rng.integers(len(pool))]
        rows.append({"cell_type": target, "inferred": inferred[target],
                     "claim_id": claim.claim_id, "claim_cell_type": claim.cell_type,
                     "claim": claim.claim, "is_true_match": is_true})
    pairs = pd.DataFrame(rows).sample(frac=1, random_state=args.seed).reset_index(drop=True)
    pairs.insert(0, "pair_id", range(len(pairs)))

    os.makedirs(args.out_dir, exist_ok=True)
    sheet = pairs[["pair_id", "inferred", "claim"]].assign(covered="", note="")
    sheet.to_csv(os.path.join(args.out_dir, "label_sheet.csv"), index=False)
    pairs.drop(columns=["inferred", "claim"]).to_csv(
        os.path.join(args.out_dir, "label_key.csv"), index=False)
    print(f"Wrote {len(pairs)} pairs to {args.out_dir}/label_sheet.csv (key in label_key.csv)")


if __name__ == "__main__":
    main()
