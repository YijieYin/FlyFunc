"""Fix the scored cell types and the false-cover panel for one dataset.

Writes, under <data-dir>/<dataset>/:
  targets.csv  every scored type that has claims (cell_type, super_class)
  panel.csv    the panel types whose claims every prediction is also checked against
  names.csv    every cell type with the anonymised name to use for it in prompts

Run once per dataset version, after split_claims.py.

Usage:
    python build_dataset.py --dataset FAFB
"""

import argparse
import os

import pandas as pd

from common import CONNECTOME_DIR, DATASETS, anonymised_names, load_types, sample_panel


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--dataset", required=True, choices=list(DATASETS))
    p.add_argument("--connectome-dir", default=CONNECTOME_DIR)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--n-panel", type=int, default=100,
                   help="Number of cell types in the false-cover panel")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def main():
    args = parse_args()
    claims = pd.read_csv(os.path.join(args.data_dir, "claims.csv")).dropna(subset=["claim"])
    types = load_types(args.dataset, args.connectome_dir)
    targets = types[types.cell_type.isin(claims.cell_type)]
    panel = sample_panel(types, targets.cell_type, args.n_panel, seed=args.seed)

    out = os.path.join(args.data_dir, args.dataset)
    os.makedirs(out, exist_ok=True)
    targets.to_csv(os.path.join(out, "targets.csv"), index=False)
    panel.to_csv(os.path.join(out, "panel.csv"), index=False)
    anonymised_names(args.dataset, args.connectome_dir).to_csv(
        os.path.join(out, "names.csv"), index=False)
    n_panel_claims = claims.cell_type.isin(panel.cell_type).sum()
    print(f"{args.dataset}: {len(types)} scored types, {len(targets)} with claims; "
          f"panel of {len(panel)} types ({n_panel_claims} claims)")
    print(panel.super_class.value_counts().to_string())


if __name__ == "__main__":
    main()
