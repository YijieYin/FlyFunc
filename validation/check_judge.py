"""Check the LLM judge against the hand labels in validation/label_sheet.csv.

Judges each (inferred, claim) pair with score.py's judge, writes
validation/judge_labels.csv and prints the agreement with the hand labels.

Usage, from the repo root:
    sbatch run_with_llama.sh validation/check_judge.py
"""

import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
from openai import OpenAI

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from score import judge  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--sheet", default="validation/label_sheet.csv")
    p.add_argument("--out", default="validation/judge_labels.csv")
    p.add_argument("--base-url", default="http://localhost:8080/v1")
    p.add_argument("--model", default="local")
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()

    sheet = pd.read_csv(args.sheet)
    client = OpenAI(base_url=args.base_url, api_key=os.environ.get("OPENAI_API_KEY", "none"))
    with ThreadPoolExecutor(args.workers) as pool:
        sheet["judge"] = list(pool.map(lambda r: int(judge(client, args.model, r.inferred, r.claim)),
                                       sheet.itertuples()))
    sheet[["pair_id", "covered", "judge"]].to_csv(args.out, index=False)

    d = sheet.dropna(subset=["covered"])
    hand, llm = d.covered.astype(int), d.judge
    agree = (hand == llm).mean()
    chance = hand.mean() * llm.mean() + (1 - hand.mean()) * (1 - llm.mean())
    print(pd.crosstab(hand.rename("hand"), llm.rename("judge"), margins=True))
    print(f"agreement {agree:.2f}, Cohen's kappa {(agree - chance) / (1 - chance):.2f} (n={len(d)})")


if __name__ == "__main__":
    main()
