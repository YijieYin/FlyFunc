"""Score predicted neuron functions against the known claims.

For each target cell type, an LLM judge decides whether the prediction covers each
claim: the type's own claims and those of the false-cover panel (other types). Each
(prediction, claim) pair is judged on its own, so the judge cannot tell which claims
are the type's own, and a verdict does not depend on the other claims.

Per type:
  recall              share of its own claims covered
  false_cover         share of panel claims covered (panel types other than itself)
  false_cover_same    the same, over panel types in its own super class
  score               recall - false_cover

A type with no prediction, or the prediction "insufficient_info", covers nothing.
Judgments are saved as they arrive, so an interrupted run resumes where it stopped.

Usage:
    python score.py --dataset FAFB --predictions my_predictions.csv --out-dir results/my_method
"""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
from openai import OpenAI
from tqdm import tqdm

from common import DATASETS

SYSTEM_PROMPT = """You compare a predicted description of a Drosophila neuron type's function with one claim about neuron function.

The prediction may describe several roles, for example different roles in different contexts. The claim is covered if at least one part of the prediction states the same function as the claim, at least as specifically. For example, for the claim "this neuron responds to looming stimuli":
- covered: "in context A, it detects looming objects and drives escape"
- not covered: "it responds to visual motion" (less specific than the claim)
- not covered: "it detects small moving objects" (a different function)

Judge on function only. Cell-type names in the prediction are anonymised and carry no meaning.

Answer with one word: yes if the claim is covered, no if not."""

USER_TEMPLATE = """Prediction:
{prediction}

Claim:
{claim}"""


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--dataset", required=True, choices=list(DATASETS))
    p.add_argument("--predictions", required=True,
                   help="CSV with one row per cell type: cell_type and the prediction column")
    p.add_argument("--column", default="prediction",
                   help="Column of --predictions holding the predicted function")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--base-url", default="http://localhost:8080/v1",
                   help="OpenAI-compatible endpoint of the judge")
    p.add_argument("--model", default="local",
                   help="Judge model name sent to the endpoint (llama-server ignores it)")
    p.add_argument("--workers", type=int, default=8,
                   help="Requests in flight at once; match the server's parallel slots")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def judge(client, model, prediction, claim, seed=0, retries=3):
    """Return whether the prediction covers the claim."""
    for attempt in range(retries):
        response = client.chat.completions.create(
            model=model, temperature=0.0, seed=seed + attempt, max_tokens=4,
            messages=[{"role": "system", "content": SYSTEM_PROMPT},
                      {"role": "user", "content": USER_TEMPLATE.format(prediction=prediction,
                                                                       claim=claim)}])
        answer = (response.choices[0].message.content or "").strip().lower()
        if answer.startswith(("yes", "no")):
            return answer.startswith("yes")
    raise RuntimeError(f"no yes/no answer after {retries} attempts: {answer!r}")


def load_predictions(path, column):
    pred = pd.read_csv(path, usecols=["cell_type", column])
    duplicated = pred.cell_type[pred.cell_type.duplicated()].unique()
    if len(duplicated):
        raise SystemExit(f"{len(duplicated)} cell types have more than one prediction "
                         f"(e.g. {list(duplicated[:5])}); keep one row per type.")
    pred = pred[pred[column].notna()]
    pred = pred[~pred[column].astype(str).str.strip().isin(["", "insufficient_info"])]
    return dict(zip(pred.cell_type, pred[column].astype(str)))


def main():
    args = parse_args()
    data = os.path.join(args.data_dir, args.dataset)
    targets = pd.read_csv(os.path.join(data, "targets.csv"))
    panel = pd.read_csv(os.path.join(data, "panel.csv"))
    claims = pd.read_csv(os.path.join(args.data_dir, "claims.csv")).dropna(subset=["claim"])
    claims = claims[claims.cell_type.isin(targets.cell_type)]
    super_class = dict(zip(targets.cell_type, targets.super_class))
    panel_claims = claims[claims.cell_type.isin(panel.cell_type)]
    predictions = load_predictions(args.predictions, args.column)
    print(f"{len(targets)} target types, "
          f"{sum(t in predictions for t in targets.cell_type)} with a prediction")

    os.makedirs(args.out_dir, exist_ok=True)
    judgments_path = os.path.join(args.out_dir, "judgments.jsonl")
    done = set()
    if os.path.exists(judgments_path):
        with open(judgments_path) as fh:
            done = {(j["cell_type"], j["claim_id"]) for j in map(json.loads, fh)}

    # One request per (target, claim) pair not yet judged.
    jobs = []
    for target in targets.cell_type:
        if target not in predictions:
            continue
        todo = pd.concat([claims[claims.cell_type == target],
                          panel_claims[panel_claims.cell_type != target]])
        jobs += [(target, cid, ct, claim) for cid, ct, claim
                 in zip(todo.claim_id, todo.cell_type, todo.claim) if (target, cid) not in done]
    print(f"{len(done)} judgments already made, {len(jobs)} to make")

    client = OpenAI(base_url=args.base_url, api_key=os.environ.get("OPENAI_API_KEY", "none"))

    def run(target, cid, claim_cell_type, claim):
        return {"cell_type": target, "prediction": predictions[target], "claim_id": cid,
                "claim_cell_type": claim_cell_type, "claim": claim,
                "covered": judge(client, args.model, predictions[target], claim, args.seed)}

    with ThreadPoolExecutor(args.workers) as pool, open(judgments_path, "a", buffering=1) as fh:
        futures = [pool.submit(run, *job) for job in jobs]
        for future in tqdm(as_completed(futures), total=len(futures), mininterval=30):
            try:
                fh.write(json.dumps(future.result()) + "\n")
            except Exception as e:
                print(f"  failed: {e}")

    # ---- Scores ----
    with open(judgments_path) as fh:
        covered = {(j["cell_type"], j["claim_id"]): j["covered"] for j in map(json.loads, fh)}

    rows = []
    for target in targets.cell_type:
        own = claims.claim_id[claims.cell_type == target]
        others = panel_claims[panel_claims.cell_type != target]
        same = others[others.cell_type.map(super_class) == super_class[target]]

        def rate(ids):
            # Missing judgments (no prediction, or a failed request) count as not covered.
            return float(np.mean([covered.get((target, c), False) for c in ids])) if len(ids) else np.nan

        recall, false_cover = rate(own), rate(others.claim_id)
        rows.append({"cell_type": target, "super_class": super_class[target],
                     "recall": recall, "false_cover": false_cover,
                     "false_cover_same": rate(same.claim_id),
                     "score": recall - false_cover,
                     "prediction": predictions.get(target, "")})
    per_type = pd.DataFrame(rows)
    per_type.to_csv(os.path.join(args.out_dir, "per_type.csv"), index=False)

    n_missing = sum((t, c) not in covered
                    for t in predictions if t in super_class
                    for c in list(claims.claim_id[claims.cell_type == t]) +
                    list(panel_claims.claim_id[panel_claims.cell_type != t]))
    summary = {
        "dataset": args.dataset, "predictions": args.predictions, "column": args.column,
        "judge_model": args.model, "seed": args.seed,
        "n_targets": len(per_type), "n_predicted": int((per_type.prediction != "").sum()),
        "n_missing_judgments": int(n_missing),
        "score": per_type.score.mean(), "recall": per_type.recall.mean(),
        "false_cover": per_type.false_cover.mean(),
        "false_cover_same": per_type.false_cover_same.mean(),
    }
    with open(os.path.join(args.out_dir, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
