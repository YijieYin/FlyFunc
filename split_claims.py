"""Split every function statement into single claims.

Writes one row per claim: claim_id, statement_id, cell_type, source, claim.
Results are appended as each statement finishes, and statements already in the
output are skipped, so an interrupted run can simply be started again.

Usage:
    python split_claims.py --base-url http://localhost:8080/v1 --out data/claims.csv
"""

import argparse
import os
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
from openai import OpenAI
from tqdm import tqdm

from common import KNOWN_CSV, LIT_CSV, call_json, load_statements

SYSTEM_PROMPT = """You split a description of a Drosophila neuron type's function into single claims.

Rules:
- One claim states one thing: what the neuron responds to, what it does to other neurons or to
  behaviour, or which behaviour or state it takes part in.
- Each claim must stand alone. Refer to the neuron as "this neuron".
- Keep the wording and the level of detail of the description. Do not add, generalise or infer.
- Leave out statements only about anatomy, morphology, neurotransmitter, gene expression or
  developmental origin, and mentions of papers or methods.
- If nothing about function remains, return an empty list.

Return exactly one JSON object: {"claims": ["...", "..."]}"""

USER_TEMPLATE = """Cell type: {cell_type}
Description: {statement}"""


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--known-csv", default=KNOWN_CSV)
    p.add_argument("--lit-csv", default=LIT_CSV)
    p.add_argument("--base-url", default="http://localhost:8080/v1",
                   help="OpenAI-compatible endpoint")
    p.add_argument("--model", default="local",
                   help="Model name sent to the endpoint (llama-server ignores it)")
    p.add_argument("--out", default="data/claims.csv")
    p.add_argument("--workers", type=int, default=4,
                   help="Requests in flight at once; match the server's parallel slots")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=None,
                   help="Only process the first N statements (for a quick test)")
    return p.parse_args()


def main():
    args = parse_args()
    statements = load_statements(args.known_csv, args.lit_csv)
    if args.limit:
        statements = statements.head(args.limit)

    done = set()
    if os.path.exists(args.out):
        done = set(pd.read_csv(args.out).statement_id)
    todo = statements[~statements.statement_id.isin(done)]
    print(f"{len(statements)} statements, {len(done)} already split, {len(todo)} to do")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    client = OpenAI(base_url=args.base_url, api_key=os.environ.get("OPENAI_API_KEY", "none"))

    def split(row):
        result = call_json(client, args.model, SYSTEM_PROMPT,
                           USER_TEMPLATE.format(cell_type=row.cell_type, statement=row.statement),
                           seed=args.seed)
        claims = [c.strip() for c in result.get("claims", []) if isinstance(c, str) and c.strip()]
        return row, claims

    write_header = not os.path.exists(args.out)
    with ThreadPoolExecutor(args.workers) as pool, open(args.out, "a") as fh:
        futures = [pool.submit(split, row) for row in todo.itertuples()]
        for future in tqdm(as_completed(futures), total=len(futures)):
            try:
                row, claims = future.result()
            except Exception as e:
                print(f"  failed: {e}")
                continue
            # A statement with no functional claim is still recorded (empty claim),
            # so it is not retried on resume.
            out = pd.DataFrame({
                "claim_id": [f"{row.statement_id}_{j}" for j in range(len(claims))] or [""],
                "statement_id": row.statement_id, "cell_type": row.cell_type,
                "source": row.source, "claim": claims or [""],
            })
            out.to_csv(fh, header=write_header, index=False)
            write_header = False
            fh.flush()


if __name__ == "__main__":
    main()
