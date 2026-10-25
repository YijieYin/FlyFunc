# FlyFunc

A benchmark for inferring what a neuron type does from the connectome.

For each labelled cell type, a method sees the connectome (with anonymised cell-type
names) and the known functions of every *other* labelled type, and writes a statement
of the type's function. That statement is compared with the type's known function
from experiments and the literature.

## Scoring

Known functions are split into single claims. An LLM judge decides, for each claim,
whether the prediction covers it.

A prediction may describe several roles, for example in different contexts. A claim is
**covered** if at least one part of the prediction states the same function as the
claim, at least as specifically. For the claim "this neuron responds to looming
stimuli":

- covered: "in context A, it detects looming objects and drives escape"
- not covered: "it responds to visual motion" (less specific than the claim)
- not covered: "it detects small moving objects" (a different function)

Each prediction is checked against its own type's claims and against the claims of a
fixed **panel** of other types. The panel is sampled once per dataset, with types
taken from each super class in proportion to the number of scored types in it.

- **Recall**: share of the type's own claims that are covered.
- **False-cover rate**: share of the panel's claims that are covered (the type's own
  claims left out, if it is in the panel).
- **Score** = recall − false-cover rate. 1 is best. A vague prediction, or a long list
  of guesses, covers panel claims too, and scores near 0 or below.

The false-cover rate within the type's own super class is also reported.

## Data

Labels come from a curated table of known functions and from functions extracted
automatically from the literature. A statement naming another labelled type is
dropped, because for that other type it would describe the answer in the input.

Scored types per dataset: typed neurons only, excluding sensory types, which are
inputs to the system. FAFB also excludes ascending types (inputs to the brain), and
BANC excludes glia.

## Submitting predictions

A CSV with one row per cell type: `cell_type` (real name) and `prediction` (text; the
column name can be changed with `--column`). Types without a prediction, or with the
prediction `insufficient_info`, score 0.

    mkdir -p logs
    sbatch run_with_llama.sh score.py --dataset maleCNS --predictions preds.csv --out-dir results/mine

Results land in the output folder: `summary.json` (overall scores), `per_type.csv`, and
`judgments.jsonl` (every judge decision; an interrupted run resumes from it).

`run_with_llama.sh` serves the judge model on a GPU node with llama-server; see
[docs/llama_server.md](docs/llama_server.md). `score.py` works with any
OpenAI-compatible endpoint (`--base-url`, `--model`).

## Building the benchmark data

1. Split all statements into claims:

       sbatch run_with_llama.sh split_claims.py                # writes data/claims.csv

2. Fix the scored types and panel for each dataset:

       python build_dataset.py --dataset FAFB                  # writes data/FAFB/

3. Make a sheet of 200 pairs to label by hand, used to check the judge:

       python make_label_sheet.py --dataset maleCNS \
           --hypotheses ../llm_circuit_analysis/neuron_interpretation/hypotheses_170726.csv

   In `validation/label_sheet.csv`, fill `covered` with 1 or 0 by the rule under
   Scoring, or leave it blank if unsure. `label_key.csv` records which pairs are true
   matches; do not look at it while labelling.
