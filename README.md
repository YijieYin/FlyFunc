# FlyFunc

A benchmark for inferring the function of fruit-fly cell types from the connectome.

## Why

Good circuit analysis should reproduce what the literature already knows about a
neuron, and predict what it will find next. FlyFunc therefore scores inferences
against neuron functions reported in the literature. (This also nudges research
towards results in the style of existing work.)
[One approach](https://github.com/YijieYin/llm_circuit_analysis) combines the
connectome with the literature on some of the neurons, but any method is welcome.

The literature usually describes a neuron in only a few contexts (sensory, behavioural,
internal state), so it is a partial account of what the neuron does. An inference need
not match it exactly; instead we ask whether the inference **contains** what is known.
To stop very general statements from passing (e.g. "integrates sensory information
from multiple modalities to direct behaviour"), an inference is penalised when it also
contains the known functions of *other* cell types.

## Scoring

Known functions are split into single claims. For example, the literature may state 
"DNp03 integrates looming visual input to compute and initiate evasive flight saccades, 
serving a collision avoidance function", which becomes:

- this neuron responds to looming visual input
- this neuron computes and initiates evasive flight saccades
- this neuron takes part in collision avoidance behaviour

An LLM judge decides whether the inference (one per cell type) **covers** each claim: 
at least one part of the inference (e.g. its role in one context) states the claim's 
function, at least as specifically. For the claim "responds to looming stimuli", an 
inference such as "in context A, it detects looming objects and drives escape" covers 
it; "responds to visual motion" (less specific) and "detects small moving objects" 
(different) do not.

Each inference for cell type X is checked against X's own claims and against the claims
of a fixed **panel** of 100 other types, sampled from each super class in proportion to
its number of cell types.

- **Recall**: share of X's claims covered.
- **False-cover rate**: share of the panel's claims covered (X's own excluded).
- **Score** = recall − false-cover rate, from −1 to 1.

The best possible score is often just below 1, because related types share functions. The
false-cover rate within X's own super class is reported too.

## Rules

- When inferring X, the known function of X must not be in the input. The known
  functions of all other types may be used.
- To limit what an LLM remembers from training (e.g. what Kenyon cells do), cell types
  are anonymised: use the names in `data/<dataset>/names.csv` in prompts.

Descriptions of neural function that mention other neuron type names (e.g. `X contributes to a function in Y`) are dropped, to prevent leakage of Y's function into the prompt.
Scored types exclude sensory types (inputs to the system); FAFB also excludes ascending types, and BANC glia.

## Submitting

Make a CSV with one row per cell type: `cell_type` (real name) and `prediction`. Missing
types, and the prediction `insufficient_info`, score 0. Then:

    mkdir -p logs
    sbatch run_with_llama.sh score.py --dataset maleCNS --predictions preds.csv --out-dir results/mine

This writes `summary.json` (overall scores), `per_type.csv` and `judgments.jsonl` (every
judge decision; an interrupted run resumes from it). `run_with_llama.sh` serves the
judge on a GPU node ([setup](docs/llama_server.md)); `score.py` also accepts any
OpenAI-compatible endpoint via `--base-url` and `--model`.

## Building the data

    sbatch run_with_llama.sh split_claims.py          # statements -> data/claims.csv
    python build_dataset.py --dataset FAFB            # targets, panel, names -> data/FAFB/
    python make_label_sheet.py --dataset maleCNS \
        --hypotheses ../llm_circuit_analysis/neuron_interpretation/hypotheses_170726.csv

The last step makes 100 (inference, claim) pairs for checking the judge by hand. In
`validation/label_sheet.csv`, set `covered` to 1 or 0 by the rule above (blank if
unsure); don't look at `label_key.csv` until done.
