"""Shared helpers: loading the function statements, and calling an LLM.

The LLM is reached through any OpenAI-compatible endpoint (llama-server, vLLM,
OpenAI), so the benchmark does not depend on how the model is served.
"""

import json
import os
import re
import time

import numpy as np
import pandas as pd

KNOWN_CSV = "~/known_types_snapshots/known_types_180726.csv"
LIT_CSV = "~/llm_circuit_analysis/function_extraction_from_papers/extraction_results/cell_function_summaries_200626.csv"
CONNECTOME_DIR = "~/interpret_connectome/data"

# Per dataset: neuron metadata file, its super-class column, and the super classes
# whose types are not scored. Sensory neurons (and, in the brain-only FAFB, ascending
# neurons) are inputs to the system, so their function cannot be derived from it.
DATASETS = {
    "FAFB": ("fafb_all_neuron/fafb_all_neuron_meta.csv", "super_class", "sensory|ascending"),
    "maleCNS": ("maleCNS/mcns_all_neuron_meta.csv", "superclass", "sensory"),
    "BANC": ("BANC/banc_meta_all_neuron.csv", "super_class", "sensory|glia"),
}

# (source label, name column, text column) for each statement table
SOURCES = [
    ("known", "cell_type", "known_function"),
    ("lit", "canonical_ct", "function_summary"),
]


def load_statements(known_csv=KNOWN_CSV, lit_csv=LIT_CSV):
    """Return one row per function statement: statement_id, cell_type, source, statement.

    A statement that names another labelled cell type is dropped, because when
    that other type is the one being predicted, the statement would describe the
    answer in the input. Labelled types are those in either table; names are
    matched whole, so 'DA1' does not match inside 'DA1_lPN'.
    """
    tables = [pd.read_csv(os.path.expanduser(p)) for p in (known_csv, lit_csv)]

    names = set()
    for df, (_, name_col, _) in zip(tables, SOURCES):
        names |= set(df[name_col].dropna())
    names = sorted({n.strip() for n in names
                    if isinstance(n, str) and n.strip() and not n.strip().isdigit()},
                   key=len, reverse=True)
    pattern = re.compile(
        r'(?<![A-Za-z0-9_])(' + '|'.join(re.escape(n) for n in names) + r')(?![A-Za-z0-9_])'
    )

    rows = []
    for df, (source, name_col, text_col) in zip(tables, SOURCES):
        n_dropped = 0
        for i, (cell_type, text) in enumerate(zip(df[name_col], df[text_col])):
            if not isinstance(cell_type, str) or not isinstance(text, str) or not text.strip():
                continue
            if any(m != cell_type.strip() for m in pattern.findall(text)):
                n_dropped += 1
                continue
            rows.append({"statement_id": f"{source}_{i}", "cell_type": cell_type.strip(),
                         "source": source, "statement": text.strip()})
        print(f"{source}: dropped {n_dropped} statements that name another labelled type")
    return pd.DataFrame(rows)


def load_types(dataset, connectome_dir=CONNECTOME_DIR):
    """Return the scored cell types of a dataset: cell_type, super_class.

    Untyped neurons (cell_type is a numeric id) and the excluded super classes in
    DATASETS are left out. A type spread over several super classes takes its
    most common one.
    """
    path, class_col, excluded = DATASETS[dataset]
    meta = pd.read_csv(os.path.join(os.path.expanduser(connectome_dir), path),
                       usecols=["cell_type", class_col], low_memory=False)
    meta = meta.rename(columns={class_col: "super_class"}).dropna(subset=["cell_type"])
    meta["cell_type"] = meta.cell_type.astype(str)
    meta["super_class"] = meta.super_class.fillna("")
    meta = meta[~meta.cell_type.str.isdigit()]
    types = (meta.groupby("cell_type").super_class
             .agg(lambda s: s.value_counts().index[0]).reset_index())
    return types[~types.super_class.str.contains(excluded)].reset_index(drop=True)


def anonymised_names(dataset, connectome_dir=CONNECTOME_DIR):
    """Return every cell type of a dataset with its anonymised name (cell_type_<i>).

    Types are numbered in order of first appearance in the metadata file, the same
    scheme as --dummy-names in llm_circuit_analysis/neuron_interpretation.
    """
    path = DATASETS[dataset][0]
    meta = pd.read_csv(os.path.join(os.path.expanduser(connectome_dir), path),
                       usecols=["cell_type"], low_memory=False)
    types = meta.cell_type.unique()
    return pd.DataFrame({"cell_type": types,
                         "anonymised_name": [f"cell_type_{i}" for i in range(len(types))]})


def sample_panel(types, labelled, n_types, seed=0):
    """Sample the false-cover panel: n_types labelled types, split across super
    classes in proportion to how many scored types each super class has.

    types: all scored types (cell_type, super_class); labelled: the cell types
    that have claims. A super class with too few labelled types gives all it has,
    and its remaining places go to the others, still in proportion.
    """
    rng = np.random.default_rng(seed)
    share = types.super_class.value_counts()
    candidates = types[types.cell_type.isin(labelled)]
    available = candidates.super_class.value_counts()
    # Hand out places one at a time, each to the super class furthest below its
    # share (D'Hondt allocation), skipping those with no labelled types left.
    n_places = dict.fromkeys(share.index, 0)
    for _ in range(min(n_types, len(candidates))):
        open_classes = [c for c in share.index if n_places[c] < available.get(c, 0)]
        n_places[max(open_classes, key=lambda c: share[c] / (n_places[c] + 1))] += 1
    picked = []
    for super_class, n in n_places.items():
        pool = candidates[candidates.super_class == super_class]
        picked.append(pool.iloc[rng.choice(len(pool), size=n, replace=False)])
    return pd.concat(picked).sort_values("cell_type").reset_index(drop=True)


def call_json(client, model, system_prompt, user_prompt, seed=0, temperature=0.0,
              max_tokens=2048, retries=3):
    """Ask for a JSON object and return it parsed. Retries on unparsable output."""
    last_error = None
    for attempt in range(retries):
        text = ""
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "system", "content": system_prompt},
                          {"role": "user", "content": user_prompt}],
                temperature=temperature,
                seed=seed + attempt,
                max_tokens=max_tokens,
                response_format={"type": "json_object"},
            )
            message = response.choices[0].message
            # Some servers put the answer in a separate reasoning field instead.
            text = message.content or (message.model_extra or {}).get("reasoning_content") or ""
            text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
            # Take the outermost {...}, ignoring any text or code fences around it.
            match = re.search(r"\{.*\}", text, flags=re.DOTALL)
            return json.loads(match.group(0) if match else text)
        except Exception as e:  # parse errors and transient server errors alike
            last_error = f"{e}; reply began: {text[:200]!r}"
            time.sleep(2)
    raise RuntimeError(f"no valid JSON after {retries} attempts: {last_error}")
