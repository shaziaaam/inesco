"""SSL embeddings with configurable layer aggregation (R1.4).

Addresses reviewer comment:
  R1.4 — "Is the SSL embedding taken only from the final transformer layer?
          Have you tried averaging the last few layers (e.g., 4)?"

Extracts multiple layer-aggregation variants in a SINGLE forward pass per clip
(much cheaper than re-running the model per config).  For each SSL model, we
produce four feature tables:

  last1     -- final transformer layer only (== original extract_ssl.py output)
  last4     -- mean of last 4 transformer layers
  last8     -- mean of last 8 transformer layers
  meanall   -- mean of all transformer layers

Models covered (emotion2vec excluded — it exposes only a task-specific
utterance-level embedding via FunASR, not raw layer hidden states):

  wav2vec2  (12 transformer layers)
  hubert    (12 transformer layers)
  xlsr_id   (24 transformer layers, xlsr-53 large, Indonesian ASR-finetuned)

Same preprocessing (16 kHz mono + silence trim) and mean-pool over time as the
original SSL extractor.  Feature extractor's do_normalize handles waveform
normalization internally.

Outputs (per model, 4 CSVs total):
  outputs/features_{model}_last1.csv
  outputs/features_{model}_last4.csv
  outputs/features_{model}_last8.csv
  outputs/features_{model}_meanall.csv

Note: last1 output should be numerically identical to the original
outputs/features_{model}.csv — treat this as a regression check.

Usage:
    python extract_ssl_layers.py --model wav2vec2          # all 4 configs
    python extract_ssl_layers.py --model xlsr_id --config last4   # one config
"""
import argparse
import sys
import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoFeatureExtractor, HubertModel, Wav2Vec2Model

import common
import config

MODELS = {
    "wav2vec2":   (Wav2Vec2Model, config.WAV2VEC2_MODEL),
    "hubert":     (HubertModel,   config.HUBERT_MODEL),
    "xlsr_id":    (Wav2Vec2Model, config.XLSR_ID_MODEL),
    "mhubert147": (HubertModel,   config.MHUBERT_147_MODEL),
}

# Layer-aggregation strategies. Each returns a mean-over-layers tensor
# [1, T, D] given the full transformer hidden_states tuple.
#
# HuggingFace convention: output.hidden_states is a tuple of length
# (num_transformer_layers + 1). Element 0 is the CNN feature-extractor output
# (before the transformer); elements 1..N are the per-layer transformer
# outputs. We aggregate over elements 1: (transformer layers only).
LAYER_CONFIGS = {
    "last1":   lambda hs: hs[-1],
    "last4":   lambda hs: torch.stack(hs[-4:],  dim=0).mean(dim=0),
    "last8":   lambda hs: torch.stack(hs[-8:],  dim=0).mean(dim=0),
    "meanall": lambda hs: torch.stack(hs[1:],   dim=0).mean(dim=0),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=MODELS, required=True)
    ap.add_argument("--config", choices=LAYER_CONFIGS, default=None,
                    help="Extract only this layer config (default: all 4).")
    args = ap.parse_args()

    if not config.MANIFEST_CSV.is_file():
        sys.exit("[error] manifest not found - run build_manifest.py first")

    model_cls, checkpoint = MODELS[args.model]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    extractor = AutoFeatureExtractor.from_pretrained(checkpoint)
    model = model_cls.from_pretrained(checkpoint).to(device).eval()

    n_transformer_layers = model.config.num_hidden_layers
    print(f"[{args.model}] {checkpoint} on {device}")
    print(f"[{args.model}] transformer layers: {n_transformer_layers} | "
          f"do_normalize={getattr(extractor, 'do_normalize', '?')}")

    active_configs = [args.config] if args.config else list(LAYER_CONFIGS)
    print(f"[{args.model}] extracting configs: {active_configs}")

    # Sanity-check: last8 doesn't apply if the model has fewer than 8 layers.
    for cfg in active_configs:
        if cfg == "last8" and n_transformer_layers < 8:
            sys.exit(f"[error] {args.model} has {n_transformer_layers} layers, "
                     f"cannot compute last8")

    manifest = pd.read_csv(config.MANIFEST_CSV)
    # Per-config: list of embeddings (or None on failure) and failure log.
    per_cfg_rows = {cfg: [] for cfg in active_configs}
    failures = []
    t0 = time.time()

    for i, row in enumerate(manifest.itertuples(index=False), start=1):
        try:
            y, _ = common.preprocess(config.DATASET_ROOT / row.relpath, config.SSL_SR)
            if y.size == 0:
                raise ValueError("empty signal after trim")
            inputs = extractor(y, sampling_rate=config.SSL_SR, return_tensors="pt")
            with torch.no_grad():
                out = model(inputs.input_values.to(device),
                            output_hidden_states=True)
            hs = out.hidden_states  # tuple length = num_layers + 1
            for cfg in active_configs:
                agg = LAYER_CONFIGS[cfg](hs)                # [1, T, D]
                emb = agg.squeeze(0).mean(dim=0).cpu().numpy()   # [D]
                per_cfg_rows[cfg].append(emb)
        except Exception as e:  # noqa: BLE001
            failures.append((row.filename, repr(e)))
            for cfg in active_configs:
                per_cfg_rows[cfg].append(None)

        if i % 200 == 0 or i == len(manifest):
            print(f"  {i:>4}/{len(manifest)}  ({i / (time.time() - t0):4.1f} clips/s)")

    # --- Write one CSV per config -------------------------------------------
    for cfg in active_configs:
        rows = per_cfg_rows[cfg]
        first = next((r for r in rows if r is not None), None)
        if first is None:
            print(f"[warn] {cfg}: no successful clips, skipping write")
            continue
        dim = len(first)
        cols = [f"feat_{k}" for k in range(1, dim + 1)]
        mat = np.array([r if r is not None else np.full(dim, np.nan) for r in rows])
        out_df = pd.concat([manifest.reset_index(drop=True),
                            pd.DataFrame(mat, columns=cols)], axis=1)
        bad = out_df[cols].isna().all(axis=1)
        if bad.any():
            print(f"[warn] {cfg}: dropping {int(bad.sum())} failed clip(s)")
            out_df = out_df[~bad].reset_index(drop=True)

        dest = config.features_csv(f"{args.model}_{cfg}")
        out_df.to_csv(dest, index=False)
        print(f"[ok] {cfg}: wrote {dest}  shape={out_df.shape}  (dim={dim})")

    for fn, err in failures[:10]:
        print(f"     [fail] {fn}: {err}")


if __name__ == "__main__":
    main()
