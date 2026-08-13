"""Computational-cost benchmark for all baselines (R2.3).

Addresses reviewer comment:
  R2.3 — "Discuss computational cost (inference time, model size,
          embedding dimensionality) of each representation."

For every baseline reported in the paper, measures:
  * n_params            -- trainable parameter count (N/A for eGeMAPS/openSMILE)
  * embedding_dim       -- feature dimensionality fed to the downstream SVM
                           (or CNN output size for MFCC+CNN)
  * preprocess_ms       -- audio load + resample + silence-trim  (identical
                           for all baselines given the same clip)
  * extract_ms          -- feature extraction only (openSMILE / model forward)
  * total_ms            -- preprocess + extract, per clip

All SSL/emotion2vec/MFCC-CNN timings are measured on the same device (GPU if
available, otherwise CPU), with a warm-up pass to hide CUDA kernel/JIT costs
and torch.cuda.synchronize() around each timed segment.  Batch size = 1
(realistic per-clip inference).  eGeMAPS is measured on CPU by design.

MUST be run on the same machine used for the paper's reported hardware to
give comparable numbers across baselines.

Writes: outputs/computational_cost.csv (one row per baseline).

Usage:
    python benchmark_inference.py                     # all baselines
    python benchmark_inference.py --baseline hubert   # one baseline
    python benchmark_inference.py --n-clips 100       # override sample size
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import common
import config

DEFAULT_N_CLIPS = 50
DEFAULT_WARMUP = 5

ALL_BASELINES = [
    "egemaps", "mfcc_cnn", "wav2vec2", "hubert",
    "emotion2vec", "xlsr_id", "mhubert147",
]


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------
def _cuda_sync(device: str) -> None:
    if device == "cuda":
        import torch
        torch.cuda.synchronize()


def _timed_load(path, sr):
    """Preprocess a clip and time it. Returns (waveform, sr, preprocess_ms)."""
    t0 = time.perf_counter()
    y, out_sr = common.preprocess(path, sr)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return y, out_sr, dt_ms


def _summarize(name: str, n_params, dim: int, pre_ms, ext_ms, device: str) -> dict:
    pre = np.asarray(pre_ms, dtype=float)
    ext = np.asarray(ext_ms, dtype=float)
    tot = pre + ext
    throughput = 1000.0 / tot.mean() if tot.mean() > 0 else float("nan")
    return {
        "baseline": name,
        "device": device,
        "n_clips": int(len(ext)),
        "n_params": n_params,
        "embedding_dim": dim,
        "preprocess_ms_mean": pre.mean(),
        "preprocess_ms_std": pre.std(ddof=1) if len(pre) > 1 else 0.0,
        "extract_ms_mean": ext.mean(),
        "extract_ms_std": ext.std(ddof=1) if len(ext) > 1 else 0.0,
        "total_ms_mean": tot.mean(),
        "total_ms_std": tot.std(ddof=1) if len(tot) > 1 else 0.0,
        "throughput_clips_per_sec": throughput,
    }


# ---------------------------------------------------------------------------
# Per-baseline benchmarks
# ---------------------------------------------------------------------------
def bench_egemaps(clips, warmup: int) -> dict:
    """openSMILE eGeMAPSv02 functionals. CPU-only by design."""
    import opensmile
    smile = opensmile.Smile(
        feature_set=opensmile.FeatureSet.eGeMAPSv02,
        feature_level=opensmile.FeatureLevel.Functionals,
    )
    dim = len(smile.feature_names)

    # Warmup
    for path in clips[:warmup]:
        y, sr, _ = _timed_load(path, config.EGEMAPS_SR)
        smile.process_signal(y, sr)

    pre_ms, ext_ms = [], []
    for path in clips[warmup:]:
        y, sr, pre = _timed_load(path, config.EGEMAPS_SR)
        t0 = time.perf_counter()
        smile.process_signal(y, sr)
        ext = (time.perf_counter() - t0) * 1000.0
        pre_ms.append(pre)
        ext_ms.append(ext)

    return _summarize("eGeMAPS", "N/A (openSMILE)", dim, pre_ms, ext_ms, "cpu")


def bench_mfcc_cnn(clips, warmup: int, device: str) -> dict:
    """MFCC(40)+delta+delta2 -> untrained MFCCNet forward. Params/inference-time
    are training-invariant; we use fresh weights so no LOSO artefact leaks in."""
    import torch
    import run_mfcc_cnn as mfcc_mod

    model = mfcc_mod.MFCCNet().to(device).eval()
    n_params = sum(p.numel() for p in model.parameters())
    rng = np.random.default_rng(config.RANDOM_STATE)

    # Warmup
    for path in clips[:warmup]:
        feats = mfcc_mod.mfcc_3ch(path)
        feats = mfcc_mod.fit_length(feats, train=False, rng=rng)
        with torch.no_grad():
            model(torch.from_numpy(feats).unsqueeze(0).to(device))
    _cuda_sync(device)

    pre_ms, ext_ms = [], []
    for path in clips[warmup:]:
        # preprocessing = audio load + trim (shared) -- measured separately
        _, _, pre = _timed_load(path, config.MFCC_SR)
        # extraction = MFCC compute + CNN forward
        t0 = time.perf_counter()
        feats = mfcc_mod.mfcc_3ch(path)  # re-runs load; we re-time this leg
        feats = mfcc_mod.fit_length(feats, train=False, rng=rng)
        x = torch.from_numpy(feats).unsqueeze(0).to(device)
        with torch.no_grad():
            model(x)
        _cuda_sync(device)
        ext = (time.perf_counter() - t0) * 1000.0
        # Note: mfcc_3ch re-does the preprocess internally, so subtract pre
        # to attribute cost cleanly.
        ext = max(ext - pre, 0.0)
        pre_ms.append(pre)
        ext_ms.append(ext)

    dim = 3          # CNN output is n_classes = 3, not an SVM feature vector
    return _summarize("MFCC+CNN", n_params, dim, pre_ms, ext_ms, device)


def bench_hf_ssl(name: str, ssl_key: str, clips, warmup: int, device: str) -> dict:
    """Timing wrapper for HuggingFace SSL models (wav2vec2/HuBERT/XLSR/mHuBERT)."""
    import torch
    from transformers import AutoFeatureExtractor
    from extract_ssl import MODELS

    model_cls, checkpoint = MODELS[ssl_key]
    extractor = AutoFeatureExtractor.from_pretrained(checkpoint)
    model = model_cls.from_pretrained(checkpoint).to(device).eval()
    n_params = sum(p.numel() for p in model.parameters())
    dim = model.config.hidden_size

    # Warmup
    for path in clips[:warmup]:
        y, _, _ = _timed_load(path, config.SSL_SR)
        inputs = extractor(y, sampling_rate=config.SSL_SR, return_tensors="pt")
        with torch.no_grad():
            model(inputs.input_values.to(device))
    _cuda_sync(device)

    pre_ms, ext_ms = [], []
    for path in clips[warmup:]:
        y, _, pre = _timed_load(path, config.SSL_SR)
        t0 = time.perf_counter()
        inputs = extractor(y, sampling_rate=config.SSL_SR, return_tensors="pt")
        with torch.no_grad():
            out = model(inputs.input_values.to(device))
            _ = out.last_hidden_state.squeeze(0).mean(dim=0)   # mean-pool (matches paper)
        _cuda_sync(device)
        ext = (time.perf_counter() - t0) * 1000.0
        pre_ms.append(pre)
        ext_ms.append(ext)

    return _summarize(name, n_params, dim, pre_ms, ext_ms, device)


def bench_emotion2vec(clips, warmup: int, device: str) -> dict:
    """emotion2vec via FunASR AutoModel (utterance-level embedding)."""
    from funasr import AutoModel

    fun = AutoModel(model=config.EMOTION2VEC_MODEL, disable_update=True)
    # Best-effort parameter count. FunASR wraps the model; the underlying
    # torch module is typically at fun.model.
    n_params = None
    try:
        import torch  # noqa: F401
        inner = getattr(fun, "model", None)
        if inner is not None and hasattr(inner, "parameters"):
            n_params = sum(p.numel() for p in inner.parameters())
    except Exception:
        pass
    n_params = n_params if n_params else "N/A (FunASR wrap)"
    dim = 768  # emotion2vec_base utterance embedding

    # Warmup
    for path in clips[:warmup]:
        y, _, _ = _timed_load(path, config.SSL_SR)
        fun.generate(y, granularity="utterance", extract_embedding=True)
    _cuda_sync(device)

    pre_ms, ext_ms = [], []
    for path in clips[warmup:]:
        y, _, pre = _timed_load(path, config.SSL_SR)
        t0 = time.perf_counter()
        fun.generate(y, granularity="utterance", extract_embedding=True)
        _cuda_sync(device)
        ext = (time.perf_counter() - t0) * 1000.0
        pre_ms.append(pre)
        ext_ms.append(ext)

    return _summarize("emotion2vec", n_params, dim, pre_ms, ext_ms, device)


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def _sample_clips(n: int) -> list[Path]:
    manifest = pd.read_csv(config.MANIFEST_CSV)
    rng = np.random.default_rng(config.RANDOM_STATE)
    idx = rng.choice(len(manifest), size=n, replace=False)
    return [config.DATASET_ROOT / manifest.iloc[i]["relpath"] for i in sorted(idx)]


def _detect_device() -> str:
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", choices=ALL_BASELINES,
                    help="Benchmark only one baseline (default: all).")
    ap.add_argument("--n-clips", type=int, default=DEFAULT_N_CLIPS,
                    help=f"Total clips to time, including warmup "
                         f"(default: {DEFAULT_N_CLIPS}).")
    ap.add_argument("--warmup", type=int, default=DEFAULT_WARMUP,
                    help=f"Warmup clips to discard (default: {DEFAULT_WARMUP}).")
    args = ap.parse_args()

    if not config.MANIFEST_CSV.is_file():
        sys.exit("[error] manifest not found - run build_manifest.py first")
    if args.n_clips <= args.warmup:
        sys.exit(f"[error] --n-clips ({args.n_clips}) must exceed --warmup ({args.warmup})")

    clips = _sample_clips(args.n_clips)
    device = _detect_device()
    n_timed = args.n_clips - args.warmup
    print(f"[bench] device={device}  clips={args.n_clips} ({args.warmup} warmup "
          f"+ {n_timed} timed)  seed={config.RANDOM_STATE}")

    targets = [args.baseline] if args.baseline else ALL_BASELINES
    results = []

    for key in targets:
        print(f"\n[{key}] ", end="", flush=True)
        try:
            if key == "egemaps":
                res = bench_egemaps(clips, args.warmup)
            elif key == "mfcc_cnn":
                res = bench_mfcc_cnn(clips, args.warmup, device)
            elif key == "emotion2vec":
                res = bench_emotion2vec(clips, args.warmup, device)
            elif key in ("wav2vec2", "hubert", "xlsr_id", "mhubert147"):
                label = {"wav2vec2": "wav2vec2-base", "hubert": "HuBERT-base",
                         "xlsr_id": "XLSR-ID", "mhubert147": "mHuBERT-147"}[key]
                res = bench_hf_ssl(label, key, clips, args.warmup, device)
            else:
                print(f"[skip] unknown baseline")
                continue
        except Exception as e:  # noqa: BLE001
            print(f"[fail] {e!r}")
            continue

        results.append(res)
        print(f"params={res['n_params']!s:>12}  dim={res['embedding_dim']:>4}  "
              f"pre={res['preprocess_ms_mean']:6.2f}ms  "
              f"ext={res['extract_ms_mean']:7.2f}±{res['extract_ms_std']:.2f}ms  "
              f"total={res['total_ms_mean']:7.2f}ms  "
              f"({res['throughput_clips_per_sec']:.1f} clip/s)")

    if not results:
        sys.exit("[error] no baselines ran to completion")

    out_df = pd.DataFrame(results)
    config.GENERAL_DIR.mkdir(parents=True, exist_ok=True)
    dest = config.GENERAL_DIR / "computational_cost.csv"
    out_df.to_csv(dest, index=False)
    print(f"\n[OK] wrote {dest}")

    # Summary table for the paper
    print(f"\n{'='*90}")
    print(f"COMPUTATIONAL COST — device={device}, {n_timed} clips per baseline")
    print(f"{'='*90}")
    print(f"{'Baseline':<14} {'Params':>14} {'Dim':>6} "
          f"{'Preprocess':>14} {'Extract':>18} {'Total':>16} {'Throughput':>14}")
    print("-" * 90)
    for r in results:
        p = r["n_params"]
        p_str = f"{p:>12,}" if isinstance(p, int) else f"{str(p):>14}"
        print(f"{r['baseline']:<14} {p_str} {r['embedding_dim']:>6d} "
              f"{r['preprocess_ms_mean']:>10.2f} ms   "
              f"{r['extract_ms_mean']:>10.2f}±{r['extract_ms_std']:.2f} ms "
              f"{r['total_ms_mean']:>10.2f} ms   "
              f"{r['throughput_clips_per_sec']:>9.1f} c/s")


if __name__ == "__main__":
    main()
