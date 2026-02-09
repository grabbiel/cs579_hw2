#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys
from typing import Optional, Tuple

import numpy as np
import zarr

try:
    import matplotlib.pyplot as plt
except Exception:
    plt = None

try:
    from tqdm import tqdm
except Exception:
    tqdm = None


def _print_usage_examples() -> None:
    print("\nExamples:")
    print("  1) Dataset info / structure:")
    print("     python snr.py --dataset <path>.zarr --info\n")
    print("  2) Run SNR for byte 0 (no plots):")
    print("     python snr.py --dataset <path>.zarr --traces 0/0/traces --plaintext 0/0/plaintext --byte 0\n")
    print("  3) Run SNR for all 16 bytes (no plots):")
    print("     python snr.py --dataset <path>.zarr --traces 0/0/traces --plaintext 0/0/plaintext\n")
    print("  4) Run SNR for all 16 bytes + overlay plot:")
    print("     python snr.py --dataset <path>.zarr --traces 0/0/traces --plaintext 0/0/plaintext --plot --plot-out snr_overlay.png\n")
    print("  5) Run SNR for byte 7 + plots:")
    print("     python snr.py --dataset <path>.zarr --traces 0/0/traces --plaintext 0/0/plaintext --byte 7 --plot --plot-out out_dir\n")


def _open_dataset(path: str) -> "zarr.Group":
    return zarr.open(path, mode="r")


def _print_tree(ds: "zarr.Group") -> None:
    try:
        print(ds.tree())
    except Exception:
        def walk(g: "zarr.Group", prefix: str = ""):
            for k, v in g.items():
                p = f"{prefix}{k}"
                if hasattr(v, "shape"):
                    print(f"{p}  shape={v.shape} dtype={v.dtype}")
                else:
                    print(f"{p}/")
                    walk(v, prefix=f"{p}/")
        walk(ds)


def _array_info(ds: "zarr.Group", path: str) -> None:
    a = ds[path]
    shape = getattr(a, "shape", None)
    dtype = getattr(a, "dtype", None)
    chunks = getattr(a, "chunks", None)
    compressors = getattr(a, "compressors", None)
    print(f"\n[{path}]")
    print(f"  shape: {shape}")
    print(f"  dtype: {dtype}")
    print(f"  chunks: {chunks}")
    if compressors is not None:
        try:
            print(f"  compressors: {compressors}")
        except Exception:
            pass


def _ensure_matplotlib(plot: bool) -> None:
    if plot and plt is None:
        print("ERROR: matplotlib is not available but --plot was requested. Install matplotlib and retry.", file=sys.stderr)
        sys.exit(2)


def _batch_mean_m2(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    x64 = x.astype(np.float64, copy=False)
    mean = x64.mean(axis=0)
    d = x64 - mean
    m2 = (d * d).sum(axis=0)
    return mean, m2


def _merge_stats(
    n_a: int, mean_a: np.ndarray, m2_a: np.ndarray,
    n_b: int, mean_b: np.ndarray, m2_b: np.ndarray
) -> Tuple[int, np.ndarray, np.ndarray]:
    if n_a == 0:
        return n_b, mean_b, m2_b
    if n_b == 0:
        return n_a, mean_a, m2_a
    n = n_a + n_b
    delta = mean_b - mean_a
    mean = mean_a + delta * (n_b / n)
    m2 = m2_a + m2_b + (delta * delta) * (n_a * n_b / n)
    return n, mean, m2


def compute_signal_noise_snr(
    traces: "zarr.Array",
    labels: np.ndarray,
    num_classes: int,
    chunk: int,
    show_progress: bool
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if traces.ndim != 2:
        raise ValueError(f"traces must be 2D (N,S). got {traces.shape}")
    N, S = traces.shape
    if labels.ndim != 1 or labels.shape[0] != N:
        raise ValueError(f"labels must be 1D length N. labels={labels.shape} traces={traces.shape}")
    if not np.issubdtype(labels.dtype, np.integer):
        raise ValueError(f"labels must be integer dtype. got {labels.dtype}")

    n = np.zeros((num_classes,), dtype=np.int64)
    mean = np.zeros((num_classes, S), dtype=np.float64)
    m2 = np.zeros((num_classes, S), dtype=np.float64)

    it = range(0, N, chunk)
    if show_progress and tqdm is not None:
        it = tqdm(it, desc="SNR stats", unit="chunk")

    for start in it:
        end = min(start + chunk, N)
        tr = traces[start:end, :]
        lb = labels[start:end]
        for c in np.unique(lb):
            c = int(c)
            if c < 0 or c >= num_classes:
                raise ValueError(f"label {c} out of range [0,{num_classes-1}]")
            idx = np.nonzero(lb == c)[0]
            if idx.size == 0:
                continue
            x = tr[idx, :]
            mean_b, m2_b = _batch_mean_m2(x)
            n_b = int(idx.size)
            n_a = int(n[c])
            mean_a = mean[c]
            m2_a = m2[c]
            n_new, mean_new, m2_new = _merge_stats(n_a, mean_a, m2_a, n_b, mean_b, m2_b)
            n[c] = n_new
            mean[c, :] = mean_new
            m2[c, :] = m2_new

    present = n > 0
    if not np.any(present):
        raise RuntimeError("no classes present; check plaintext/byte selection")

    class_means = mean[present, :]
    signal = class_means.var(axis=0, ddof=0)

    within_var = m2[present, :] / n[present, None]
    noise = within_var.mean(axis=0)

    snr = np.zeros_like(signal)
    np.divide(signal, noise, out=snr, where=(noise > 0))
    return signal, noise, snr


def _plot_1(y: np.ndarray, out_path: str, ylabel: str, title: str) -> None:
    fig, ax = plt.subplots(figsize=(16, 4))
    ax.plot(y)
    ax.set_xlabel("Samples")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_overlay(curves: np.ndarray, out_path: str, ylabel: str, title: str) -> None:
    fig, ax = plt.subplots(figsize=(16, 5))
    for b in range(curves.shape[0]):
        ax.plot(curves[b], label=f"byte {b}", linewidth=1)
    ax.set_xlabel("Samples")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(ncol=4, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _print_arrays(tag: str, signal: np.ndarray, noise: np.ndarray, snr: np.ndarray) -> None:
    print(f"\n[{tag}]")
    print(f"  signal shape={signal.shape}  min={signal.min():.6g}  max={signal.max():.6g}  mean={signal.mean():.6g}")
    print(f"  noise  shape={noise.shape}   min={noise.min():.6g}   max={noise.max():.6g}   mean={noise.mean():.6g}")
    print(f"  snr    shape={snr.shape}     min={snr.min():.6g}     max={snr.max():.6g}     mean={snr.mean():.6g}")
    print("  signal:", np.array2string(signal, threshold=40, edgeitems=10, max_line_width=120))
    print("  noise: ", np.array2string(noise, threshold=40, edgeitems=10, max_line_width=120))
    print("  snr:   ", np.array2string(snr, threshold=40, edgeitems=10, max_line_width=120))


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(
        description="SNR leakage detection on Zarr traces using plaintext bytes (signal/noise/snr).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        add_help=True,
    )
    p.add_argument("--dataset", required=True, help="Path to .zarr dataset.")
    p.add_argument("--info", action="store_true", help="Print dataset structure and array info; does not run SNR.")
    p.add_argument("--traces", default=None, help="Zarr path to traces array (required for SNR).")
    p.add_argument("--plaintext", default=None, help="Zarr path to plaintext array (required for SNR).")
    p.add_argument("--byte", type=int, default=None, help="Plaintext byte index 0..15. If omitted, runs all 16 bytes.")
    p.add_argument("--n-traces", type=int, default=None, help="Use only the first N traces.")
    p.add_argument("--chunk", type=int, default=256, help="Chunk size for streaming computation.")
    p.add_argument("--num-classes", type=int, default=256, help="Number of plaintext classes.")
    p.add_argument("--no-progress", action="store_true", help="Disable progress bar.")
    p.add_argument("--plot", action="store_true", help="Generate plots.")
    p.add_argument("--plot-out", default="snr_plots", help="If --plot: output file (overlay) or directory (single byte).")

    args = p.parse_args(argv)

    ds = _open_dataset(args.dataset)

    if args.info:
        _print_tree(ds)
        if args.traces is not None and args.traces in ds:
            _array_info(ds, args.traces)
        if args.plaintext is not None and args.plaintext in ds:
            _array_info(ds, args.plaintext)
        _print_usage_examples()
        return 0

    if args.traces is None or args.plaintext is None:
        print("ERROR: For SNR you must provide both --traces and --plaintext.", file=sys.stderr)
        _print_usage_examples()
        return 2

    if args.traces not in ds:
        print(f"ERROR: traces path not found in dataset: {args.traces}", file=sys.stderr)
        return 2
    if args.plaintext not in ds:
        print(f"ERROR: plaintext path not found in dataset: {args.plaintext}", file=sys.stderr)
        return 2

    _ensure_matplotlib(args.plot)

    traces = ds[args.traces]
    pt = ds[args.plaintext]

    if traces.ndim != 2:
        print(f"ERROR: traces must be 2D (N,S). got {traces.shape}", file=sys.stderr)
        return 2
    if pt.ndim != 2 or pt.shape[1] != 16:
        print(f"ERROR: plaintext must be 2D (N,16). got {pt.shape}", file=sys.stderr)
        return 2
    if pt.shape[0] != traces.shape[0]:
        print(f"ERROR: plaintext N != traces N. plaintext={pt.shape[0]} traces={traces.shape[0]}", file=sys.stderr)
        return 2

    N, S = traces.shape
    N_use = N if args.n_traces is None else int(min(max(args.n_traces, 0), N))
    if N_use == 0:
        print("ERROR: n-traces resolved to 0.", file=sys.stderr)
        return 2

    traces_view = traces[:N_use, :]
    pt_view = pt[:N_use, :]

    show_progress = not args.no_progress

    if args.byte is not None:
        b = args.byte
        if b < 0 or b > 15:
            print("ERROR: --byte must be in [0,15].", file=sys.stderr)
            return 2
        labels = pt_view[:, b].astype(np.int64, copy=False)
        signal, noise, snr = compute_signal_noise_snr(
            traces=traces_view,
            labels=labels,
            num_classes=args.num_classes,
            chunk=args.chunk,
            show_progress=show_progress,
        )
        _print_arrays(f"byte {b}", signal, noise, snr)

        if args.plot:
            out = args.plot_out
            os.makedirs(out, exist_ok=True)
            _plot_1(signal, os.path.join(out, f"signal_byte{b}.png"), "Signal", f"Signal (byte {b})")
            _plot_1(noise, os.path.join(out, f"noise_byte{b}.png"), "Noise", f"Noise (byte {b})")
            _plot_1(snr, os.path.join(out, f"snr_byte{b}.png"), "SNR", f"SNR (byte {b})")
            print(f"\nWrote plots to directory: {out}")
        return 0

    curves_snr = None
    for b in range(16):
        labels = pt_view[:, b].astype(np.int64, copy=False)
        signal, noise, snr = compute_signal_noise_snr(
            traces=traces_view,
            labels=labels,
            num_classes=args.num_classes,
            chunk=args.chunk,
            show_progress=show_progress,
        )
        _print_arrays(f"byte {b}", signal, noise, snr)
        if args.plot:
            if curves_snr is None:
                curves_snr = np.zeros((16, S), dtype=np.float64)
            curves_snr[b] = snr

    if args.plot:
        out_file = args.plot_out
        parent = os.path.dirname(out_file)
        if parent:
            os.makedirs(parent, exist_ok=True)
        _plot_overlay(curves_snr, out_file, "SNR", "SNR overlay (bytes 0..15)")
        print(f"\nWrote overlay plot: {out_file}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
