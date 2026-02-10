#!/usr/bin/env python3
from __future__ import annotations

import os
import platform
import sys
import time
from typing import Tuple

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


DATASET_PATH = "benchmark_medium_sw_aes128_compressed.zarr"
TRACES_ZARR_PATH = "0/0/traces"
PLAINTEXT_ZARR_PATH = "0/0/plaintext"
KEY_ZARR_PATH = "0/0/key"

OUT_DIR = "cpa_out"
N_TRACES = None
CHUNK = 500
BYTE_RANGE = range(16)


SBOX = np.array([
    0x63,0x7c,0x77,0x7b,0xf2,0x6b,0x6f,0xc5,0x30,0x01,0x67,0x2b,0xfe,0xd7,0xab,0x76,
    0xca,0x82,0xc9,0x7d,0xfa,0x59,0x47,0xf0,0xad,0xd4,0xa2,0xaf,0x9c,0xa4,0x72,0xc0,
    0xb7,0xfd,0x93,0x26,0x36,0x3f,0xf7,0xcc,0x34,0xa5,0xe5,0xf1,0x71,0xd8,0x31,0x15,
    0x04,0xc7,0x23,0xc3,0x18,0x96,0x05,0x9a,0x07,0x12,0x80,0xe2,0xeb,0x27,0xb2,0x75,
    0x09,0x83,0x2c,0x1a,0x1b,0x6e,0x5a,0xa0,0x52,0x3b,0xd6,0xb3,0x29,0xe3,0x2f,0x84,
    0x53,0xd1,0x00,0xed,0x20,0xfc,0xb1,0x5b,0x6a,0xcb,0xbe,0x39,0x4a,0x4c,0x58,0xcf,
    0xd0,0xef,0xaa,0xfb,0x43,0x4d,0x33,0x85,0x45,0xf9,0x02,0x7f,0x50,0x3c,0x9f,0xa8,
    0x51,0xa3,0x40,0x8f,0x92,0x9d,0x38,0xf5,0xbc,0xb6,0xda,0x21,0x10,0xff,0xf3,0xd2,
    0xcd,0x0c,0x13,0xec,0x5f,0x97,0x44,0x17,0xc4,0xa7,0x7e,0x3d,0x64,0x5d,0x19,0x73,
    0x60,0x81,0x4f,0xdc,0x22,0x2a,0x90,0x88,0x46,0xee,0xb8,0x14,0xde,0x5e,0x0b,0xdb,
    0xe0,0x32,0x3a,0x0a,0x49,0x06,0x24,0x5c,0xc2,0xd3,0xac,0x62,0x91,0x95,0xe4,0x79,
    0xe7,0xc8,0x37,0x6d,0x8d,0xd5,0x4e,0xa9,0x6c,0x56,0xf4,0xea,0x65,0x7a,0xae,0x08,
    0xba,0x78,0x25,0x2e,0x1c,0xa6,0xb4,0xc6,0xe8,0xdd,0x74,0x1f,0x4b,0xbd,0x8b,0x8a,
    0x70,0x3e,0xb5,0x66,0x48,0x03,0xf6,0x0e,0x61,0x35,0x57,0xb9,0x86,0xc1,0x1d,0x9e,
    0xe1,0xf8,0x98,0x11,0x69,0xd9,0x8e,0x94,0x9b,0x1e,0x87,0xe9,0xce,0x55,0x28,0xdf,
    0x8c,0xa1,0x89,0x0d,0xbf,0xe6,0x42,0x68,0x41,0x99,0x2d,0x0f,0xb0,0x54,0xbb,0x16
], dtype=np.uint8)

HW = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def say(msg: str) -> None:
    print(msg, flush=True)


def system_report() -> None:
    say("System report:")
    say(f"  OS: {platform.platform()}")
    say(f"  CPU: {platform.processor() or 'unknown'}")
    say(f"  Cores (logical): {os.cpu_count()}")
    say(f"  Python: {sys.version.split()[0]}")
    say(f"  NumPy: {np.__version__}")
    try:
        import psutil  # type: ignore
        vm = psutil.virtual_memory()
        say(f"  RAM: {vm.total/1e9:.2f} GB total, {vm.available/1e9:.2f} GB available")
    except Exception:
        say("  RAM: (install psutil for RAM details)")


def open_dataset() -> zarr.Group:
    ds = zarr.open(DATASET_PATH, mode="r")
    return ds


def ensure_plot() -> None:
    if plt is None:
        say("ERROR: matplotlib is required for plotting. Install matplotlib or disable plotting.")
        sys.exit(2)


def guess_count(n: int, chunk: int) -> int:
    return (n + chunk - 1) // chunk


def cpa_byte(traces: zarr.Array, pt: np.ndarray, byte_index: int, chunk: int) -> Tuple[int, np.ndarray, np.ndarray]:
    n, s = traces.shape
    guesses = np.arange(256, dtype=np.uint8)

    sum_t = np.zeros((s,), dtype=np.float64)
    sum_t2 = np.zeros((s,), dtype=np.float64)

    sum_h = np.zeros((256,), dtype=np.float64)
    sum_h2 = np.zeros((256,), dtype=np.float64)
    sum_ht = np.zeros((256, s), dtype=np.float64)

    it = range(0, n, chunk)
    if tqdm is not None:
        it = tqdm(it, total=guess_count(n, chunk), desc=f"CPA byte {byte_index}", unit="chunk")

    for start in it:
        end = min(start + chunk, n)
        tr = traces[start:end, :].astype(np.float32, copy=False)
        x = pt[start:end, byte_index].astype(np.uint8, copy=False)

        sum_t += tr.sum(axis=0, dtype=np.float64)
        tr64 = tr.astype(np.float64, copy=False)
        sum_t2 += (tr64 * tr64).sum(axis=0)

        x_xor = np.bitwise_xor(x[:, None], guesses[None, :])
        inter = SBOX[x_xor]
        h = HW[inter].astype(np.float32, copy=False)

        sum_h += h.sum(axis=0, dtype=np.float64)
        h64 = h.astype(np.float64, copy=False)
        sum_h2 += (h64 * h64).sum(axis=0)

        sum_ht += h64.T @ tr64

    n_f = float(n)
    var_t = n_f * sum_t2 - sum_t * sum_t
    var_t[var_t <= 0] = np.nan

    cov = n_f * sum_ht - sum_h[:, None] * sum_t[None, :]
    var_h = n_f * sum_h2 - sum_h * sum_h
    var_h[var_h <= 0] = np.nan

    denom = np.sqrt(var_h[:, None] * var_t[None, :])
    corr = cov / denom

    abs_corr = np.abs(corr)
    best_guess = int(np.nanargmax(abs_corr.max(axis=1)))
    best_curve = corr[best_guess, :].astype(np.float64, copy=False)
    max_per_guess = abs_corr.max(axis=1).astype(np.float64, copy=False)

    return best_guess, best_curve, max_per_guess


def plot_byte(byte_index: int, best_guess: int, best_curve: np.ndarray, max_per_guess: np.ndarray) -> None:
    ensure_plot()
    os.makedirs(OUT_DIR, exist_ok=True)

    fig, ax = plt.subplots(figsize=(16, 4))
    ax.plot(best_curve)
    ax.set_title(f"CPA correlation over samples (byte {byte_index}, best guess=0x{best_guess:02x})")
    ax.set_xlabel("Samples")
    ax.set_ylabel("Correlation")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, f"byte{byte_index:02d}_best_curve.png"), dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(max_per_guess)
    ax.set_title(f"Max |correlation| per key guess (byte {byte_index}, best guess=0x{best_guess:02x})")
    ax.set_xlabel("Key guess (0..255)")
    ax.set_ylabel("Max |Correlation|")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, f"byte{byte_index:02d}_maxcorr_per_guess.png"), dpi=160)
    plt.close(fig)


def main() -> int:
    say("CPA script (no external side-channel libraries)")
    say(f"Dataset: {DATASET_PATH}")
    say(f"Paths: traces='{TRACES_ZARR_PATH}', plaintext='{PLAINTEXT_ZARR_PATH}'")
    say(f"Output dir: {OUT_DIR}")
    say(f"Chunk size: {CHUNK}")
    say(f"N_TRACES: {N_TRACES if N_TRACES is not None else 'all'}")
    system_report()

    t0 = time.perf_counter()

    ds = open_dataset()
    traces = ds[TRACES_ZARR_PATH]
    plaintext = ds[PLAINTEXT_ZARR_PATH]

    if traces.ndim != 2:
        say(f"ERROR: traces must be 2D, got {traces.shape}")
        return 2
    if plaintext.ndim != 2 or plaintext.shape[1] != 16:
        say(f"ERROR: plaintext must be (N,16), got {plaintext.shape}")
        return 2
    if plaintext.shape[0] != traces.shape[0]:
        say(f"ERROR: plaintext N != traces N: {plaintext.shape[0]} vs {traces.shape[0]}")
        return 2

    N = traces.shape[0]
    if N_TRACES is not None:
        N = int(min(max(N_TRACES, 1), N))

    traces_view = traces[:N, :]
    pt_view = plaintext[:N, :].astype(np.uint8, copy=False)

    known_key = None
    if KEY_ZARR_PATH in ds:
        try:
            known_key = ds[KEY_ZARR_PATH][0, :].astype(np.uint8, copy=False)
        except Exception:
            known_key = None

    recovered = np.zeros((16,), dtype=np.uint8)
    per_byte_time = []

    for b in BYTE_RANGE:
        tb0 = time.perf_counter()
        best_guess, best_curve, max_per_guess = cpa_byte(traces_view, pt_view, b, CHUNK)
        recovered[b] = best_guess
        tb1 = time.perf_counter()
        per_byte_time.append(tb1 - tb0)

        say(f"\nByte {b:02d}: best guess = 0x{best_guess:02x}, max|corr| = {float(np.nanmax(np.abs(best_curve))):.6g}, time = {tb1 - tb0:.2f}s")
        say(f"  best_curve: {np.array2string(best_curve, threshold=30, edgeitems=8, max_line_width=120)}")
        say(f"  max_per_guess: {np.array2string(max_per_guess, threshold=30, edgeitems=8, max_line_width=120)}")

        if plt is not None:
            plot_byte(b, best_guess, best_curve, max_per_guess)
            say(f"  plots: {OUT_DIR}/byte{b:02d}_best_curve.png, {OUT_DIR}/byte{b:02d}_maxcorr_per_guess.png")

    t1 = time.perf_counter()

    say("\nRecovered key (hex): " + "".join(f"{x:02x}" for x in recovered))
    say("Recovered key (bytes): " + str(list(map(int, recovered))))

    if known_key is not None and known_key.shape == (16,):
        say("\nKnown key from dataset (hex): " + "".join(f"{x:02x}" for x in known_key))
        say("Match: " + str(bool(np.all(known_key == recovered))))
    else:
        say("\nKnown key not available (or could not be read)")

    say("\nTiming report:")
    say(f"  Total CPA time: {t1 - t0:.2f}s")
    say(f"  Per-byte avg: {float(np.mean(per_byte_time)):.2f}s, min: {float(np.min(per_byte_time)):.2f}s, max: {float(np.max(per_byte_time)):.2f}s")
    say("  Per-byte times: " + ", ".join(f"{x:.2f}s" for x in per_byte_time))

    say("\nNotes:")
    say("  - Attack: CPA using HW(SBox(PT_byte XOR key_guess)) model")
    say("  - Correlation computed via sufficient statistics (streaming, chunked)")
    say("  - Plots saved if matplotlib is installed")
    say("  - Edit DATASET_PATH/TRACES_ZARR_PATH/PLAINTEXT_ZARR_PATH at top of file to target your dataset")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
