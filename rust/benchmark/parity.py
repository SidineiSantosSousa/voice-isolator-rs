# Part of the unofficial Rust port's benchmark (rust/benchmark); Apache-2.0, as the repository.
"""Compares two renders of the same input, sample by sample.

    python parity.py <reference.wav> <other.wav> [label]

Prints the largest absolute difference and the level of the difference under
the reference, in dB (how far below the reference's own level the two renders
disagree: 100 dB is float32 round-off, 20 dB would be audible).
"""

import sys

import numpy as np
import soundfile as sf


def main():
    a, rate_a = sf.read(sys.argv[1], dtype="float32", always_2d=False)
    b, rate_b = sf.read(sys.argv[2], dtype="float32", always_2d=False)
    label = sys.argv[3] if len(sys.argv) > 3 else ""
    if rate_a != rate_b or a.shape != b.shape:
        print(f"{label}: NOT COMPARABLE: {rate_a} Hz {a.shape} against "
              f"{rate_b} Hz {b.shape}")
        sys.exit(1)
    diff = a.astype(np.float64) - b.astype(np.float64)
    power = float(np.mean(a.astype(np.float64)**2))
    noise = float(np.mean(diff**2))
    ratio = float("inf") if noise == 0 else 10 * np.log10(power / noise)
    print(f"{label}: {len(a)} samples, max abs difference "
          f"{np.max(np.abs(diff)):.2e}, difference {ratio:.1f} dB under the "
          f"reference (reference peak {np.max(np.abs(a)):.3f})")


if __name__ == "__main__":
    main()
