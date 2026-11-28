# Part of the unofficial Rust port's benchmark (rust/benchmark); Apache-2.0, as the repository.
"""Renders audio with the original Python package and times it.

    python orig_render.py <checkpoint> <offline|streaming> <in.wav> <out.wav> [repeat] [push ms]

The render is written as float32 WAV at the input's rate, so the Rust port's
render of the same file can be compared with it sample by sample. Offline, the
whole file goes through ``isolate``; streaming, it is pushed through a stream
in pieces of ``push ms`` (default 500), as the port's command line does, and
flushed. Prints one line of JSON: the load time, the first pass, the warm
passes and the process's peak memory.
"""

import ctypes
import ctypes.wintypes
import json
import sys
import time

import numpy as np
import soundfile as sf
import torch

from inworld import voice_isolation


def peak_working_set_gb():
    """The peak working set of this process (Windows)."""

    class Counters(ctypes.Structure):
        _fields_ = [("cb", ctypes.wintypes.DWORD),
                    ("PageFaultCount", ctypes.wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t)]

    counters = Counters()
    counters.cb = ctypes.sizeof(Counters)
    handle = ctypes.windll.kernel32.GetCurrentProcess()
    ctypes.windll.kernel32.GetCurrentProcess.restype = ctypes.wintypes.HANDLE
    ctypes.windll.psapi.GetProcessMemoryInfo.argtypes = [
        ctypes.wintypes.HANDLE,
        ctypes.POINTER(Counters), ctypes.wintypes.DWORD
    ]
    ctypes.windll.psapi.GetProcessMemoryInfo(
        ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(counters),
        counters.cb)
    del handle
    return counters.PeakWorkingSetSize / 2**30


def main():
    checkpoint, mode, source, target = sys.argv[1:5]
    repeat = int(sys.argv[5]) if len(sys.argv) > 5 else 1
    push_ms = float(sys.argv[6]) if len(sys.argv) > 6 else 500.0
    x, rate = sf.read(source, dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x.mean(axis=1)
    started = time.perf_counter()
    vi = voice_isolation.VoiceIsolator.load(checkpoint, device="cpu", mode=mode)
    loaded = time.perf_counter() - started

    def render():
        if mode == "offline":
            return np.asarray(vi.isolate(x, rate, output_sample_rate=rate))
        stream = vi.stream()  # the stream runs at 48 kHz, the files used here too
        step = max(1, int(rate * push_ms / 1000))
        parts = [
            np.asarray(stream.push(x[i:i + step])) for i in range(0, len(x), step)
        ]
        parts.append(np.asarray(stream.flush()))
        return np.concatenate([p for p in parts if p.size])

    times = []
    y = None
    for _ in range(repeat + 1):
        begun = time.perf_counter()
        with torch.no_grad():
            y = render()
        times.append(time.perf_counter() - begun)
    sf.write(target, y.astype(np.float32), rate, subtype="FLOAT")
    warm = sorted(times[1:]) or times
    print(
        json.dumps({
            "system": "original (Python, PyTorch CPU)",
            "mode": mode,
            "clip_s": round(len(x) / rate, 2),
            "load_s": round(loaded, 2),
            "first_s": round(times[0], 3),
            "warm_p50_s": round(warm[len(warm) // 2], 3),
            "passes": len(times),
            "samples_out": int(len(y)),
            "peak_memory_gb": round(peak_working_set_gb(), 2),
            "threads": torch.get_num_threads(),
            "torch": torch.__version__,
        }))


if __name__ == "__main__":
    main()
