# Rust migration plan: voice-isolator (Python)

1 package, 62 source files (19716 lines), 65 test files, 0 UI files, grouped into 4 units.

| Ready | Caution | Blocked | Keep in source language |
| ---: | ---: | ---: | ---: |
| 0 | 3 | 1 | 0 |

## Start here

Best first ports: safe to port (readiness) and worth porting (loops and string work, tests, size).

| # | Unit | Lines | Priority | Readiness | Tests | Bridge | Main risks |
| ---: | --- | ---: | ---: | ---: | ---: | --- | --- |
| 1 | `src/inworld/voice_isolation/` | 3077 | 33 | 0 | 18 | PyO3 | String offsets and slicing (97); Hash iteration order (5); numpy array parameters (4) |
| 2 | `bench/scripts/` | 14042 | 31 | 0 | 0 | PyO3 | String offsets and slicing (304); Hash iteration order (127); numpy array parameters (16) |
| 3 | `demo/` | 1278 | 18 | 0 | 0 | PyO3 | String offsets and slicing (18); numpy array parameters (7); Hash iteration order (6) |

### `src/inworld/voice_isolation/`

3077 lines in 9 files, wave 0, priority 33, readiness 0, bridge **PyO3**.

- 6 PyPI dependencies not in the crate table: check them by hand.
- 1 imports use aliases or virtual modules and were not followed.
- Leaf: imports no other unit.
- 18 test files import it directly.
- String offsets and slicing x97: `src/inworld/voice_isolation/audio.py:45`, `src/inworld/voice_isolation/cli.py:238`, `src/inworld/voice_isolation/cli.py:249`
- Hash iteration order x5: `src/inworld/voice_isolation/cli.py:353`, `src/inworld/voice_isolation/model.py:41`, `src/inworld/voice_isolation/model.py:127`
- numpy array parameters x4: `src/inworld/voice_isolation/audio.py:115`, `src/inworld/voice_isolation/isolator.py:460`, `src/inworld/voice_isolation/isolator.py:504`
- Dynamic typing x46: `src/inworld/voice_isolation/audio.py:49`, `src/inworld/voice_isolation/audio.py:60`, `src/inworld/voice_isolation/cli.py:48`
- Division and modulo x25: `src/inworld/voice_isolation/cli.py:483`, `src/inworld/voice_isolation/doctor.py:191`, `src/inworld/voice_isolation/model.py:101`
- Class inheritance x9: `src/inworld/voice_isolation/model.py:254`, `src/inworld/voice_isolation/model.py:296`, `src/inworld/voice_isolation/model.py:318`
- Generators x4: `src/inworld/voice_isolation/cli.py:284`, `src/inworld/voice_isolation/cli.py:290`
- Integer width and overflow x4: `src/inworld/voice_isolation/model.py:212`, `src/inworld/voice_isolation/registry.py:119`, `src/inworld/voice_isolation/streaming.py:695`
- Exceptions x83: `src/inworld/voice_isolation/audio.py:62`, `src/inworld/voice_isolation/audio.py:75`, `src/inworld/voice_isolation/audio.py:80`
- Number semantics x56: `src/inworld/voice_isolation/audio.py:107`, `src/inworld/voice_isolation/audio.py:115`, `src/inworld/voice_isolation/cli.py:378`
- Clock and random numbers x4: `src/inworld/voice_isolation/audio.py:105`, `src/inworld/voice_isolation/cli.py:465`, `src/inworld/voice_isolation/cli.py:484`

### `bench/scripts/`

14042 lines in 33 files, wave 1, priority 31, readiness 0, bridge **PyO3**.

- 33 PyPI dependencies not in the crate table: check them by hand.
- 2 imports use aliases or virtual modules and were not followed.
- Imports `src/inworld/voice_isolation/`: port it first, or port them together.
- String offsets and slicing x304: `bench/scripts/admission.py:135`, `bench/scripts/admission.py:136`, `bench/scripts/admission.py:149`
- Hash iteration order x127: `bench/scripts/admission.py:127`, `bench/scripts/admission.py:136`, `bench/scripts/admission.py:150`
- numpy array parameters x16: `bench/scripts/scoreevents.py:144`, `bench/scripts/scoreevents.py:177`, `bench/scripts/scoreevents.py:183`
- Dynamic typing x303: `bench/scripts/admission.py:80`, `bench/scripts/admission.py:82`, `bench/scripts/admission.py:122`
- Division and modulo x54: `bench/scripts/common.py:326`, `bench/scripts/common.py:367`, `bench/scripts/common.py:368`
- Integer width and overflow x38: `bench/scripts/common.py:282`, `bench/scripts/common.py:350`, `bench/scripts/controls.py:294`
- Generators x4: `bench/scripts/compare.py:302`, `bench/scripts/runsystem.py:434`
- Class inheritance x1: `bench/scripts/demucsvocals.py:26`
- Exceptions x256: `bench/scripts/admission.py:123`, `bench/scripts/admission.py:128`, `bench/scripts/admission.py:132`
- Number semantics x113: `bench/scripts/admission.py:276`, `bench/scripts/admission.py:309`, `bench/scripts/admission.py:325`
- Clock and random numbers x9: `bench/scripts/runsystem.py:413`, `bench/scripts/runsystem.py:420`, `bench/scripts/runsystem.py:426`

### `demo/`

1278 lines in 5 files, wave 1, priority 18, readiness 0, bridge **PyO3**.

- 7 PyPI dependencies not in the crate table: check them by hand.
- 3 imports use aliases or virtual modules and were not followed.
- Imports `src/inworld/voice_isolation/`: port it first, or port them together.
- String offsets and slicing x18: `demo/app.py:340`, `demo/build_examples.py:80`, `demo/live.py:87`
- numpy array parameters x7: `demo/app.py:302`, `demo/app.py:309`, `demo/live.py:55`
- Hash iteration order x6: `demo/app.py:636`, `demo/example_audio.py:25`, `demo/example_audio.py:26`
- Dynamic typing x41: `demo/app.py:277`, `demo/app.py:323`, `demo/app.py:352`
- Division and modulo x8: `demo/app.py:181`, `demo/app.py:299`, `demo/app.py:338`
- Integer width and overflow x3: `demo/build_examples.py:106`, `demo/build_examples.py:109`, `demo/build_examples.py:110`
- Exceptions x47: `demo/app.py:164`, `demo/app.py:166`, `demo/app.py:197`
- Number semantics x11: `demo/app.py:150`, `demo/app.py:229`, `demo/app.py:264`

## Order by package

Packages come after the workspace packages they use. Inside a package, port by wave: a unit's imports are in earlier waves.

### 1. inworld-voice-isolation (`.`, portable, 65 test files)

| Wave | Unit | Status | Lines | Readiness | Bridge | Main risks |
| ---: | --- | --- | ---: | ---: | --- | --- |
| 0 | `bench/wrappers/` | blocked | 1319 | 0 | PyO3 | String offsets and slicing (19); Dynamic code (eval, new Function, computed import) (4) |
| 0 | `src/inworld/voice_isolation/` | caution | 3077 | 0 | PyO3 | String offsets and slicing (97); Hash iteration order (5) |
| 1 | `bench/scripts/` | caution | 14042 | 0 | PyO3 | String offsets and slicing (304); Hash iteration order (127) |
| 1 | `demo/` | caution | 1278 | 0 | PyO3 | String offsets and slicing (18); numpy array parameters (7) |

## PyPI dependencies

| Package | Units | Rust | Fit | Note |
| --- | ---: | --- | --- | --- |
| `soundfile` | 4 | ? | unknown |  |
| `torch` | 4 | ? | unknown |  |
| `torchaudio` | 3 | ? | unknown |  |
| `receipt` | 2 | ? | unknown |  |
| `soxr` | 2 | ? | unknown |  |
| `writer` | 2 | ? | unknown |  |
| `admission` | 1 | ? | unknown |  |
| `anchors` | 1 | ? | unknown |  |
| `baseline-code` | 1 | ? | unknown |  |
| `clearvoice` | 1 | ? | unknown |  |
| `common` | 1 | ? | unknown |  |
| `compare` | 1 | ? | unknown |  |
| `contracts` | 1 | ? | unknown |  |
| `controls` | 1 | ? | unknown |  |
| `ctranslate2` | 1 | ? | unknown |  |
| `demucs` | 1 | ? | unknown |  |
| `demucsvocals` | 1 | ? | unknown |  |
| `df` | 1 | ? | unknown |  |
| `example-audio` | 1 | ? | unknown |  |
| `faster-whisper` | 1 | ? | unknown |  |
| `gradio` | 1 | ? | unknown |  |
| `huggingface-hub` | 1 | ? | unknown |  |
| `levels` | 1 | ? | unknown |  |
| `live` | 1 | ? | unknown |  |
| `mamba-ssm` | 1 | ? | unknown |  |
| `model` | 1 | ? | unknown |  |
| `observations` | 1 | ? | unknown |  |
| `online` | 1 | ? | unknown |  |
| `onnxruntime` | 1 | ? | unknown |  |
| `pase` | 1 | ? | unknown |  |
| `ranking` | 1 | ? | unknown |  |
| `resemble-enhance` | 1 | ? | unknown |  |
| `roster` | 1 | ? | unknown |  |
| `safetensors` | 1 | ? | unknown |  |
| `scoreasr` | 1 | ? | unknown |  |
| `scorebench` | 1 | ? | unknown |  |
| `scoreevents` | 1 | ? | unknown |  |
| `scorefiles` | 1 | ? | unknown |  |
| `scorekept` | 1 | ? | unknown |  |
| `scorerealx` | 1 | ? | unknown |  |
| `scoreresidual` | 1 | ? | unknown |  |
| `scorestream` | 1 | ? | unknown |  |
| `semamba` | 1 | ? | unknown |  |
| `silero-vad` | 1 | ? | unknown |  |
| `spectral-ops` | 1 | ? | unknown |  |
| `stamprender` | 1 | ? | unknown |  |
| `streamview` | 1 | ? | unknown |  |
| `tables` | 1 | ? | unknown |  |
| `torchmetrics` | 1 | ? | unknown |  |
| `transformers` | 1 | ? | unknown |  |
| `numpy` | 4 | ndarray | partial | Broadcasting and dtype rules differ; check numerics. |
| `scipy` | 1 | ndarray, statrs | partial |  |
| `requests` | 1 | reqwest | good |  |

## Blocked

- `bench/wrappers/`: Uses dynamic code (eval, new Function or computed imports).

## Risk guide

- **String offsets and slicing** (High): Rust slices strings at UTF-8 byte offsets that fall on character boundaries. Convert offsets from the source's indexing units as needed and test with non-ASCII text.
- **Dynamic code (eval, new Function, computed import)** (High): eval, new Function and computed imports have no Rust equivalent. Keep this part in JS or replace it with an explicit registry.
- **Dynamic typing** (Medium): Values whose shape is checked at runtime need an explicit Rust enum or `serde_json::Value`.
- **Exceptions** (Low): Represent source exceptions with `Result`. Preserve the original exception type and message when errors cross the bridge.
- **Generators** (Medium): Lazy generators become iterators, or return a collected Vec across the bridge.
- **Class inheritance** (Medium): Class hierarchies become traits plus composition; `instanceof` checks become enums.
- **Number semantics** (Low): JS numbers are f64; bitwise ops truncate to i32; parseInt is lenient. Pick Rust integer types deliberately. Printing differs: `${n}` gives `1e+21`, `1e-7` and `0` for -0 where Rust's `{}` does not, so use `js::number_to_string`. `Math.round` rounds halves up (-2.5 gives -2), Rust's `round` away from zero: use `js::math_round`. `toFixed` rounds exact halves up ((2.5).toFixed(0) is "3"), Rust's `{:.0}` to even.
- **Integer width and overflow** (Medium): Python ints never overflow; C, Go and Java ints wrap or are undefined on overflow. Pick i64, i128 or a bignum crate deliberately, and use wrapping_* where the source wraps.
- **Division and modulo** (Medium): Python `//` and `%` floor toward negative infinity; Rust `/` and `%` truncate: use `div_euclid`/`rem_euclid` or explicit floor math. C division by zero is undefined.
- **Hash iteration order** (High): Set and map iteration order comes from the source language's hash function. A port cannot reproduce it: sort before output, or make the order part of the contract.
- **numpy array parameters** (High): `record` passes JSON values, never numpy arrays, so a function that takes `np.ndarray` gets no valid cases on the unit path. Record the app instead (`app record`, `app replay`), or port the function together with a caller that takes and returns plain lists.
- **Clock and random numbers** (Low): Results that depend on the time or on random numbers differ on every run, so a plain recording cannot pin them down. Record with `record --pin-clock` (TS/JS with the napi bridge, Python): `Date.now()`, `new Date()` and `Math.random` (`time.time`, `datetime.now` and `random`) then return fixed values during record, diff and gate, and the port reads the same ones from `src/port/pinned.rs` (`now_ms()`, `random()`, a documented mulberry32). Or pass the time and the seed in as parameters.

## Whole app

Shape: **cli**.

| Entry point | Kind | Found from |
| --- | --- | --- |
| voice-isolate: `inworld.voice_isolation.cli:main` | cli | pyproject.toml scripts |
| voice-isolate-doctor: `inworld.voice_isolation.doctor:main` | cli | pyproject.toml scripts |
| `bench/scripts/admission.py` | cli | `if __name__ == "__main__"` at bench/scripts/admission.py:989 |
| `bench/scripts/anchors.py` | cli | `if __name__ == "__main__"` at bench/scripts/anchors.py:556 |
| `bench/scripts/anchorsweep.py` | cli | `if __name__ == "__main__"` at bench/scripts/anchorsweep.py:388 |
| `bench/scripts/asrtable.py` | cli | `if __name__ == "__main__"` at bench/scripts/asrtable.py:337 |
| `bench/scripts/compare.py` | cli | `if __name__ == "__main__"` at bench/scripts/compare.py:916 |
| `bench/scripts/controls.py` | cli | `if __name__ == "__main__"` at bench/scripts/controls.py:896 |
| `bench/scripts/leaderboard.py` | cli | `if __name__ == "__main__"` at bench/scripts/leaderboard.py:600 |
| `bench/scripts/runsystem.py` | cli | `if __name__ == "__main__"` at bench/scripts/runsystem.py:779 |
| `bench/scripts/scoreasr.py` | cli | `if __name__ == "__main__"` at bench/scripts/scoreasr.py:753 |
| `bench/scripts/scorebench.py` | cli | `if __name__ == "__main__"` at bench/scripts/scorebench.py:928 |
| `bench/scripts/scorecontent.py` | cli | `if __name__ == "__main__"` at bench/scripts/scorecontent.py:702 |
| `bench/scripts/scoreevents.py` | cli | `if __name__ == "__main__"` at bench/scripts/scoreevents.py:979 |
| `bench/scripts/scorekept.py` | cli | `if __name__ == "__main__"` at bench/scripts/scorekept.py:446 |
| `bench/scripts/scorenisqa.py` | cli | `if __name__ == "__main__"` at bench/scripts/scorenisqa.py:442 |
| `bench/scripts/scorerealx.py` | cli | `if __name__ == "__main__"` at bench/scripts/scorerealx.py:608 |
| `bench/scripts/scoreresidual.py` | cli | `if __name__ == "__main__"` at bench/scripts/scoreresidual.py:576 |
| `bench/scripts/scorestream.py` | cli | `if __name__ == "__main__"` at bench/scripts/scorestream.py:844 |
| `bench/scripts/seamtest.py` | cli | `if __name__ == "__main__"` at bench/scripts/seamtest.py:403 |
| `bench/scripts/speedtest.py` | cli | `if __name__ == "__main__"` at bench/scripts/speedtest.py:283 |
| `bench/scripts/stamprender.py` | cli | `if __name__ == "__main__"` at bench/scripts/stamprender.py:278 |
| `bench/scripts/transitiontest.py` | cli | `if __name__ == "__main__"` at bench/scripts/transitiontest.py:287 |
| `bench/scripts/twicetest.py` | cli | `if __name__ == "__main__"` at bench/scripts/twicetest.py:191 |
| `bench/scripts/validateset.py` | cli | `if __name__ == "__main__"` at bench/scripts/validateset.py:692 |
| `bench/wrappers/receipt.py` | cli | `if __name__ == "__main__"` at bench/wrappers/receipt.py:429 |
| `bench/wrappers/runclearvoice.py` | cli | `if __name__ == "__main__"` at bench/wrappers/runclearvoice.py:80 |
| `bench/wrappers/rundfn3.py` | cli | `if __name__ == "__main__"` at bench/wrappers/rundfn3.py:68 |
| `bench/wrappers/runfastenhancer.py` | cli | `if __name__ == "__main__"` at bench/wrappers/runfastenhancer.py:96 |
| `bench/wrappers/rungapurgenet.py` | cli | `if __name__ == "__main__"` at bench/wrappers/rungapurgenet.py:55 |
| `bench/wrappers/runresembledn.py` | cli | `if __name__ == "__main__"` at bench/wrappers/runresembledn.py:85 |
| `bench/wrappers/runreusenemotron.py` | cli | `if __name__ == "__main__"` at bench/wrappers/runreusenemotron.py:59 |
| `bench/wrappers/runreusenemotronlaughter.py` | cli | `if __name__ == "__main__"` at bench/wrappers/runreusenemotronlaughter.py:60 |
| `bench/wrappers/runsmule.py` | cli | `if __name__ == "__main__"` at bench/wrappers/runsmule.py:84 |
| `bench/wrappers/rununipase.py` | cli | `if __name__ == "__main__"` at bench/wrappers/rununipase.py:54 |
| `bench/wrappers/runurgent26bsrnn.py` | cli | `if __name__ == "__main__"` at bench/wrappers/runurgent26bsrnn.py:85 |
| `bench/wrappers/runurgent26bsrnnflow.py` | cli | `if __name__ == "__main__"` at bench/wrappers/runurgent26bsrnnflow.py:99 |
| `demo/app.py` | cli | `if __name__ == "__main__"` at demo/app.py:715 |
| `demo/build_examples.py` | cli | `if __name__ == "__main__"` at demo/build_examples.py:127 |
| `src/inworld/voice_isolation/cli.py` | cli | `if __name__ == "__main__"` at src/inworld/voice_isolation/cli.py:491 |
| `src/inworld/voice_isolation/doctor.py` | cli | `if __name__ == "__main__"` at src/inworld/voice_isolation/doctor.py:281 |

### Every dependency

| Dependency | Declared | Used by | Rust | Fit | Note |
| --- | --- | --- | --- | --- | --- |
| `soundfile` | yes | 4 | ? | unknown |  |
| `torch` | yes | 4 | ? | unknown |  |
| `torchaudio` | yes | 3 | ? | unknown |  |
| `receipt` | no | 2 | ? | unknown |  |
| `soxr` | no | 2 | ? | unknown |  |
| `writer` | no | 2 | ? | unknown |  |
| `admission` | no | 1 | ? | unknown |  |
| `anchors` | no | 1 | ? | unknown |  |
| `baseline-code` | no | 1 | ? | unknown |  |
| `clearvoice` | no | 1 | ? | unknown |  |
| `common` | no | 1 | ? | unknown |  |
| `compare` | no | 1 | ? | unknown |  |
| `contracts` | no | 1 | ? | unknown |  |
| `controls` | no | 1 | ? | unknown |  |
| `ctranslate2` | no | 1 | ? | unknown |  |
| `demucs` | no | 1 | ? | unknown |  |
| `demucsvocals` | no | 1 | ? | unknown |  |
| `df` | no | 1 | ? | unknown |  |
| `example-audio` | no | 1 | ? | unknown |  |
| `faster-whisper` | no | 1 | ? | unknown |  |
| `gradio` | no | 1 | ? | unknown |  |
| `huggingface-hub` | yes | 1 | ? | unknown |  |
| `levels` | no | 1 | ? | unknown |  |
| `live` | no | 1 | ? | unknown |  |
| `mamba-ssm` | no | 1 | ? | unknown |  |
| `model` | no | 1 | ? | unknown |  |
| `observations` | no | 1 | ? | unknown |  |
| `online` | no | 1 | ? | unknown |  |
| `onnxruntime` | no | 1 | ? | unknown |  |
| `pase` | no | 1 | ? | unknown |  |
| `ranking` | no | 1 | ? | unknown |  |
| `resemble-enhance` | no | 1 | ? | unknown |  |
| `roster` | no | 1 | ? | unknown |  |
| `safetensors` | yes | 1 | ? | unknown |  |
| `scoreasr` | no | 1 | ? | unknown |  |
| `scorebench` | no | 1 | ? | unknown |  |
| `scoreevents` | no | 1 | ? | unknown |  |
| `scorefiles` | no | 1 | ? | unknown |  |
| `scorekept` | no | 1 | ? | unknown |  |
| `scorerealx` | no | 1 | ? | unknown |  |
| `scoreresidual` | no | 1 | ? | unknown |  |
| `scorestream` | no | 1 | ? | unknown |  |
| `semamba` | no | 1 | ? | unknown |  |
| `silero-vad` | no | 1 | ? | unknown |  |
| `spectral-ops` | no | 1 | ? | unknown |  |
| `stamprender` | no | 1 | ? | unknown |  |
| `streamview` | no | 1 | ? | unknown |  |
| `tables` | no | 1 | ? | unknown |  |
| `torchmetrics` | no | 1 | ? | unknown |  |
| `transformers` | no | 1 | ? | unknown |  |
| `numpy` | yes | 4 | ndarray | partial | Broadcasting and dtype rules differ; check numerics. |
| `scipy` | no | 1 | ndarray, statrs | partial |  |
| `requests` | no | 1 | reqwest | good |  |

### Pieces, in port order

- wave 0: `bench/wrappers/` (1319 lines)
- wave 0: `src/inworld/voice_isolation/` (3077 lines)
- wave 1: `bench/scripts/` (14042 lines)
- wave 1: `demo/` (1278 lines)

### Decisions for the user

**D1** (shape): The app is a cli, entered through voice-isolate (inworld.voice_isolation.cli:main), voice-isolate-doctor (inworld.voice_isolation.doctor:main), bench/scripts/admission.py, bench/scripts/anchors.py, bench/scripts/anchorsweep.py, bench/scripts/asrtable.py, bench/scripts/compare.py, bench/scripts/controls.py, bench/scripts/leaderboard.py, bench/scripts/runsystem.py, bench/scripts/scoreasr.py, bench/scripts/scorebench.py, bench/scripts/scorecontent.py, bench/scripts/scoreevents.py, bench/scripts/scorekept.py, bench/scripts/scorenisqa.py, bench/scripts/scorerealx.py, bench/scripts/scoreresidual.py, bench/scripts/scorestream.py, bench/scripts/seamtest.py, bench/scripts/speedtest.py, bench/scripts/stamprender.py, bench/scripts/transitiontest.py, bench/scripts/twicetest.py, bench/scripts/validateset.py, bench/wrappers/receipt.py, bench/wrappers/runclearvoice.py, bench/wrappers/rundfn3.py, bench/wrappers/runfastenhancer.py, bench/wrappers/rungapurgenet.py, bench/wrappers/runresembledn.py, bench/wrappers/runreusenemotron.py, bench/wrappers/runreusenemotronlaughter.py, bench/wrappers/runsmule.py, bench/wrappers/rununipase.py, bench/wrappers/runurgent26bsrnn.py, bench/wrappers/runurgent26bsrnnflow.py, demo/app.py, demo/build_examples.py, src/inworld/voice_isolation/cli.py, src/inworld/voice_isolation/doctor.py. Port every entry point, in that shape?

> Yes: a clap front door (`app front-door`) takes every command over first

**D2** (blocked bench/wrappers/): bench/wrappers/ is blocked: Uses dynamic code (eval, new Function or computed imports). Rework that part in Rust, or keep the unit outside?

> Research the blocker first; then port it with the piece that uses it

**D3** (dependency soundfile): Which crate replaces soundfile (used by 4 units)?

> Research it against primary sources into rust/research/soundfile.md before porting what uses it

**D4** (dependency torch): Which crate replaces torch (used by 4 units)?

> Research it against primary sources into rust/research/torch.md before porting what uses it

**D5** (dependency torchaudio): Which crate replaces torchaudio (used by 3 units)?

> Research it against primary sources into rust/research/torchaudio.md before porting what uses it

**D6** (dependency receipt): Which crate replaces receipt (used by 2 units)?

> Research it against primary sources into rust/research/receipt.md before porting what uses it

**D7** (dependency soxr): Which crate replaces soxr (used by 2 units)?

> Research it against primary sources into rust/research/soxr.md before porting what uses it

**D8** (dependency writer): Which crate replaces writer (used by 2 units)?

> Research it against primary sources into rust/research/writer.md before porting what uses it

**D9** (dependency admission): Which crate replaces admission (used by 1 unit)?

> Research it against primary sources into rust/research/admission.md before porting what uses it

**D10** (dependency anchors): Which crate replaces anchors (used by 1 unit)?

> Research it against primary sources into rust/research/anchors.md before porting what uses it

**D11** (dependency baseline-code): Which crate replaces baseline-code (used by 1 unit)?

> Research it against primary sources into rust/research/baseline-code.md before porting what uses it

**D12** (dependency clearvoice): Which crate replaces clearvoice (used by 1 unit)?

> Research it against primary sources into rust/research/clearvoice.md before porting what uses it

**D13** (dependency common): Which crate replaces common (used by 1 unit)?

> Research it against primary sources into rust/research/common.md before porting what uses it

**D14** (dependency compare): Which crate replaces compare (used by 1 unit)?

> Research it against primary sources into rust/research/compare.md before porting what uses it

**D15** (dependency contracts): Which crate replaces contracts (used by 1 unit)?

> Research it against primary sources into rust/research/contracts.md before porting what uses it

**D16** (dependency controls): Which crate replaces controls (used by 1 unit)?

> Research it against primary sources into rust/research/controls.md before porting what uses it

**D17** (dependency ctranslate2): Which crate replaces ctranslate2 (used by 1 unit)?

> Research it against primary sources into rust/research/ctranslate2.md before porting what uses it

**D18** (dependency demucs): Which crate replaces demucs (used by 1 unit)?

> Research it against primary sources into rust/research/demucs.md before porting what uses it

**D19** (dependency demucsvocals): Which crate replaces demucsvocals (used by 1 unit)?

> Research it against primary sources into rust/research/demucsvocals.md before porting what uses it

**D20** (dependency df): Which crate replaces df (used by 1 unit)?

> Research it against primary sources into rust/research/df.md before porting what uses it

**D21** (dependency example-audio): Which crate replaces example-audio (used by 1 unit)?

> Research it against primary sources into rust/research/example-audio.md before porting what uses it

**D22** (dependency faster-whisper): Which crate replaces faster-whisper (used by 1 unit)?

> Research it against primary sources into rust/research/faster-whisper.md before porting what uses it

**D23** (dependency gradio): Which crate replaces gradio (used by 1 unit)?

> Research it against primary sources into rust/research/gradio.md before porting what uses it

**D24** (dependency huggingface-hub): Which crate replaces huggingface-hub (used by 1 unit)?

> Research it against primary sources into rust/research/huggingface-hub.md before porting what uses it

**D25** (dependency levels): Which crate replaces levels (used by 1 unit)?

> Research it against primary sources into rust/research/levels.md before porting what uses it

**D26** (dependency live): Which crate replaces live (used by 1 unit)?

> Research it against primary sources into rust/research/live.md before porting what uses it

**D27** (dependency mamba-ssm): Which crate replaces mamba-ssm (used by 1 unit)?

> Research it against primary sources into rust/research/mamba-ssm.md before porting what uses it

**D28** (dependency model): Which crate replaces model (used by 1 unit)?

> Research it against primary sources into rust/research/model.md before porting what uses it

**D29** (dependency observations): Which crate replaces observations (used by 1 unit)?

> Research it against primary sources into rust/research/observations.md before porting what uses it

**D30** (dependency online): Which crate replaces online (used by 1 unit)?

> Research it against primary sources into rust/research/online.md before porting what uses it

**D31** (dependency onnxruntime): Which crate replaces onnxruntime (used by 1 unit)?

> Research it against primary sources into rust/research/onnxruntime.md before porting what uses it

**D32** (dependency pase): Which crate replaces pase (used by 1 unit)?

> Research it against primary sources into rust/research/pase.md before porting what uses it

**D33** (dependency ranking): Which crate replaces ranking (used by 1 unit)?

> Research it against primary sources into rust/research/ranking.md before porting what uses it

**D34** (dependency resemble-enhance): Which crate replaces resemble-enhance (used by 1 unit)?

> Research it against primary sources into rust/research/resemble-enhance.md before porting what uses it

**D35** (dependency roster): Which crate replaces roster (used by 1 unit)?

> Research it against primary sources into rust/research/roster.md before porting what uses it

**D36** (dependency safetensors): Which crate replaces safetensors (used by 1 unit)?

> Research it against primary sources into rust/research/safetensors.md before porting what uses it

**D37** (dependency scoreasr): Which crate replaces scoreasr (used by 1 unit)?

> Research it against primary sources into rust/research/scoreasr.md before porting what uses it

**D38** (dependency scorebench): Which crate replaces scorebench (used by 1 unit)?

> Research it against primary sources into rust/research/scorebench.md before porting what uses it

**D39** (dependency scoreevents): Which crate replaces scoreevents (used by 1 unit)?

> Research it against primary sources into rust/research/scoreevents.md before porting what uses it

**D40** (dependency scorefiles): Which crate replaces scorefiles (used by 1 unit)?

> Research it against primary sources into rust/research/scorefiles.md before porting what uses it

**D41** (dependency scorekept): Which crate replaces scorekept (used by 1 unit)?

> Research it against primary sources into rust/research/scorekept.md before porting what uses it

**D42** (dependency scorerealx): Which crate replaces scorerealx (used by 1 unit)?

> Research it against primary sources into rust/research/scorerealx.md before porting what uses it

**D43** (dependency scoreresidual): Which crate replaces scoreresidual (used by 1 unit)?

> Research it against primary sources into rust/research/scoreresidual.md before porting what uses it

**D44** (dependency scorestream): Which crate replaces scorestream (used by 1 unit)?

> Research it against primary sources into rust/research/scorestream.md before porting what uses it

**D45** (dependency semamba): Which crate replaces semamba (used by 1 unit)?

> Research it against primary sources into rust/research/semamba.md before porting what uses it

**D46** (dependency silero-vad): Which crate replaces silero-vad (used by 1 unit)?

> Research it against primary sources into rust/research/silero-vad.md before porting what uses it

**D47** (dependency spectral-ops): Which crate replaces spectral-ops (used by 1 unit)?

> Research it against primary sources into rust/research/spectral-ops.md before porting what uses it

**D48** (dependency stamprender): Which crate replaces stamprender (used by 1 unit)?

> Research it against primary sources into rust/research/stamprender.md before porting what uses it

**D49** (dependency streamview): Which crate replaces streamview (used by 1 unit)?

> Research it against primary sources into rust/research/streamview.md before porting what uses it

**D50** (dependency tables): Which crate replaces tables (used by 1 unit)?

> Research it against primary sources into rust/research/tables.md before porting what uses it

**D51** (dependency torchmetrics): Which crate replaces torchmetrics (used by 1 unit)?

> Research it against primary sources into rust/research/torchmetrics.md before porting what uses it

**D52** (dependency transformers): Which crate replaces transformers (used by 1 unit)?

> Research it against primary sources into rust/research/transformers.md before porting what uses it

**D53** (dependency numpy): numpy maps to ndarray only in part (used by 4 units; Broadcasting and dtype rules differ; check numerics). Use it?

> Use ndarray, and record cases for the behavior it does not cover

**D54** (dependency scipy): scipy maps to ndarray, statrs only in part (used by 1 unit). Use it?

> Use ndarray, statrs, and record cases for the behavior it does not cover

