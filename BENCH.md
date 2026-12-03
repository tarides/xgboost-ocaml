# Benchmark results

Benchmark numbers for `xgboost-ocaml`, newest first. Phases 7 and 8
ran on a dedicated benchmark server; Phases 2–6 ran unpinned on a
16-thread laptop (15 GB RAM) and are kept for history. All numbers are
min-of-N wall-clock milliseconds, CPU only. The grid spec, methodology,
and reproduction recipe live in [`bench/README.md`](bench/README.md).

## Phase 8 (full grid on the benchmark server, pinned threads) — current

Re-measures the W1–W9 grid on all four layers after issue #30 found
README and BENCH.md claims that contradicted their own tables, and a
W1 slowdown (C 135 ms vs OCaml 179 ms in Phase 6) that nothing
explained.

Setup: AMD EPYC 7502P (32 cores / 64 threads), 512 GB RAM, Ubuntu
24.04, system libxgboost 3.0.0, cc 13.3, OCaml 5.3.0, dune 3.23.1,
ctypes 0.24.0; Python 3.12.3 with xgboost 3.0.0 (its bundled
libxgboost), numpy 2.4.4, scipy 1.17.1. `OMP_NUM_THREADS=4`, pinned
to cores 0–3 with `taskset`. `sh bench/grid.sh`: three rounds, each
cell `--repeat 5 --warmup 2`, layers interleaved within a round.
Reported: the lowest min over the three rounds. Sizes:

| Workload | Flags |
|----------|-------|
| W1 | defaults (1k × 50, 100 iters, `reg:squarederror`) |
| W2, W3, W9 | `--rows 100000 --cols 50 --iters 30` (`binary:logistic`, `hist`, depth 6) |
| W4 | `--rows 10000 --cols 50 --iters 30` (10k single-row predicts) |
| W5, W6 | defaults (100k × 100; W6 at 5% density) |
| W7 | `--rows 100000 --cols 50 --iters 10` (10 batches) |

| Workload | C ref | Layer B | Layer C | Python | Layer C / C | Layer C / Python |
|----------|------:|--------:|--------:|-------:|------------:|-----------------:|
| W1 train 1k×50, 100 iters             | 175.4 | 176.8 | 176.7 |  178.2 | +0.7% | −0.9% |
| W2 train 100k×50, 30 iters            | 446.1 | 445.8 | 446.2 |  447.0 | +0.0% | −0.2% |
| W3 batch predict 100k×50              |  19.5 |  19.3 |  19.4 |   19.5 | −0.7% | −0.3% |
| W4 online predict, 10k single rows    | 509.7 | 530.5 | 594.9 | 2587.0 | +16.7% | −77% (Python 4.3× slower) |
| W5 DMatrix from dense 100k×100        |  96.3 |  96.4 |  96.3 |   98.0 | +0.0% | −1.8% |
| W6 DMatrix from CSR 100k×100, 5%      |  5.47 |  5.65 |  5.54 |   6.01 | +1.3% | −7.8% |
| W7 streaming construction, 10 batches |   n/a |   n/a |  63.1 |    n/a | | |
| W9 `predict_dense` 100k×50            |   n/a |   n/a |  21.0 |    n/a | | |

Each cell's per-round minimum stayed within 1.2% across the three
rounds, except W6 (about 5.5 ms per run): layer B 2.9%, layer C 3.9%,
Python 17%. W6 is diagnostic only, so it gates nothing. W3's C,
layer B and layer C cells come from a second three-round run after
the layer-B harness fix below; the other cells are from the first.

**Gates** (bench/README.md: layer C under 10% over C for W1/W2,
under 30% for W3/W4): all met. W1 +0.7%, W2 +0.0%, W3 −0.7%,
W4 +16.7%.

**W1 is not a regression.** The three layers are tied at 1, 4 and
16 threads, pinned or not (W1, min of 10, ms):

| Threads | Pinned | C ref | Layer B | Layer C |
|--------:|--------|------:|--------:|--------:|
|  1 | yes | 522.6 | 525.4 | 523.0 |
|  4 | yes | 175.9 | 176.7 | 178.1 |
|  4 | no  | 209.9 | 210.6 | 209.9 |
| 16 | yes | 105.0 | 108.1 | 108.2 |

Pinning alone moves W1 by about 20% at 4 threads, the size of the
gap Phase 6 reported. Phase 6 ran unpinned on a laptop, so its
135 vs 179 ms most likely came from thread placement there, not from
the binding (not re-measured on that laptop). (C and layer B build W1–W4's
DMatrices with `XGDMatrixCreateFromMat`, layer C with
`XGDMatrixCreateFromDense`; the tie shows that makes no difference
to training.)

**W4 is the one workload with a real layer-C cost**, +16.7% over C and
+12% over layer B, about 6 µs per single-row predict. Per call, layer C
builds the DMatrix through a JSON `__array_interface__` string
(`XGDMatrixCreateFromDense`) where C and layer B call
`XGDMatrixCreateFromMat`, and it also allocates a finalised record and
copies the one-element result. This run does not separate those
costs.

**Harness changes in this phase** (all four layers where relevant):

- W4 generated each row with the xorshift PRNG inside the timed loop.
  That is nearly free in C and OCaml but not in Python: on this server
  the old harness gave Python 4 600 ms, of which 2 100 ms was the PRNG
  alone. The rows are now generated before the timer, and each
  DMatrix is built from a row of that buffer. The "5×" / "7×" Python
  ratios of Phases 4 and 6 were inflated by this.
- Layer B's W3 summed the 100k predictions with a ctypes dereference
  per element, about 2 ms, which showed as a +9% layer-B overhead. It
  now reads them through a Bigarray view, as layer C does.

**`predict` vs `predict_dense` (W3 vs W9).** W3 times only the
predict call: its DMatrix is built before the timer. Building a
100k×50 DMatrix takes 48.0 ms (C) / 48.3 ms (layer C) here, so a
one-off batch through `predict` costs about 48 + 19.4 ≈ 68 ms,
against 21.0 ms for `predict_dense`. `predict` is only faster when the
same DMatrix is predicted on repeatedly. Phase 3's "predict via
DMatrix is slightly faster" compared the two without that
construction cost.

## Phase 7 (scale validation) — current

Validates that the binding survives at 50–80 M rows × ~36 cols.
Single-shot run, not a perf gate.

Run on a dedicated benchmark server (AMD EPYC 7502P 32c/64t,
512 GB RAM, 2× 894 GB NVMe RAID, Ubuntu 24.04, libxgboost 3.0.0
from the upstream Python wheel, `OMP_NUM_THREADS=32`). Synthetic CSR
data at ~50% density for 1 M / 10 M (in-memory), dense streaming
batches for 50 M (external memory via `DMatrix.of_iterator
~cache_prefix`). Same booster config across all three:
`tree_method=hist`, `max_depth=6`, `objective=binary:logistic`.

| Rows  | Cols | Path                       | Construct | Peak RSS | Train 1 round | predict_dense 100k | Cache on disk |
|-------|-----:|----------------------------|----------:|---------:|--------------:|-------------------:|--------------:|
| 1 M   |   36 | `of_csr` (in-memory)       |    130 ms | 0.32 GiB |        467 ms |             1.6 ms |  n/a          |
| 10 M  |   36 | `of_csr` (in-memory)       |  1 175 ms | 2.94 GiB |      3 865 ms |             1.5 ms |  n/a          |
| 50 M  |   36 | `of_iterator ~cache_prefix`| 47 987 ms | 0.70 GiB |     33 687 ms |             1.5 ms |  17.72 GiB    |

**Verdict — 50 M rows fit in under 1 GiB of RAM with external
memory, at a time cost well above linear.** From 1 M → 10 M
(in-memory CSR), construction is ~9× for 10× rows and one round of
training is ~8.3×: slightly sublinear, consistent with OpenMP
overhead amortising at scale. From 10 M → 50 M, which also switches
from in-memory to external memory, 5× the rows cost ≈ 8.7× in
training (3.86 s → 33.7 s per round) and ≈ 40× in construction
(1.18 s → 48 s, the one-time cost of writing every batch through to
the on-disk cache). Those two effects are not separated here: this
run has no in-memory 50 M point, and no external-memory 10 M point.

The streaming iterator with `cache_prefix` keeps **RSS under 1 GiB
at 50 M rows** (peak observed 0.70 GiB), versus a projected ~14 GiB
had the same data been loaded in-memory (extrapolated from the
10 M / 2.94 GiB working set). Disk usage at peak was 17.72 GiB on
NVMe, freed when the DMatrix is dropped. External memory is the path
to use at 50 M+ rows when RAM is the constraint.

`predict_dense` on a 100 k held-out matrix is independent of training
row count (the model is the same depth-6 hist booster regardless), so
the ~1.5 ms latency is constant across all three scales.

Bench harness: `bench/xgboost/perf_scale.ml`. Reproduction:
```sh
opam exec -- dune exec bench/xgboost/perf_scale.exe -- --all \
  --cache-prefix /var/tmp/xgb-cache/ext --batch-rows 1000000 --verbose
```

## Phase 3 (streaming + in-place predict) — superseded by Phase 8

Streaming iterator and in-place predict added:
- `Xgboost.DMatrix.of_iterator ~next ~reset ()` builds a DMatrix by
  pulling batches from an OCaml callback. Backed by libxgboost's
  XGProxyDMatrix + XGDMatrixCreateFromCallback, with `Foreign.funptr`
  trampolines (no C shim required). Supports per-batch labels and an
  optional `cache_prefix` for external memory mode.
- `Xgboost.Booster.predict_dense bst m` runs prediction directly
  against a Bigarray, skipping DMatrix construction. Uses the modern
  `XGBoosterPredictFromDense` with a JSON `__array_interface__`.

Phase 3 measurements (OMP=4, min-of-N ms):

| Workload | Configuration | Layer C |
|----------|---------------|--------:|
| W7 streaming construction | 100k rows in 10 batches × 50 cols | 58.8 ms |
| W9 in-place predict 100k rows | 30-tree binary:logistic | 13.1 ms |
| W3 batch predict 100k rows | (same model, same data) | 11.5 ms |
| W9 in-place predict 1k rows | 30-tree binary:logistic | 0.36 ms |
| W3 batch predict 1k rows | (same model, same data) | 0.24 ms |

W3 vs W9 takeaway: at typical batch sizes (1k–100k), `predict` via
DMatrix is slightly faster than `predict_dense` because
`XGBoosterPredictFromDense` reconstructs an internal DMatrix-equivalent
on every call. The in-place path is most useful for single-row online
inference where the DMatrix construction overhead dominates;
extending W4 to use it remains future work.

W7 streaming overhead is ~6 ms per batch on the dev box, dominated by
the per-batch slice-copy in the bench harness (synthetic; real
streaming use would already have batches in their own Bigarrays).

## Phase 6 (of_bigarray2 modernisation, C ref W5/W6 modernised) — superseded by Phase 8

After Phase 5 closed the W6 gap by migrating `Xgboost.DMatrix.of_csr`
to `XGDMatrixCreateFromCSR`, the bench grid showed Python beating the
C reference on W5 — the cause was the C reference still using the
deprecated `XGDMatrixCreateFromMat` while Python uses the modern
`XGDMatrixCreateFromDense`. Probe (same machine, all sizes 100k×100):

| Workload | C, legacy entry point | C, modern entry point |
|----------|----------------------:|----------------------:|
| W5 dense | 60.7 ms (`FromMat`)   | 39.4 ms (`FromDense`) |
| W6 CSR   |  5.78 ms (`CSREx`)    |  3.85 ms (`FromCSR`)  |

The legacy paths in libxgboost 3.0 are ~30–35% slower than the
modern ones. bin/c_reference/perf.c and bench/bindings/perf.ml now use
the modern entry points for W5 and W6 (W1–W4 still build their DMatrices
with `XGDMatrixCreateFromMat`); the binding's
`Xgboost.DMatrix.of_bigarray2` was migrated alongside.

**Updated W1–W6 grid (W5/W6 on the modern API in every layer):**

| Workload | C ref | OCaml (raw) | OCaml | Python |
|----------|------:|------------:|------:|-------:|
| W1 train tiny                                    |  135 ms |  148 ms |  179 ms |  146 ms |
| W2 train (100k×50, 30 iters logistic hist)       |  434 ms |  428 ms |  458 ms |  434 ms |
| W3 batch predict 100k                            |  13.4 ms |  12.8 ms |  11.8 ms |  11.8 ms |
| W4 online predict 10k single-row in loop         |  353 ms |  375 ms |  526 ms | 2611 ms |
| W5 DMatrix-from-dense 100k×100                   |   41 ms |   39 ms |   38 ms |   43 ms |
| W6 DMatrix-from-CSR 100k×100, 5%                 |  4.0 ms |  4.5 ms |  5.0 ms |  3.3 ms |

**W5 outcome:** OCaml binding now leads (38 ms vs C-ref 41, Python
43). Was 76 ms before this phase, ~2× faster after.

**W4 regression:** OCaml went 392 → 526 ms on the W4 pattern
(creating a fresh DMatrix per single-row predict in a tight loop).
The cost is the per-call `Printf.sprintf` of the JSON
`__array_interface__` plus libxgboost's per-call JSON parsing, ×10k
iterations. For online inference loops the recommended path is
`Booster.predict_dense` (skips the DMatrix entirely); for batch
predict the existing `predict` path is fastest. The W4 benchmark
intentionally measures the worst-case "loop with DMatrix per call"
pattern.

## Phase 5 (of_csr modernisation) — superseded by Phase 8

`Xgboost.DMatrix.of_csr` switched from the legacy
`XGDMatrixCreateFromCSREx` (which requires per-element copy of int32
indptr/indices into `size_t` / `unsigned` C arrays on the OCaml side)
to the modern `XGDMatrixCreateFromCSR` (which takes JSON
`__array_interface__` strings encoding the Bigarray buffers
directly — zero copy).

Standalone probe of the OCaml-side copy loop alone, on the W6 size
(100001 indptr entries + 500000 indices):

| Path                         | Time |
|------------------------------|------:|
| element copy (legacy CSREx)  | 11.8 ms |
| JSON __array_interface__     | <0.1 ms |

W6 (DMatrix from CSR, 100k×100, 5% density), all four layers, before
and after the fix:

| Layer       | Before | After | Change |
|-------------|------:|------:|-------:|
| C ref (uses CSREx)         |  6.2 ms |  6.2 ms | unchanged |
| OCaml raw bindings (CSREx) |  6.8 ms |  5.7 ms | within noise |
| OCaml API (was CSREx, now modern) | 25.8 ms | **4.7 ms** | **−81% (5.5×)** |
| Python (uses modern path)  |  3.4 ms |  3.5 ms | unchanged |

Post-fix the OCaml API beats the C reference on W6 because the C
reference is using the older API path. A user writing fresh C against
`c_api.h` today would also use `XGDMatrixCreateFromCSR` and would
land in the same neighbourhood (≈4.7 ms).

The same modernisation applied to `DMatrix.of_bigarray2` (currently
using `XGDMatrixCreateFromMat`) would close the W5 gap against
Python (W5 OCaml: 76 ms; Python: 56 ms). Deferred.

## Phase 4 (post-W3 memcpy fix) — superseded by Phase 8

`--repeat 3-5 --warmup 1-2`, `OMP_NUM_THREADS=4`, all min-of-N ms.
Python peer = `xgboost==3.0.0` from PyPI in `bench/python/.venv/`.

| Workload                                       | C ref | Layer B | Layer C | Python | LayerC/Cref | LayerC/Py |
|------------------------------------------------|------:|--------:|--------:|-------:|------------:|----------:|
| W1 train 1k×50, 100 iters reg:squarederror     | 134.0 |  134.3  |  139.6  |  131.8 |   +4%       |  +6%      |
| W2 train 100k×50, 30 iters binary:logistic     | 417.1 |  397.7  |  448.2  |  424.1 |  +7%        |  +6%      |
| W3 batch predict 100k                          |  11.5 |   12.6  |   11.9  |   16.6 |  +4%        | -28% (we win) |
| W4 online predict 10k single-row in loop       | 346.1 |  356.6  |  392.2  | 2774.4 | +13%        | -86% (we win 7×) |
| W5 DMatrix-from-dense 100k×100                 |  67.9 |   65.5  |   ~67   |   43.7 |  ≈0%        | +53% (Py wins) |
| W6 DMatrix-from-CSR 100k×100, 5% density       |   6.0 |    6.7  |   ~7    |    3.2 |  ≈+15%      | +118% (Py wins) |

**Phase-2 perf gates: all met at Phase 4** (Phase 6 on the same host
missed W1 and W4; Phase 8 re-measured both on a quieter machine).
- Heavy training (W1, W2) target: <10%. Achieved +4% / +7%.
- Prediction (W3, W4) target: <30%. Achieved +4% / +13%.

**Versus the Python peer:**
- We match Python on heavy training (libxgboost itself is the
  bottleneck; both wrappers add ~6% overhead).
- We beat Python by a meaningful margin on prediction-heavy paths
  (W3 by 28%, W4 — online single-row predict — by ~7×). Python's
  per-iteration interpreter cost dominates W4.
- Python beats us on raw DMatrix construction (W5 +53%, W6 +118%) —
  numpy's array_interface lets libxgboost ingest the data with one
  memcpy, whereas our `XGDMatrixCreateFromMat` and the deprecated
  `XGDMatrixCreateFromCSREx` paths take a slower internal route. The
  fix is to switch `DMatrix.of_bigarray2` and `DMatrix.of_csr` to the
  modern `__array_interface__`-based constructors (deferred from
  Phase 3).

## Phase 4 — gap-filling decomposition

### G3 — FFI roundtrip cost

`XGBoostVersion` (writes 3 ints from compile-time constants, no
allocation) called 10⁷ times in a tight loop:

| Layer       | Total (ms) | ns/call |
|-------------|-----------:|--------:|
| C reference |   7.9      | 0.79    |
| Layer B (ctypes static stub) | 119.7  | 11.97 |

Per-call FFI overhead is ≈11.2 ns. Within ctypes' published range
(8–30 ns) and below the threshold that would justify a `[@@noalloc]`
shim per call. Confirms the dune ctypes plugin's static stubs are
performing as designed.

### W3 fix — what changed

**Before**: `Internal.copy_borrowed_float32` copied each predict
output via an OCaml-side element loop using ctypes pointer deref +
store. Cost ≈4 ns/element (≈0.4 ms per 100k rows) above the ~12 ms
predict call → +35% Layer-C overhead, just over the +30% gate.

**After**: same function uses `Ctypes.bigarray_of_ptr` to wrap the
borrowed `const float*` as a temporary `Bigarray.Array1.t` view, then
calls `Bigarray.Array1.blit` into a fresh OCaml-owned buffer. blit
becomes `memcpy` when kind/layout match, executing at memory
bandwidth (≈25 µs for 400 KB).

W3 Layer-C overhead dropped from +35% to +4%.

The same fix did not need to be applied to `copy_borrowed_bytes`
(used only by `save_model_buffer` / `save_json_config`, infrequent
per-model calls). The element-loop cost there is below noise.

## Phase 2 (initial) — previous

git: `8fcdd09`, before the Phase-4 fix. Same harness, recorded for
historical comparison.

| Workload | C ref | Layer B | Layer C | Layer-C/C ref |
|----------|------:|--------:|--------:|--------------:|
| W1 train 1k×50 reg                 | 141 ms | 140 ms | 146 ms | +3% |
| W2 train 100k×50 hist              | 409 ms | 431 ms | 449 ms | +10% |
| W3 batch predict 100k              |  12.9 ms |  13.2 ms |  17.4 ms | +35% ⚠ |
| W4 online predict 10k single-row   | 358 ms | 344 ms | 370 ms | +3% |

W3 was the only workload above its +30% gate; Phase 4's measurement-
driven fix above closed it.

## Reproduction

```sh
make -C bin/c_reference                                  # C reference
opam exec -- dune build bench                            # OCaml layers
sh bench/grid.sh                                         # Phase 8 grid
```

Variance is dominated by where the OpenMP threads land. Phases 2–6
ran unpinned on a laptop; Phase 8 showed that pinning alone changes
W1 by about 20% at 4 threads, so pin the threads (`bench/grid.sh`
does) and compare layers only within one run of the grid. See
`bench/README.md` for the canonical regime.
