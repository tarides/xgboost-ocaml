# Benchmark grid

The grid is the substrate the rest of the project's design decisions are
measured against. Every workload is run from every applicable layer; no cells
are skipped unless the strategy genuinely does not apply (and that is recorded
in the cell, not silently omitted).

## Workloads

| ID | Description | Default size | Times |
|----|-------------|--------------|-------|
| W1 | Train tiny — `reg:squarederror` | 1k × 50, 100 iters | per-iter overhead |
| W2 | Train large — `binary:logistic`, `tree_method=hist` | 1M × 100, 100 iters | amortised throughput |
| W3 | Batch predict — single `XGBoosterPredict` | 1M rows | output marshalling |
| W4 | Online predict — 100k single-row in tight loop (rows generated before the timer) | 100k × 100 | per-call FFI overhead |
| W5 | DMatrix-from-dense via `XGDMatrixCreateFromDense` | 100k × 100 | dense ingestion |
| W6 | DMatrix-from-CSR via `XGDMatrixCreateFromCSR` | 100k × 100, 5% density | sparse ingestion |
| W7 | Streaming construction via `DMatrix.of_iterator` (layer C only) | 1M × 50, 50 batches | iterator + per-batch JSON |
| W9 | In-place `predict_dense`, to compare with W3 (layer C only) | 1M × 100 | DMatrix construction tax |

`G3` (C reference and layer B only) calls `XGBoostVersion` 10⁷ times to
measure the cost of one FFI round trip; see
[architecture.md](../architecture.md#from-ratios-to-causes-g1g4).
`bench/xgboost/perf_scale.ml` is a separate, single-shot scale check
(1 M to 50 M rows); its numbers are in [BENCH.md](../BENCH.md).

## Layers

| Layer | Path | Built by |
|-------|------|----------|
| C reference (ceiling) | `bin/c_reference/perf` | `make -C bin/c_reference` |
| OCaml low-level (layer B) | `bench/bindings/perf.exe` | `opam exec -- dune build bench/bindings` |
| OCaml high-level (layer C) | `bench/xgboost/perf.exe` | `opam exec -- dune build bench/xgboost` |
| Python xgboost (peer floor) | `bench/python/perf.py` | `xgboost==3.0.0` and `numpy` in `bench/python/.venv` |

## Cache regime

**Warm by default.** XGBoost workloads are compute-bound, not I/O-bound; cold
caches measure mmap'd-model load, which is once-per-session. The harness does
warm-up runs (`--warmup`, default 1) before timing.

## Acceptance per workload

OCaml high-level (layer C) overhead vs C reference:

| Workload class | Target |
|----------------|--------|
| Heavy training (W1, W2) | < 10% |
| Prediction (W3, W4) | < 30% |
| Ingestion (W5, W6) | diagnostic only — no fixed target |
| Layer C only (W7, W9) | diagnostic only — no C reference to compare with |

Targets that fail at any phase block the gate to the next phase. Failures are
investigated via the G1–G4 decomposition (see
[architecture.md](../architecture.md#from-ratios-to-causes-g1g4)) before
optimisation work begins.

## Reproducing

Build the C reference and the OCaml harnesses, then run the whole grid
(every workload on every layer that has it, three rounds, with the sizes
BENCH.md reports):

```sh
make -C bin/c_reference
opam exec -- dune build bench
sh bench/grid.sh          # THREADS, ROUNDS, OUT, PYTHON: see the script
```

To run one workload from every layer (default sizes):

```sh
export OMP_NUM_THREADS=4
taskset -c 0-3 ./bin/c_reference/perf --workload W3 --repeat 5 --warmup 2
taskset -c 0-3 ./_build/default/bench/bindings/perf.exe --workload W3 --repeat 5 --warmup 2
taskset -c 0-3 ./_build/default/bench/xgboost/perf.exe --workload W3 --repeat 5 --warmup 2
taskset -c 0-3 bench/python/.venv/bin/python bench/python/perf.py --workload W3 --repeat 5 --warmup 2
```

Sizes can be overridden, for example:

```sh
./bin/c_reference/perf --workload W2 --rows 1000000 --cols 100 --iters 100 --repeat 5
```

Each run prints a CSV header (suppressed when `NO_HEADER=1`) and one line
with `min_ms`, `mean_ms` and `max_ms` over the repeats. `bench/results/` is ignored by git except for its
`.gitkeep`; redirect the output there to keep runs.

## Ground rules

- **Pinned threads**: run with `OMP_NUM_THREADS=N` and pin the process to N
  cores (`taskset -c 0-(N-1)` on Linux). Unpinned, the scheduler's thread
  placement alone moved W1 by about 20% at 4 threads on a 64-thread server,
  more than any binding overhead being measured.
- **Repeat count**: `--repeat 5` minimum; the lowest minimum-of-5 is the
  reported number, mean and max are diagnostic.
- **Stable variance**: numbers must be within 2% of the median across 5 runs
  before any decision is made on them. Otherwise, increase `--repeat` and
  re-measure on a quieter machine.
- **No skipped cells**: a workload that genuinely cannot be expressed in a
  layer (e.g. `predict_dense` does not exist before Phase 3) is recorded
  literally as `n/a`, never silently dropped from the table.
- **Layer-parallel reporting**: when the BENCH.md report is regenerated, all
  layers are run on the same git SHA on the same machine on the same day.
