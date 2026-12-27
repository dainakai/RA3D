# Compare RA3D releases

The three releases can run the same published image model. Version 0.2.0 also ships detectors that use linked particle positions and diameters alone. [Compare timings and change the review budget](https://dainakai.github.io/RA3D/comparison/) or inspect the [matched detector study](validation-results.md).

## Version history

| Release | Source and compatibility | What changed |
| --- | --- | --- |
| [v0.2.0](https://github.com/dainakai/RA3D/releases/tag/v0.2.0) | [Tagged source](https://github.com/dainakai/RA3D/tree/v0.2.0) · Python 3.12 | [Image-free models, physical inputs, optional native kernels, updated HoloD3 integration and calibrated image refits](release-0.2.0.md) |
| [v0.1.1](https://github.com/dainakai/RA3D/releases/tag/v0.1.1) | [712a9df](https://github.com/dainakai/RA3D/tree/v0.1.1) · Python 3.12 | Added public upstream assets and manifest extraction roots. The [changes from 0.1.0](https://github.com/dainakai/RA3D/compare/v0.1.0...v0.1.1) left the collision scorer and smoother unchanged. |
| [v0.1.0](https://github.com/dainakai/RA3D/releases/tag/v0.1.0) | [c75d3b7](https://github.com/dainakai/RA3D/tree/v0.1.0) · Python 3.12 | First packaged paper pipeline, staged data access, training and local review. |

The software version, the model schema (for example `ra3d.triplets.v6`) and the [data revision](../src/ra3d/config/release.json) are independent identifiers. Record the weights and optics as well. A v6 model trained on a different set of recordings can yield a different ranking.

## Same scoring and smoothing jobs on three versions

The scoring task starts with 253,120 rows of 92 features from **development** recording 260740. It includes tree predictions, construction of 11,725 attention sets, attention, event selection and coordinate correction. Smoothing is a separate task on 1,222,682 observations in 19,691 raw tracks. Do not add these times to estimate a complete run.

| Version | Paper scoring, median of 5 | Automatic smoothing, median of 3 | Ordered event output |
| --- | ---: | ---: | --- |
| v0.1.0 | 16.10 s | 17.19 s | 25,830, identical digest |
| v0.1.1 | 15.86 s | 16.86 s | 25,830, identical digest |
| v0.2.0 | 7.66 s | 8.76 s | 25,830, identical digest |

On the same Intel Core i7-14700K, v0.2.0 scored candidates **2.07×** as fast as v0.1.1 and smoothed tracks **1.92×** as fast. Small differences between the first two timings reflect run variation. The host was shared. These are sequential single-thread CPU runs with a fixed logical core, one excluded warm-up per version, portable tree scoring and NumPy smoothing. The smoother first fits an untimed serial reference. No optional extension was loaded. File I/O, loading weights, feature extraction, particle detection and linking are outside the timers.

The [measurement file](release-timing.json) contains every run, input hashes, versions and output hashes. The v0.2.0 algorithm snapshot is `cf7e675` with the release version string. A change to the timing harness locates the attention function after its deferred import. The scoring digest covers ordered event IDs, frames, positions and scores. The smoothing digest covers ordered observation keys, positions, velocities and posterior outlier probabilities. Changing thread counts can change floating-point results.

## What can we say about accuracy?

With the same features and paper weights, the three versions returned identical scored events on this development input. The original [published projected AP of 0.91713](performance.md#what-the-motion-model-changes) describes the paper model on its original terminal data. It is a historical reference shared by the 0.1 releases. It does not measure the v6 search.

The [separately frozen study](validation-plan.json) used the same updated upstream measurements for every detector on a recording. On the independent simulated draw 260746, an equal budget of 2,000 reviews yielded 1,445 strict matches for the paper image model with depth alignment, 1,930 for ranked triplets and 1,944 for the combined detectors. This compares methods in the frozen evaluation build. It cannot attribute the entire gain to a software update. The [three-way input study](validation-inputs.md) examines measurement changes at fixed weights. No held recording was rescored for the release timings.

## Reproduce the timings

Use the v0.2.0 harness for all versions. Run in the v0.2.0 source directory on Linux with Python 3.12 and the [full environment](../README.md#install). The example pins logical CPU 4. Choose one allowed CPU on another host and keep it fixed. Use a fresh directory for output.

```bash
ra3d download --tier features --tier tracking --tier models --scene 260740 --output data
mkdir -p runs/versions
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
for v in v0.1.0 v0.1.1 v0.2.0; do
  mkdir -p "runs/versions/$v"
  git archive "$v" src | tar -x -C "runs/versions/$v"
  export PYTHONPATH="$PWD/runs/versions/$v/src"
  python -c 'import ra3d; print(ra3d.__version__, ra3d.__file__)'
  taskset -c 4 python examples/benchmark_collision.py --cpu-threads 1 --repeats 5 \
    --model data/models/paper --features data/features/train/seed260740/paper92.parquet \
    > "runs/versions/$v/collision.json"
  taskset -c 4 python examples/benchmark_smoothing.py --repeats 3 \
    --tracks data/tracking/train/seed260740/trajectory3d.parquet \
    --output "runs/versions/$v/smoothing.json"
done
unset PYTHONPATH
```

Check `event_sha256` and `smoothed_values_sha256` before comparing medians. For the exact order used on this host, run scoring first in the order 0.1.1, 0.2.0, 0.1.0, then smoothing in the order 0.1.0, 0.2.0, 0.1.1. See [the scoring script](../examples/benchmark_collision.py) and [the smoothing script](../examples/benchmark_smoothing.py).
