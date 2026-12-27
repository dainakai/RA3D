# RA3D 0.2.0

Use linked positions and diameters to detect coalescence without a hologram download. The [original paper workflow](reproduction.md) remains available. New to RA3D? Follow the [Japanese quick start](start-ja.md), inspect [the detector stages](models-ja.md) or [compare releases](releases.md).

## Downloads

Choose the source and one model archive. All files are in the [GitHub release](https://github.com/dainakai/RA3D/releases/tag/v0.2.0). The [file manifest](release-models.json) identifies the exact model files. Download the [release checksums](https://github.com/dainakai/RA3D/releases/download/v0.2.0/SHA256SUMS-0.2.0.txt) and compare the SHA-256 for each file before loading it. Only load models from a trusted source.

| File | Purpose |
| --- | --- |
| [Source with examples](https://github.com/dainakai/RA3D/archive/refs/tags/v0.2.0.zip) | Extract and open the RA3D directory for the commands below. GitHub generates this archive from the tag. |
| [Track models](https://github.com/dainakai/RA3D/releases/download/v0.2.0/ra3d-models-0.2.0.zip) | Start here for new recordings. Includes numeric tree exports, training ranks, contact onset and optional proposal rescoring. Extract into the source root to create `models/`. |
| [Image refit](https://github.com/dainakai/RA3D/releases/download/v0.2.0/ra3d-image-refit-0.2.0.zip) | Optional calibrated image model with motion and timing alternatives. Creates `image-refit/`. Requires the full installation, synchronized holograms and calibrated tracks. |
| [Optical benchmark control](https://github.com/dainakai/RA3D/releases/download/v0.2.0/ra3d-optics-0.2.0.zip) | Only for reproducing the [260740 experiment](optical-benchmark.md). The `models-omit-260740/` fit excludes that recording. |
| [Wheel](https://github.com/dainakai/RA3D/releases/download/v0.2.0/ra3d-0.2.0-py3-none-any.whl) and [source distribution](https://github.com/dainakai/RA3D/releases/download/v0.2.0/ra3d-0.2.0.tar.gz) | Python 3.12. Trained weights are separate. The wheel uses the portable implementation. Build from source for the [optional C++ kernels](performance.md#speed-up-inference-on-a-cpu). |

The detector exports use development recordings 260740–260744. The primary weights match the [frozen evaluation manifest](validation-plan.json). In `models/`, use `contact-delayed` for v6, `onset` for timing, `trajectory` and `ranks` for the second detector. The `contact` folder contains the earlier verifier. The image weights and upstream particle detectors have different inputs. The original `ra3d download --tier models` still selects the paper weights.

## Run the CPU example

In Bash, from the source root with the track archive extracted, verify the files and set up Python 3.12. For Windows, see [track-only setup](track-runtime.md).

```bash
(cd models && sha256sum -c SHA256SUMS)
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-tracks.txt
export PYTHONPATH="$PWD/src"
python -m ra3d --version
python examples/make_triplet_demo.py --physical --delay 0 --output runs/start
python -m ra3d infer-combined --physical-tracks runs/start/tracks.csv \
  --field-width-um 10240 --event-origin-um 0 --fps 4000 \
  --depth-min-um 0 --depth-max-um 102300 \
  --models models --output runs/start/combined
```

Look for frames 36 and 92 in `runs/start/combined/predictions.csv`. The projected crossing at frame 64 has a 6 mm separation in depth. The [standalone demo](start-ja.md) includes an evaluation command. Use a new output directory for each run. The example checks installation and units. For performance estimates see [the held recordings](validation-results.md).

## Moving from 0.1

- Keep existing particle and track data for the [original paper evaluation](reproduction.md). The release leaves the upstream data revision unchanged. Use a fresh environment to compare versions.
- For **physical data**, use raw linked positions and diameters in µm, a single time base and a stated depth origin. Replace the example field width, frame rate and depth bounds with actual values. The [normalization guide](physical-tracks.md) covers camera coordinates and the [calibration example](depth-alignment.md) covers shifted origins.
- For **holograms**, record pitch, wavelength, first plane, depth interval and optical geometry. See [HoloD3 and Linker](upstream.md) for corrected particle estimates and split repair. The held study pins HoloD3 `f5d48dc`. The [later optical study](optical-transfer.md) used scaled phase search. A new calibration can change which particles are detected or linked.
- For **review**, record the model hashes, scoring options and threshold with each run. Choose thresholds on labeled development recordings with representative merger frequencies. [Inspect event identities](identity-review.md) before measuring quantities derived from individual droplets.

## Evidence and limits

The [version timing study](releases.md) uses fixed inputs and checks that ordered outputs agree. The [method comparison](comparison.md) changes the detector and keeps the recording and review rule fixed. Evidence for recall comes from simulated mergers. These results do not establish sensitivity to noncoalescing collisions or an experimental collision rate.
