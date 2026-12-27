# RA3D documentation

The [manual](https://dainakai.github.io/RA3D/) uses the navigation and typography of the [HoloD3 manual](https://dainakai.github.io/HoloD3/). Both projects use the [MIT license](../LICENSE). The build copies the font and KaTeX licenses into the public site.

With Node 22, run the following commands from `website/`.

```bash
npm ci --ignore-scripts
npm run build
```

The build renders the Markdown in [docs](../docs/), checks local links and headings, and writes only the site to `dist/`. The [Pages workflow](../.github/workflows/pages.yml) deploys it from main. Every Markdown page needs an entry in [chapters.mjs](chapters.mjs). Links to source files outside the manual point to the release tag. The search index, charts, fonts and equations are served with the site. Building does not require model weights or Python.

## Maintain the comparisons

[release-timing.json](../docs/release-timing.json) records the algorithm commits, input and output digests, software environment and individual runs. Follow the [timing protocol](../docs/releases.md) for a new version. Keep the input hash, thread settings and timed scope fixed. The chart checks the medians and requires matching output digests within each task. If an algorithm intentionally changes the outputs, start a separate comparison and document its evaluation.

The detector table reads [validation-points.csv](../docs/validation-points.csv) and [validation-curves.csv](../docs/validation-curves.csv). Rows join on recording, comparison, method and protocol. A fixed threshold is specific to a method. Do not attribute a method comparison to a release tag that was never evaluated. Preserve the [frozen plan](../docs/validation-plan.json) along with the evaluation tables.

The opening figure uses [the synthetic demonstration](../examples/make_triplet_demo.py) with `--physical --delay 0` and the ranked detector in [the quick start](../docs/start-ja.md). The [figure data](demo.json) contain frame, X and Z in µm for tracks 11–13, 31–32 and 21–23, within 14 frames of 36, 64 and 92 respectively. The contact markers use the reported X and Z of the two predictions. No experimental images or original particle tables are used.

Before publishing a new version, compare the version in `pyproject.toml`, `src/ra3d/__init__.py` and `CITATION.cff` with the new release, update the pinned source links, add release notes and verify each asset against the [model manifest](../docs/release-models.json). A full site check includes the three demo cases, all five recordings, both matching protocols, three review policies, CSV download, query links and mobile navigation.
