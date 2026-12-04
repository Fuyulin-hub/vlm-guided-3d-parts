# Public code-release scope

The repository contains the source and CPU checks for the AnchorPart guidance pipeline. The [AnchorPart-360 archive](../README.md#anchorpart-360-dataset) contains the 360 source images, their paired human-corrected guidance maps, and a UID manifest with attribution.

## Included

- The Qwen3-VL-4B and Qwen3.8-27B guidance drivers, one-pass mask audit, and fixed-anchor assembly.
- Projection and integer-label evaluation utilities.
- Palette configurations, synthetic regression tests, and a hash-verified five-object ablation source snapshot.
- A local Three.js viewer with provenance and semantic-color checks.
- Documentation describing required manifests, camera constraints, and result-aggregation boundaries.

## Full evaluation inputs

Full evaluation also uses upstream model weights, frozen cameras, geometry, predicted labels, and per-object evaluation records.

## Validate a checkout

Create an isolated Python environment, install the CPU test requirements, and run:

```bash
python -m pytest tests -k "not egl_flat_render" -q
```

With Node.js installed, the viewer unit suite is:

```bash
cd work/c-viewer
npm test
```

The EGL rendering test, browser integration test, GPU inference, model installation, and full-cohort scoring require external environments and assets. They are intentionally not invoked by the default checks.

## Configuration discipline

Start new runs in a new experiment root and explicitly provide manifests, output locations, model paths, and palette paths. Do not infer an approved cohort from available files or replace a missing artifact with a same-UID artifact from another run. Historical operation scripts remain in `scripts/` for traceability and can contain dated absolute paths; they are not a one-command reproduction recipe.

Consult [THIRD_PARTY.md](THIRD_PARTY.md) for software terms and the dataset manifest for asset-specific licenses.
