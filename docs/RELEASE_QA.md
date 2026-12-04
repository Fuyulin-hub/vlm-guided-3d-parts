# Source and data release checks

## AnchorPart-360 · 2026-12-04

| Check | Result |
|---|---|
| Python CPU suite | 128 passed, 1 EGL test deselected |
| Guidance configuration | The Qwen3-VL-4B and Qwen3.8-27B drivers both selected the 360 UIDs in the release manifest |
| Qwen3.8-27B source | Three file hashes matched the server inference bundle |
| Dataset | The 360 UIDs matched the Table I and 2D evaluation records. All 720 PNGs and their manifest checksums passed verification |
| Attribution | The manifest contains a creator, original asset URL, and license for all 360 UIDs |

The archive SHA-256 is `25d761daffe71f13db33cf742c6f8f6ac5639a58cec4fdfebd1eee2b0a662677`.

## Source packaging checks · 2026-11-09

Verified on the local Windows host with Python 3.13 and Node.js. No experiment server was contacted, no model inference was run, and no scientific scores were recomputed during packaging.

| Check | Result |
|---|---|
| Python CPU suite | 128 passed, 1 EGL test deselected |
| Viewer unit suite | 55 passed, 0 failed |
| Original pilot source manifest | All 11 files match their original SHA-256 |
| Restored V4 helper | Byte-identical to the frozen pilot helper |
| Guidance configuration CLI | Passes without image/checkpoint/GPU assets; source hashes recorded |
| Windows atomic PNG writes | Three existing regression tests pass after writable-descriptor fsync fix |
| Clean Git export | Tests run against exported tracked files; annotation palettes included under configs/palettes |
| Public-scope audit | No credentials, model weights, datasets, predictions, or run logs were added in this revision |

Commands:

```bash
python -m pytest tests -k "not egl_flat_render" -q
node --test work/c-viewer/provenance.test.mjs work/c-viewer/semantic-core.test.mjs work/c-viewer/semantic-three.test.mjs
```

The local test environment used existing NumPy/SciPy/Pillow/OpenCV packages plus an isolated pytest installation. This is a source check, not an inference-environment lockfile. The GitHub CPU workflow defines Linux/Windows checks but has not been claimed to pass before its remote results are available.

Not rerun here: actual EGL rendering, browser integration, GPU model inference, server camera acceptance, full-cohort evaluation, and manuscript compilation. The manuscript retains its separately dated integration/compilation QA; packaging checks that its referenced figures are present.

The Git export was inspected for high-confidence credential patterns and unintended experiment assets; no matches were found. All nine referenced manuscript figures are present and the eleven frozen source hashes match after export. Dataset files, weights, run logs, credentials, local archives, and duplicate submission packages are excluded. Existing scientific metadata gaps remain documented in the manuscript.
