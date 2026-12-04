# AnchorPart

Code and data for *AnchorPart: Image-Guided 3D Part Segmentation with Anchored Part-Map Assembly*.

Qwen proposes visible parts and spatial prompts. SAM 2 predicts masks, and a vision-language audit can revise the prompts for one retry. Assembly uses the original point and box anchors to combine the selected masks into a 2D part map for SegViGen.

## AnchorPart-360 dataset

[Download AnchorPart360.zip](https://github.com/Fuyulin-hub/vlm-guided-3d-parts/releases/download/anchorpart-360-v1/AnchorPart360.zip). The archive contains 360 source-view PNGs and 360 paired human-corrected guidance maps at 1024 × 1024. The evaluation subset comprises 103 assemblies, 133 solid-volume objects, and 124 thin or fine-grained objects.

The manifest pairs the two images by Objaverse UID and lists checksums, asset attribution, and the license for each pair. See the archive README for file layout and reuse terms.

## Repository map

| Location | Contents |
|---|---|
| [scripts/](scripts/README.md) | Guidance, fusion, annotation conversion, projection, and metrics |
| [scripts/qwen38/](scripts/qwen38/) | Guidance source used with Qwen3.8-27B |
| [docs/GUIDANCE.md](docs/GUIDANCE.md) | Input format, configuration dry run, and GPU command |
| [docs/evaluation/](docs/evaluation/README.md) | Metrics, camera requirements, and aggregation |
| [reproducibility/table2_pilot5/](reproducibility/table2_pilot5/README.md) | Original five-object ablation source and SHA-256 hashes |
| [tests/](tests/) | Synthetic CPU checks and a separate EGL rendering test |
| [work/c-viewer/](work/c-viewer/) | Local Three.js viewer and semantic color correspondence |
| [manuscript/](manuscript/) | Archived manuscript source and figures |

See the [code-release scope](docs/CODE_RELEASE.md) and [reproducibility notes](docs/REPRODUCIBILITY.md) for the inputs needed by each workflow.

## Quick start: CPU checks

Use Python 3.10 or later in a separate environment:

~~~bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-test.txt
python -m pytest tests -k "not egl_flat_render" -q
~~~

These checks do not load models or produce experimental scores. The excluded EGL test requires a working Linux/OpenGL environment. GPU inference and full-dataset reproduction are separate validation tasks.

## Generate 2D guidance

Use `scripts/run_qwen_sam2_guidance_v5_feedback.py` with Qwen3-VL-4B-Instruct or `scripts/qwen38/run_qwen_sam2_guidance_v5_feedback.py` with Qwen3.8-27B.

~~~bash
python -m pip install -r scripts/requirements-guidance-cpu.txt
python scripts/run_qwen_sam2_guidance_v5_feedback.py \
  --experiment-root /path/to/new/run \
  --manifest /path/to/manifest.csv \
  --run-id config-check --output-suffix C_check --dry-run
~~~

The manifest contains `group`, `uid`, and `input_rgba`. A dry run checks selection and records the configuration and source hashes. Full inference needs the selected Qwen checkpoint, SAM 2, a palette, and a compatible CUDA environment. See [GUIDANCE.md](docs/GUIDANCE.md) for the GPU commands.

## Score existing label maps

~~~bash
python -m pip install -r scripts/requirements-evaluation.txt
python scripts/eval_table2.py \
  --config /path/to/evaluation.json \
  --root /path/to/experiment \
  --out /path/to/new/evaluation-output
~~~

Copy and adapt [the configuration template](docs/evaluation/config.example.json) first. Set `boundary_tolerance_px` explicitly: current primary manuscript columns use **5 px**, while archived and sensitivity analyses also contain **2 px**. The template retains its historical 2 px default.

The metrics module reports matched mIoU, Boundary F1, and Part F1@0.5, with GT-best IoU as a separate diagnostic. The older table CLI exports group-macro summaries and also stores object means in JSON; its filenames do not correspond to the current manuscript table numbering. See [evaluation instructions](docs/evaluation/README.md).

## Local viewer

With Node.js installed:

~~~bash
cd work/c-viewer
npm test
npm start
~~~

Open `http://127.0.0.1:4173/` and load your GLB, annotations, and provenance record. Unit tests use synthetic assets. `npm run test:browser` runs a separate integration suite whose Playwright/browser paths need configuration.

English part names use `label`; region identities use `label_id`. Colors encode local partitions, not a cross-object semantic vocabulary. Viewer color coverage is not segmentation accuracy.

## Evaluation boundaries

When the scoring reference is also supplied as D-arm guidance, D measures reference-conditioned consistency, not performance against an input-independent ground truth. Projected scores evaluate the observed view, not full-surface 3D segmentation accuracy. Sample counts and aggregation must be read from the evaluation manifest for the specific run.

[RELEASE_QA.md](docs/RELEASE_QA.md) records checks run for this revision. [THIRD_PARTY.md](docs/THIRD_PARTY.md) describes upstream components.

## License

Project code is available under the [Apache License 2.0](LICENSE). The dataset manifest identifies the asset-specific licenses, and [THIRD_PARTY.md](docs/THIRD_PARTY.md) lists upstream software terms.
