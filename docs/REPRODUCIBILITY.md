# Reproducibility scope

The [AnchorPart-360 archive](../README.md#anchorpart-360-dataset) provides the source images, human-corrected color guidance, and UID list for the 360-object evaluation subset. Reproducing the output and projection scores also requires the models and run artifacts listed below.

## Source identity

| Source | SHA-256 |
|---|---|
| Original V4 helper | 13d5229e85752c7dee13f663e826d7bee0415e63258042ccdf1915e90069f42c |
| Original pilot V5 | de85b40248a17e630508f9d7328de8ae33d45741a97e828dea2559a4758afba0 |
| Maintained V5 at packaging | f7ec454d6938ee5121b2d100894cef8952ce38aa017e1e41b1b1bc145b2327fa |
| Metrics module | 2e90fdb32004384059ca02234a8dc8a21783cb8639527c687798dae6f97adc1e |
| Ablation controls | ba39a2dae553038d480dd14c0cbccd6333cdbf591f119178b71523a9e577012c |
| Qwen3.8-27B V5 driver | c6b99e59b8e5305c83ca6a52e37860d2ebd7cf0b0315a1715629908b47683ac0 |
| Qwen3.8-27B V4 helper | 3e8c80350bf12f4968eec4674d8b15c1357304f48ae1be6c71d7b875abeea141 |
| Qwen3.8-27B annotation helper | 47ceaaedc57336c835d970f09d381fb9d9f9a613a5a70ba96182b8c5f1de522f |

The helper was recovered from matching local pilot source copies and checked against the original hash manifest. The full eleven-file pilot source is under reproducibility/table2_pilot5. Preserve hashes emitted by future runs rather than assuming they match this table.

The generic projector's temporary PNG fsync descriptor was fixed for Windows. No metric or mask logic changed. This revised source must not be assigned a historical server projector hash.

## Available checks

Synthetic CPU regression tests; configuration-only guidance smoke check; frozen pilot source verification; viewer unit tests; compilation from supplied manuscript figures and bibliography.

## External requirements

- The UID roster and eligible subset for each additional analysis.
- Geometry, predicted labels, and reference-readiness records.
- Models, checkpoints, upstream licenses, and actual GPU/software environment.
- Complete server camera/acceptance snapshots, full-cohort batch drivers, and prediction commits.
- Per-object records for recomputing aggregates and checking object-weighted versus group-weighted means.

Use the designated roster, fixed cameras, and versioned inputs for the analysis being reproduced. The dataset manifest provides third-party attribution and license information.
