# IMPACT-Seg CBCT lung-tumor workflow

This repository's tumor extension keeps the static 132-channel IMPACT-Seg anatomy path and adds tumor
label/output `132`. The workflow is for research and software QA; it is not a clinically validated device.

## Evaluate predicted tumor masks

Prepare a CSV manifest with:

```csv
patient_id,timepoint,pred_path,ref_path,tumor_label_provenance
P001,1,predictions/P001_fx1.nii.gz,references/P001_fx1.nii.gz,manual
```

Optional columns are:

- `pred_prob_path`
- `disagreement_path`
- `lung_mask_path`
- `prior_path`
- any additional column later selected with `--group-by`

`pred_path` may be a binary tumor mask. It may also be a combined IMPACT-Seg label map; use
`--pred-kind combined --tumor-id 132` (the default `auto` recognizes either a binary map or a combined
map containing multiple labels). References must be binary tumor masks. Prediction, reference, and
optional maps must already share exactly the same shape and affine; evaluation intentionally does not
resample.

Run:

```bash
python tools/evaluate_tumor.py \
  --manifest evaluation_manifest.csv \
  --output evaluation \
  --sdsc-tol-mm 4.38 \
  --n-resamples 10000 \
  --seed 42 \
  --group-by scanner
```

For longitudinal trajectories, optionally add `--plot-trajectories`. This requires Matplotlib in the
selected environment. Add `--compare baseline_manifest.csv` to write paired patient-level differences
with the convention `comparison - primary`.

The output directory contains:

- `per_scan.csv`
- `per_patient.csv`
- `summary.csv`
- `breakdowns.csv`
- `trajectories.csv`
- `summary.md`
- `run_report.json`
- `paired_comparison.csv` when `--compare` is used
- `trajectory_plots/` when `--plot-trajectories` is used

Scans are averaged within each patient before patient-level summaries and bootstrap confidence
intervals. Breakdown groups with fewer than five patients are marked `indicative_only`.

Empty/reference-free cases follow explicit rules:

| Prediction | Reference | Dice | HD95 | Flag |
|---|---|---:|---:|---|
| empty | empty | 1 | 0 mm | `both_empty` |
| non-empty | empty | 0 | NaN | `false_positive` |
| empty | non-empty | 0 | NaN | `missed` |

NaN values are excluded from means and counted in `summary.md`.

## Reference-contour quality

Results are only as good as the reference contours. Manual, registration-propagated, deformably
propagated, and pseudo-labeled contours must keep their provenance in `tumor_label_provenance`.

**Propagated or registration-derived contours must not be used as the independent test reference.**
Use them for development or sensitivity analysis, then evaluate final performance on independently
reviewed contours held out by patient.
