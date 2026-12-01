# Flame-foot semantics audit

Test-only visual review comparing the saved flame-foot label, FireBase-YOLO26n-Pose (run V4), and the point derived from DDAF boxes.

## Overlay legend

- Green dot: saved flame-foot label.
- Cyan dot and box: V4 keypoint and predicted box.
- Magenta dot and orange box: DDAF box-derived point and predicted box.
- Gray dashed box: primary labeled fire box.
- Captions report point error and signed vertical offset. `dy = predicted_y - label_y`; negative means the prediction is above the saved label.

## Sample

The initial review contains all 25 manual-labeled test images for which both models returned points, plus 30 SAM3-labeled images sampled across DDAF vertical-offset ranges. The sample is stratified by image, though some near-duplicate frames may depict the same scene. Use the per-image CSV to identify those before treating counts as independent scenes.

## Initial full-source statistics

These values cover all test images where both points were returned, not only the visual sample. IoU-filtered rows require both V4 and DDAF boxes to have IoU >= 0.5 against the labeled primary box.

| Label source | Paired predictions | Median DDAF dy | Median V4 dy | Median error DDAF | Median error V4 |
|---|---:|---:|---:|---:|---:|
| Manual | 25 | -14.8 px | +1.6 px | 18.7 px | 7.4 px |
| SAM3 | 732 | -20.6 px | -1.0 px | 30.8 px | 9.1 px |

With both predicted boxes at IoU >= 0.5, manual has 13 paired images. Median DDAF dy is -15.1 px and V4 dy is +4.8 px. SAM3 has 588 paired images, with median DDAF dy -20.9 px and V4 dy -1.0 px.

## Interpretation

A consistent upward offset appears in the DDAF box-derived point for both manual and SAM3 labels, including the subset with overlapping boxes. This supports investigating a target-convention or geometric-proxy offset. It does not establish that the paper's DDAF model predicts a different semantic point because DDAF is a box detector here and its point is computed with the reproduction's Eq. 9 proxy. The manual subset is small, some image frames may be related, and the overlay is a review aid. Do not adjust labels or model outputs based on this exploratory check.

Files: `manual_page_*.jpg`, `sam3_page_*.jpg`, `audit_sample.csv`, `audit_sample.json`, `source_summary.json`.
