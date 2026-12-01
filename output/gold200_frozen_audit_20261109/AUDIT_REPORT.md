# Gold-200 freeze and label audit — 2026-11-09

## Benchmark freeze

- Frozen source: `output/v4_crop_selector/benchmark.json`; its bytes were copied to `v4_crop_selector_benchmark_frozen.json` and SHA-256 recorded in `freeze_manifest.json`.
- Gold-200 stays the final measurement set. Selector threshold/margin was locked on validation at **0.025**. Gold labels were not used to select the threshold. The source JSON includes a GT-oracle diagnostic; that diagnostic is not a deployable model and did not determine the frozen selector.
- Validation: fixed V4 **MAE 26.740 px / median 5.567 px / PCK@25 354 of 408**; locked selector **MAE 26.644 px / median 5.392 px / PCK@25 355 of 408**. PCK@50 is unchanged at 375 of 408. This is a small validation gain.
- Gold-200 selector: **200/200 predictions, MAE 20.785 px, median 6.791 px, P90 45.282 px, PCK@25 165/200, PCK@50 182/200**. Reapplying the saved selector to saved candidates reproduces these values to <1e-7.
- Loading the saved selector emits scikit-learn’s version warning (checkpoint saved with 1.9.0, local runtime 1.9.1); despite that, all frozen aggregate metrics reproduced exactly within the check tolerance. The stored benchmark remains the authoritative result.

## Label and hard-case triage

- Frozen selector error counts: **35/200 >25 px; 18/200 >50 px; 11/200 >100 px; 2/200 >200 px**. The worst-20 contact sheet overlays green = GT point, blue circle = direct V4 point, red diamond = frozen selector point.
- Highest-error images include `test_451`, `test_1152`, `test_648`, `test_193`, `test_472`, `test_493`, `test_966`, `test_189`, `test_316`, and `test_594`. The four fireplace frames `test_193/316/472/594` form one heuristic near-duplicate component and all have >100 px error. Their GT x-coordinate is split into two groups (~0.56 vs ~0.675 of image width) while the fires appear to be the same multi-root fireplace scene. This is a high-priority label-policy review: decide which root is the required target, or whether a single point is insufficient. Keep every Gold row in the official benchmark and do not tune from this finding.
- A hash-based near-duplicate pass (dHash distance <=16/256 and mean RGB difference <=8) found **114 candidate pairs, 18 connected components, 66 images involved** within Gold-200. This is a review flag, not confirmed clip identity and not a reason to remove records. The original benchmark only used this proxy to filter train/validation against Gold, not to deduplicate Gold internally.
- The existing auxiliary contact audit covers 36 train/validation images, not Gold: **20 visible, 10 ambiguous, 6 occluded**. Among 12 validation images, 7 contacts were marked visible, 2 ambiguous, 3 occluded. Comparing GT to manually marked contact rectangles puts 5 visible GT points fall within the box (one is only 0.08 px from its boundary), and 2 clearly outside (`val_305`, `val_489`, by 38.8 px and 27.7 px in crop coordinates). These are **label/contact-box disagreements to recheck**, not automatic label corrections.
- Gold metadata has no multi-box rows, but that field only counts annotated fire boxes; it does not tell us whether a broad flame has several plausible fuel-contact points. The contact sheet flags broad/multi-tongue fires for human review. The queue’s label-review fields are blank and canonical annotations were not changed.


## Locked-selector diagnostic on contact-reviewed validation cases

The already locked selector (margin 0.025) was applied to saved candidate predictions for the 12 validation images with manual contact-region notes. This is a diagnostic of the frozen rule, not another parameter search.

- All 12: V4 MAE **69.656 px**, selector MAE **69.503 px**; median is **15.866 px** for both; PCK@25 is **7/12** for both. Selector lowers error on 3 cases, but does not move the aggregate median or PCK@25.
- Visible-contact subset (7 images): MAE **97.401 → 97.369 px**, median **17.772 px** unchanged, and PCK@25 **4/7** unchanged. The GT falls inside the hand-marked region for 5/7 cases; the selected point falls inside for 4/7.
- `val_305` and `val_489` have GT points 38.81 px and 27.73 px outside their hand-marked contact regions. The selector does not resolve either disagreement; `val_489` remains about **499.87 px** from GT.
- `val_992` is an adverse case: GT is inside the marked region, but the selector moves the point outside and increases error **57.66 → 59.52 px**. `val_1021` is a positive example: error **2.99 → 0.90 px**, with the selected point inside the region.

### Improvement decision

The current evidence does not support tuning this selector further: the aggregate change on the small reviewed subset is negligible, its median/PCK@25 do not improve, and one visible-contact hard case gets worse. The immediate bottleneck is inconsistent target semantics or contact-region notes in a small number of hard frames. Next, adjudicate `val_305`, `val_489`, and `val_992` against the agreed flame-foot definition; keep original annotations intact and record any adjudication in a separate review file. Then run one validation-only experiment that uses contact-region supervision (candidate-inside-region scoring or a small auxiliary contact-region head) and compare it with V4 and the locked selector on the same fixed cohort. Do not use these 12 cases alone to tune a broad selector, and keep Gold-200 sealed until the method is fixed.

Diagnostic files: `validation_contact_selector_audit.json`, `validation_contact_selector_audit.csv`, and `validation_contact_selector_overlay.jpg`.

## Artifacts

- `gold200_frozen_audit_20261109/freeze_manifest.json` — hashes, frozen metrics, validation lock, and audit summary.
- `gold200_frozen_audit_20261109/gold200_label_audit_queue.csv` — all 200 images with frozen error, model source, box metadata, and blank review fields.
- `gold200_frozen_audit_20261109/gold200_worst20_review.jpg` — visual triage of the 20 largest frozen errors.
- `gold200_frozen_audit_20261109/gold200_near_duplicate_audit.json` and `.csv` — heuristic duplicate flags; no rows removed.
- `gold200_frozen_audit_20261109/validation_contact_overlay.jpg` and `validation_contact_label_audit.csv` — validation contact annotations overlaid with GT/predictions.

No training, inference, threshold search on Gold-200, or label edits were performed.
