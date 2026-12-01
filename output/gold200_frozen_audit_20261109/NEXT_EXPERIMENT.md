# Next improvement experiment: contact-aware candidate ranking

## Decision from current validation evidence

The frozen selector changes 3/12 audited predictions, but leaves their median error (15.87 px) and PCK@25 (7/12) unchanged. On visible-contact cases, 2/7 improve and 1/7 worsens; 5/7 GT points fall in the marked contact region, while only 4/7 selected points do. That is not enough evidence to claim a model improvement.

## Stage 1 — resolve target inconsistencies

Review `val_305`, `val_489`, and `val_992` using the agreed flame-foot rule and the existing overlay. Record decisions in a new adjudication file; do not overwrite canonical annotations. Confirm whether the annotated point is the lowest visible flame pixel, the flame/fuel attachment, or another operational definition, then apply that definition consistently to ambiguous and multi-contact fires.

## Stage 2 — test a small contact-aware score on validation

Keep boxes and saved point candidates fixed. Add features that represent whether each candidate lies in/near the manually marked contact region, plus the existing confidence, candidate source, crop agreement, and distance from the V4 point. Compare:

1. V4 point;
2. frozen selector (margin 0.025);
3. contact-aware candidate ranking, with parameters selected only on the broader validation set.

Report MAE, median, P90, PCK@25, and PCK@50 on the same images, along with counts improved/worsened and a breakdown by visible/ambiguous/occluded status. Require no regression in PCK@50 and a repeatable improvement in median or PCK@25 before considering a new model. The 12-case contact audit is for diagnosis, not the tuning set.

## Stage 3 — only if ranking is insufficient

Train a small auxiliary head to predict a contact-region heatmap/visibility state, using adjudicated contact annotations. Keep the V4 detector and point model fixed initially so the experiment isolates the new supervision. Do not train until the label definition and enough consistent examples are available.

## Benchmark control

Gold-200 remains sealed for final evaluation. Do not tune candidate rules, select checkpoints, or change label policy based on Gold results. Preserve the frozen benchmark and checkpoint hashes in `freeze_manifest.json`.
