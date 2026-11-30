# Research results

Curated evidence for Med-AGCNet V2. See [statistical report](REPORT.md) for methods, results and limitations.

- `tables/`: aggregate formal test/validation, pilot validation, statistical comparisons, calibration, complexity and fusion summaries. Pilot results use the original split and are not interchangeable with formal results.
- `figures/`: nine publication figures in PNG and SVG. Figure 08 uses pilot validation; other performance plots use the formal results.
- `study_scope.json`: original training closeout record (before final test inference). Its `test_evaluated: false` is historical; final test evaluation was completed for 12 models, as reported in REPORT.md.

The formal study completed 12 of 100 planned runs, all at seed 42. The post-test statistical analyses are exploratory and image-level; external and patient-level validation remain unavailable. This is not a clinically validated system.

No raw medical images, per-image predictions, private manuscript, checkpoints or machine-specific paths are included. Training timing fields were excluded from the pilot/formal tables because interrupted wall-clock measurements are not suitable for speed comparisons.
