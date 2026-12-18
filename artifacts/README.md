# Service artifacts

The aggregate `summary.json` contains totals, grouped counts and validation results. The local batch also writes a fitted `selector.joblib`. Only load a trusted local model that matches the recorded digest. Model files stay outside Git and the Docker build context. Without a fitted selector, the service identifies its fixed-policy fallback.
