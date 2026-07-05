# Student Success Classification

An end-to-end, dependency-light multiclass classification project for predicting
whether a student will **Graduate**, **Drop out**, or remain **Enrolled**.

The project includes a deterministic stratified validation split, a standardized
nearest-centroid baseline implemented with NumPy, per-class metrics, tests, and
generation of a Kaggle-compatible submission file.

## Run

```powershell
python -m pip install -r requirements.txt
python src/student_success.py
python -m unittest discover -s tests -v
```

Outputs are written to `artifacts/metrics.json` and `artifacts/submission.csv`.
The original exploratory notebook is retained as `lab3-ady-hmt.ipynb`.
