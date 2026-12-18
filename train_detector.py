"""Trains the Tagore / non-Tagore detector from the newest file in data/detector/ (.csv or .xlsx)."""
import sys
from pathlib import Path
import detector
from textutil import clean

BASE = Path(__file__).parent
folder = BASE / "data" / "detector"
folder.mkdir(parents=True, exist_ok=True)
f = detector.newest_training_file(folder)
if f is None:
    print("No detector file found in data/detector (optional). Skipping: the site will work without it.")
    sys.exit(0)
try:
    m = detector.train(f, detector.main_tagore_texts(BASE / "data", clean), clean, BASE / "model")
except ValueError as e:
    sys.exit("ERROR: " + str(e))
print(f"Trained on {m['n_tagore']} Tagore + {m['n_non']} non-Tagore songs from {m['source_file']}")
print("Hold-out accuracy:", m["holdout"]["accuracy"], "| 5-fold CV accuracy:", m["cv_accuracy"], "| baseline:", m["baseline"])
for w in m["warnings"]:
    print("WARNING:", w)
print("saved model/tagore_detector.joblib")
