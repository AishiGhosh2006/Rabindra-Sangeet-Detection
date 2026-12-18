"""Trains the same model as the notebook and saves model/rabindrasangeet_model.joblib.
Needs the dataset .xlsx inside the data/ folder."""
import re, sys, unicodedata, joblib, pandas as pd
from pathlib import Path
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.model_selection import train_test_split
from textutil import clean, dataset_files

BASE = Path(__file__).parent

files = dataset_files(BASE / "data")
if not files:
    sys.exit("ERROR: put your dataset (Rabindra_Sangeet_Dataset_MODIFIED_over40.xlsx) inside the 'data' folder, then run again.")
raw = pd.read_excel(files[0], sheet_name=0).iloc[:, :6]
raw.columns = ["song_id", "title", "lyrics", "parjaay", "source", "status"]
df = raw[(raw.song_id != "song_id") & (raw.song_id != "UPTO THIS")].dropna(subset=["lyrics", "parjaay"]).copy()
lm = {"পূজা ও প্রার্থনা": "পূজা", "প্রেম ও প্রকৃতি": None}
df["label"] = df.parjaay.astype(str).str.strip().map(lambda x: lm.get(x, x))
df = df.dropna(subset=["label"])
c = df.label.value_counts()
df = df[df.label.isin(c[c >= 41].index)]
df["text"] = df.lyrics.map(clean)
df = df[df.text.str.len() > 0].drop_duplicates(subset="text")

X_tr, X_te, y_tr, y_te = train_test_split(df.text, df.label, test_size=0.2, stratify=df.label, random_state=42)
model = make_pipeline(
    TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2, max_features=200_000),
    LinearSVC(C=0.5, class_weight="balanced"))
model.fit(X_tr, y_tr)
print("test accuracy:", round((model.predict(X_te) == y_te).mean(), 3), "(notebook got 0.557)")
(BASE / "model").mkdir(exist_ok=True)
joblib.dump(model, BASE / "model" / "rabindrasangeet_model.joblib")
print("saved model")
