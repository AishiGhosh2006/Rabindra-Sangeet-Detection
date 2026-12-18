"""Stage 1: is this song Rabindra Sangeet at all?  Trained from a file of Tagore / non-Tagore songs."""
import json
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline

from textutil import dataset_files

MIN_PER_CLASS = 30


def parse_type(v):
    """1 = Tagore, 0 = not Tagore, None = unreadable."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    s = str(v).strip().lower()
    if s in ("1", "1.0", "yes", "y", "true", "t"):
        return 1
    if s in ("0", "0.0", "no", "n", "false", "f"):
        return 0
    neg = any(w in s for w in ("non", "not", "other", "নয়", "অন্য"))
    pos = any(w in s for w in ("tagore", "rabindra", "রবীন্দ্র"))
    if pos and not neg:
        return 1
    if neg:
        return 0
    return None


def newest_training_file(folder):
    files = [p for p in Path(folder).glob("*") if p.suffix.lower() in (".csv", ".xlsx", ".xls") and not p.name.startswith("~$")]
    return max(files, key=lambda p: p.stat().st_mtime) if files else None


def read_training_file(path):
    path = Path(path)
    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path, encoding="utf-8-sig")
    elif path.suffix.lower() in (".xlsx", ".xls"):
        xls = pd.ExcelFile(path)
        sheet = next((s for s in xls.sheet_names if s.strip().lower() == "songs"), xls.sheet_names[0])
        df = xls.parse(sheet)
    else:
        raise ValueError("Use a .csv or .xlsx file.")
    cols = {str(c).strip().lower(): c for c in df.columns}
    lyr = next((cols[k] for k in ("lyrics", "text", "lyric", "song") if k in cols), None)
    typ = next((cols[k] for k in ("type", "label", "class", "is_tagore", "tagore", "category") if k in cols), None)
    if lyr is None or typ is None:
        raise ValueError("The file needs a column named 'lyrics' and a column named 'type' (values: tagore / non_tagore). "
                         "Found columns: " + ", ".join(map(str, df.columns)))
    out = pd.DataFrame({"lyrics": df[lyr], "y": df[typ].map(parse_type)})
    out = out.dropna(subset=["lyrics"])
    skipped = int(out.y.isna().sum())
    return out.dropna(subset=["y"]).astype({"y": int}), skipped


def main_tagore_texts(data_dir, clean):
    """Cleaned lyrics of the main Rabindra Sangeet dataset (all count as Tagore)."""
    files = dataset_files(data_dir)
    if not files:
        return []
    raw = pd.read_excel(files[0], sheet_name=0).iloc[:, :3]
    raw.columns = ["song_id", "title", "lyrics"]
    raw = raw[(raw.song_id != "song_id") & (raw.song_id != "UPTO THIS")].dropna(subset=["lyrics"])
    return [t for t in (clean(x) for x in raw.lyrics) if t]


def _make():
    return make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2, max_features=200_000),
        LogisticRegression(C=10, max_iter=2000, class_weight="balanced"))


def train(upload_path, tagore_extra, clean, model_dir):
    df, skipped = read_training_file(upload_path)
    df["text"] = df.lyrics.map(clean)
    df = df[df.text.str.len() > 0]
    tag = set(df.text[df.y == 1]) | set(tagore_extra)
    non_all = set(df.text[df.y == 0])
    conflicts = len(non_all & tag)
    non = non_all - tag
    if len(non) < MIN_PER_CLASS:
        raise ValueError(f"Found only {len(non)} non-Tagore songs. Add more (at least {MIN_PER_CLASS}; 150 or more is recommended).")
    if len(tag) < MIN_PER_CLASS:
        raise ValueError("No Tagore songs found. Put the main Rabindra Sangeet dataset (.xlsx) in the data folder, "
                         "or add rows with type = tagore to your file.")
    tag, non = sorted(tag), sorted(non)
    X = np.array(tag + non, dtype=object)
    y = np.array([1] * len(tag) + [0] * len(non))

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    pred = _make().fit(Xtr, ytr).predict(Xte)
    p, r, f, s = precision_recall_fscore_support(yte, pred, labels=[1, 0], zero_division=0)
    cvp = cross_val_predict(_make(), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=42))
    final = _make().fit(X, y)

    wl = lambda arr: float(np.median([len(t.split()) for t in arr]))
    warnings = []
    if len(non) < 100:
        warnings.append(f"Only {len(non)} non-Tagore songs: results will be unreliable. 150 or more is recommended.")
    if len(tag) / len(non) > 4 or len(non) / len(tag) > 4:
        warnings.append("The two groups are very unbalanced in size.")
    lt, ln = wl(tag), wl(non)
    if max(lt, ln) / max(min(lt, ln), 1) > 2:
        warnings.append(f"Typical song length differs a lot (Tagore {lt:.0f} words vs non-Tagore {ln:.0f}). The detector may learn length instead of style.")
    if conflicts:
        warnings.append(f"{conflicts} songs were listed as non-Tagore but also appear in the Tagore data; they were ignored.")
    if skipped:
        warnings.append(f"{skipped} rows were skipped because the 'type' value was not understood.")

    meta = {
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "source_file": Path(upload_path).name,
        "n_tagore": len(tag), "n_non": len(non), "skipped": skipped, "conflicts": conflicts,
        "baseline": round(max(len(tag), len(non)) / len(y), 3),
        "holdout": {
            "n_test": int(len(yte)), "accuracy": round(float((pred == yte).mean()), 3),
            "tagore": {"precision": round(float(p[0]), 3), "recall": round(float(r[0]), 3), "f1": round(float(f[0]), 3), "support": int(s[0])},
            "non": {"precision": round(float(p[1]), 3), "recall": round(float(r[1]), 3), "f1": round(float(f[1]), 3), "support": int(s[1])},
            "confusion": confusion_matrix(yte, pred, labels=[1, 0]).tolist(),
        },
        "cv_accuracy": round(float((cvp == y).mean()), 3),
        "warnings": warnings,
    }
    model_dir = Path(model_dir)
    model_dir.mkdir(exist_ok=True)
    joblib.dump(final, model_dir / "tagore_detector.joblib")
    (model_dir / "detector_metrics.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta
