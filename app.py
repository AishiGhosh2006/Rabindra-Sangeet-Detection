"""Rabindra Sangeet Parjaay Classifier - Flask web app.

Loads the model trained in the notebook (model/rabindrasangeet_model.joblib).
Optional: put the dataset .xlsx in data/ to enable the Song Library.
"""
import io, json, math, os, re, unicodedata
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from werkzeug.utils import secure_filename
from flask import Flask, Response, jsonify, render_template, request
from sklearn.model_selection import train_test_split

BASE = Path(__file__).parent
MODEL_PATH = Path(os.environ.get("MODEL_PATH", BASE / "model" / "rabindrasangeet_model.joblib"))
DATA_DIR = Path(os.environ.get("DATA_DIR", BASE / "data"))
SEED = 42

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB uploads

ENGLISH = {"পূজা": "Puja", "প্রকৃতি": "Prakriti", "প্রেম": "Prem", "বিচিত্র": "Bichitra"}
METRICS = json.loads((DATA_DIR / "metrics.json").read_text(encoding="utf-8"))


from textutil import clean, dataset_files  # clean() is identical to the notebook's
import detector


# ---- model -------------------------------------------------------------------
if not MODEL_PATH.exists():
    raise SystemExit(f"Model not found at {MODEL_PATH}. Copy rabindrasangeet_model.joblib into the model/ folder.")
MODEL = joblib.load(MODEL_PATH)
CLASSES = list(MODEL.classes_)
VEC = MODEL.steps[0][1]
EST = MODEL.steps[-1][1]
try:
    FEATURE_NAMES = VEC.get_feature_names_out()
except Exception:
    FEATURE_NAMES = None


DET_PATH = MODEL_PATH.parent / "tagore_detector.joblib"
DET_META_PATH = MODEL_PATH.parent / "detector_metrics.json"
DET, DET_META = None, None


def load_detector():
    """Stage 1 model (Tagore or not). Optional: the site works without it."""
    global DET, DET_META
    DET, DET_META = None, None
    if DET_PATH.exists():
        try:
            DET = joblib.load(DET_PATH)
            DET_META = json.loads(DET_META_PATH.read_text(encoding="utf-8")) if DET_META_PATH.exists() else {}
        except Exception as exc:
            print("Detector disabled:", exc)
            DET, DET_META = None, None


load_detector()


def tagore_check(cleaned):
    if DET is None:
        return None
    p = float(DET.predict_proba([cleaned])[0][list(DET.classes_).index(1)])
    return {"probability": round(p, 3), "is_tagore": p >= 0.5, "uncertain": 0.35 <= p < 0.65}


def _scores(texts):
    """Relative scores per class (rows sum to 1). LinearSVC has no true probabilities."""
    X = VEC.transform(texts)
    if hasattr(EST, "predict_proba"):
        return EST.predict_proba(X), None
    d = EST.decision_function(X)
    z = d * 3.0
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True), d


def explain(cleaned, label, k=10):
    """Top n-grams pushing towards the predicted class (linear models only)."""
    if FEATURE_NAMES is None or not hasattr(EST, "coef_"):
        return []
    X = VEC.transform([cleaned])
    coef = EST.coef_[CLASSES.index(label)]
    row = X.multiply(coef).tocsr().getrow(0)
    pairs = sorted(zip(row.indices, row.data), key=lambda p: -p[1])
    out, seen = [], []
    for i, w in pairs:
        g = FEATURE_NAMES[i].strip()
        if w <= 0 or len(g) < 2 or any(g in s or s in g for s in seen):
            continue
        seen.append(g)
        out.append({"ngram": g, "weight": round(float(w), 4)})
        if len(out) >= k:
            break
    return out


def predict_text(raw):
    cleaned = clean(raw)
    warnings = []
    if len(cleaned) < 25:
        warnings.append("This text is very short. Paste a full song or at least a few lines for a meaningful result.")
    letters = [c for c in cleaned if c.isalpha()]
    if letters:
        bn = sum(1 for c in letters if "\u0980" <= c <= "\u09FF") / len(letters)
        if bn < 0.6:
            warnings.append("Most of this text is not Bengali script. The model was trained only on Bengali lyrics.")
    if not cleaned:
        return {"error": "Please paste some Bengali lyrics."}
    probs, dec = _scores([cleaned])
    p = probs[0]
    order = np.argsort(-p)
    label = CLASSES[order[0]]
    margin = float(p[order[0]] - p[order[1]])
    if margin < 0.12:
        warnings.append("Close call: the top two categories are almost tied. Treat this result as uncertain.")
    return {
        "label": label,
        "english": ENGLISH.get(label, label),
        "scores": [{"label": CLASSES[i], "english": ENGLISH.get(CLASSES[i], CLASSES[i]), "score": round(float(p[i]), 4)} for i in order],
        "close_call": margin < 0.12,
        "warnings": warnings,
        "ngrams": explain(cleaned, label),
        "chars": len(cleaned),
        "tagore": tagore_check(cleaned),
    }


# ---- song library (optional, needs the xlsx in data/) -----------------------
def build_library():
    files = dataset_files(DATA_DIR)
    if not files:
        return None
    raw = pd.read_excel(files[0], sheet_name=0)
    cols = ["song_id", "title", "lyrics", "parjaay", "source", "status"]
    raw = raw.iloc[:, :6].copy()
    raw.columns = cols[: raw.shape[1]]
    df = raw[(raw.song_id != "song_id") & (raw.song_id != "UPTO THIS")].dropna(subset=["lyrics", "parjaay"]).copy()
    label_map = {"পূজা ও প্রার্থনা": "পূজা", "প্রেম ও প্রকৃতি": None}
    df["label"] = df.parjaay.astype(str).str.strip().map(lambda x: label_map.get(x, x))
    df = df.dropna(subset=["label"])
    counts = df.label.value_counts()
    df = df[df.label.isin(counts[counts >= 41].index)]
    df["text"] = df.lyrics.map(clean)
    df = df[df.text.str.len() > 0].drop_duplicates(subset="text")
    # reproduce the notebook's 80/20 split so we can flag held-out songs
    _, X_te, _, _, _, id_te = train_test_split(df.text, df.label, df.song_id, test_size=0.2, stratify=df.label, random_state=SEED)
    test_ids = set(id_te)
    df["pred"] = MODEL.predict(df.text)
    df["split"] = df.song_id.map(lambda i: "test" if i in test_ids else "train")
    return df.reset_index(drop=True)


LIB = None
try:
    LIB = build_library()
except Exception as exc:  # the site still works without the library
    print("Library disabled:", exc)


# ---- indexes for the explore features (need the library) --------------------
LIB_X = None
DISTINCT = {}
N_CAT = {}
if LIB is not None:
    LIB_X = VEC.transform(LIB.text)                    # L2-normalised tf-idf rows
    LIB["tokens"] = LIB.text.map(lambda t: t.split())
    LIB["nwords"] = LIB.tokens.map(len)
    N_CAT = LIB.label.value_counts().to_dict()
    _df = {c: Counter() for c in N_CAT}
    for _toks, _lab in zip(LIB.tokens, LIB.label):
        _df[_lab].update(set(_toks))
    _tot = Counter()
    for _c in _df:
        _tot.update(_df[_c])
    _N = len(LIB)
    for _c in N_CAT:                                    # most distinctive words per category (log-odds)
        _rest = _N - N_CAT[_c]
        _sc = []
        for _w, _k in _df[_c].items():
            if len(_w) < 3 or _k < 8:
                continue
            _r = _tot[_w] - _k
            _lo = math.log((_k + .5) / (N_CAT[_c] - _k + .5)) - math.log((_r + .5) / (_rest - _r + .5))
            _sc.append((_lo, _w, _k))
        _sc.sort(reverse=True)
        DISTINCT[_c] = [{"word": w, "songs": k} for _, w, k in _sc[:12]]


def similar_to(text, k=5, exclude_id=None):
    """Closest library songs by shared character n-grams (cosine on the model's tf-idf)."""
    if LIB is None:
        return []
    cleaned = clean(text)
    v = VEC.transform([cleaned]) if cleaned else None
    if v is None or v.nnz == 0:
        return []
    sims = (LIB_X @ v.T).toarray().ravel()
    out = []
    for i in np.argsort(-sims):
        r = LIB.iloc[i]
        if exclude_id and r.song_id == exclude_id:
            continue
        if sims[i] <= 0:
            break
        out.append({"id": r.song_id, "title": r.title, "label": r.label, "english": ENGLISH.get(r.label, r.label),
                    "similarity": round(float(sims[i]), 3), "exact": bool(sims[i] >= 0.98)})
        if len(out) >= k:
            break
    return out


# ---- pages -------------------------------------------------------------------
@app.get("/")
def home():
    return render_template("index.html", has_lib=LIB is not None)


@app.get("/library")
def library():
    return render_template("library.html", has_lib=LIB is not None, classes=CLASSES, english=ENGLISH,
                           n=0 if LIB is None else len(LIB))


@app.get("/report")
def report():
    return render_template("report.html", m=METRICS, english=ENGLISH, det=DET_META if DET is not None else None)


@app.get("/explore")
def explore():
    return render_template("explore.html", has_lib=LIB is not None, classes=CLASSES, english=ENGLISH)


@app.get("/compare")
def compare_page():
    return render_template("compare.html", has_lib=LIB is not None)


@app.get("/quiz")
def quiz_page():
    return render_template("quiz.html", has_lib=LIB is not None, classes=CLASSES, english=ENGLISH)


@app.get("/about")
def about():
    return render_template("about.html")


@app.get("/batch")
def batch_page():
    return render_template("batch.html")


# ---- API ---------------------------------------------------------------------
@app.post("/api/predict")
def api_predict():
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    if len(text) > 20000:
        return jsonify(error="Text is too long (max 20,000 characters)."), 400
    res = predict_text(text)
    return (jsonify(res), 400) if "error" in res else jsonify(res)


@app.get("/api/songs")
def api_songs():
    if LIB is None:
        return jsonify(songs=[], total=0)
    q = (request.args.get("q") or "").strip()
    cat = request.args.get("cat") or ""
    only = request.args.get("only") or ""
    df = LIB
    if q:
        df = df[df.title.astype(str).str.contains(q, case=False, regex=False) | df.song_id.astype(str).str.contains(q, case=False, regex=False)]
    if cat:
        df = df[df.label == cat]
    if only == "test":
        df = df[df.split == "test"]
    elif only == "wrong":
        df = df[(df.split == "test") & (df.label != df.pred)]
    page = max(int(request.args.get("page", 1)), 1)
    per = 30
    sub = df.iloc[(page - 1) * per: page * per]
    songs = [{"id": r.song_id, "title": r.title, "label": r.label, "pred": r.pred, "split": r.split} for r in sub.itertuples()]
    return jsonify(songs=songs, total=int(len(df)), page=page, per=per)


@app.get("/api/song/<sid>")
def api_song(sid):
    if LIB is None:
        return jsonify(error="Library not available"), 404
    r = LIB[LIB.song_id == sid]
    if r.empty:
        return jsonify(error="Not found"), 404
    r = r.iloc[0]
    return jsonify(id=r.song_id, title=r.title, lyrics=str(r.lyrics).replace("\\n", "\n"), label=r.label, split=r.split,
                   result=predict_text(r.lyrics), similar=similar_to(r.lyrics, 6, exclude_id=r.song_id))


@app.get("/api/random")
def api_random():
    if LIB is None:
        return jsonify(error="Library not available"), 404
    r = LIB.sample(1).iloc[0]
    return jsonify(title=r.title, lyrics=str(r.lyrics).replace("\\n", "\n"))


@app.post("/batch")
def batch_run():
    f = request.files.get("file")
    if not f:
        return render_template("batch.html", error="Please choose a CSV file."), 400
    try:
        df = pd.read_csv(f, encoding="utf-8-sig")
    except Exception:
        return render_template("batch.html", error="Could not read that file. Use a UTF-8 CSV."), 400
    col = next((c for c in df.columns if str(c).strip().lower() in ("lyrics", "text")), None)
    if col is None:
        return render_template("batch.html", error="The CSV needs a column named 'lyrics'."), 400
    df = df.head(500).copy()
    cleaned = df[col].fillna("").map(clean)
    probs, _ = _scores(cleaned.tolist())
    idx = probs.argmax(axis=1)
    df["predicted_parjaay"] = [CLASSES[i] for i in idx]
    df["predicted_english"] = [ENGLISH.get(CLASSES[i], "") for i in idx]
    df["score"] = probs.max(axis=1).round(3)
    if DET is not None:
        pt = DET.predict_proba(cleaned.tolist())[:, list(DET.classes_).index(1)]
        df["tagore_probability"] = pt.round(3)
        df["looks_like_tagore"] = ["yes" if v >= 0.5 else "no" for v in pt]
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return Response("\ufeff" + buf.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=predictions.csv"})


def _need_lib():
    return jsonify(error="This feature needs the dataset .xlsx in the data/ folder."), 503


@app.post("/api/similar")
def api_similar():
    if LIB is None:
        return _need_lib()
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "")[:20000]
    if not clean(text):
        return jsonify(error="Please paste some lyrics."), 400
    return jsonify(songs=similar_to(text, min(int(data.get("k", 5)), 10)))


@app.get("/api/search")
def api_search():
    if LIB is None:
        return _need_lib()
    q = clean(request.args.get("q", ""))
    if len(q) < 2:
        return jsonify(error="Type at least 2 characters."), 400
    hits = []
    for r in LIB.itertuples():
        n = r.text.count(q)
        if n:
            hits.append((n, r))
    hits.sort(key=lambda h: -h[0])
    results = []
    for n, r in hits[:50]:
        i = r.text.find(q)
        s0, e0 = max(0, i - 35), min(len(r.text), i + len(q) + 35)
        results.append({"id": r.song_id, "title": r.title, "label": r.label, "count": n,
                        "before": r.text[s0:i], "match": q, "after": r.text[i + len(q):e0]})
    return jsonify(results=results, total=len(hits), query=q)


@app.get("/api/word")
def api_word():
    if LIB is None:
        return _need_lib()
    parts = clean(request.args.get("w", "")).split()
    if not parts:
        return jsonify(error="Type a Bengali word."), 400
    w = parts[0]
    has = LIB.tokens.map(lambda toks: any(t.startswith(w) for t in toks))
    per = []
    for c in CLASSES:
        n_c = int(N_CAT.get(c, 0))
        k = int((has & (LIB.label == c)).sum())
        per.append({"label": c, "english": ENGLISH.get(c, c), "songs": k, "of": n_c,
                    "percent": round(100 * k / n_c, 1) if n_c else 0})
    total = int(has.sum())
    lean = max(per, key=lambda p: p["percent"])["label"] if total >= 5 else None
    ex = LIB[has].head(8)
    return jsonify(word=w, total=total, per=per, lean=lean,
                   examples=[{"id": r.song_id, "title": r.title, "label": r.label} for r in ex.itertuples()])


@app.get("/api/stats")
def api_stats():
    if LIB is None:
        return _need_lib()
    cats = []
    for c in CLASSES:
        d = LIB[LIB.label == c]
        cats.append({"label": c, "english": ENGLISH.get(c, c), "songs": int(len(d)),
                     "avg_words": round(float(d.nwords.mean()), 1) if len(d) else 0,
                     "train": int((d.split == "train").sum()), "test": int((d.split == "test").sum()),
                     "distinct": DISTINCT.get(c, [])})
    edges = [0, 40, 80, 120, 160, 200, 10**9]
    names = ["<40", "40-79", "80-119", "120-159", "160-199", "200+"]
    hist = np.histogram(LIB.nwords, bins=edges)[0].tolist()
    vocab = len(set(t for toks in LIB.tokens for t in toks))
    return jsonify(songs=int(len(LIB)), vocab=vocab, avg_words=round(float(LIB.nwords.mean()), 1),
                   categories=cats, histogram=[{"bin": n, "songs": h} for n, h in zip(names, hist)])


@app.post("/api/compare")
def api_compare():
    data = request.get_json(silent=True) or {}
    a, b = (data.get("a") or "")[:20000], (data.get("b") or "")[:20000]
    ca, cb = clean(a), clean(b)
    if not ca or not cb:
        return jsonify(error="Please fill in both songs."), 400
    va, vb = VEC.transform([ca]), VEC.transform([cb])
    sim = float((va @ vb.T).toarray()[0, 0])
    shared = sorted({t for t in set(ca.split()) & set(cb.split()) if len(t) >= 3}, key=lambda t: (-len(t), t))[:15]
    verdict = "very similar" if sim >= 0.5 else "somewhat similar" if sim >= 0.25 else "mostly different"
    return jsonify(a=predict_text(a), b=predict_text(b), similarity=round(sim, 3), verdict=verdict, shared=shared)


@app.get("/api/quiz")
def api_quiz():
    if LIB is None:
        return _need_lib()
    seen = set(filter(None, (request.args.get("exclude") or "").split(",")))
    pool = LIB[LIB.split == "test"]
    fresh = pool[~pool.song_id.isin(seen)]
    r = (fresh if len(fresh) else pool).sample(1).iloc[0]
    lines = [l.strip() for l in str(r.lyrics).replace("\\n", "\n").split("\n") if l.strip()]
    return jsonify(id=r.song_id, lines=lines[:40], options=[{"label": c, "english": ENGLISH.get(c, c)} for c in CLASSES],
                   remaining=int(len(fresh)))


@app.post("/api/quiz/answer")
def api_quiz_answer():
    if LIB is None:
        return _need_lib()
    data = request.get_json(silent=True) or {}
    r = LIB[LIB.song_id == data.get("id")]
    if r.empty:
        return jsonify(error="Unknown song"), 404
    r = r.iloc[0]
    guess = data.get("guess")
    return jsonify(title=r.title, truth=r.label, truth_english=ENGLISH.get(r.label, r.label),
                   model=r.pred, model_english=ENGLISH.get(r.pred, r.pred),
                   you_correct=guess == r.label, model_correct=r.pred == r.label)


@app.get("/detector")
def detector_page():
    return render_template("detector.html", meta=DET_META if DET is not None else None, active=DET is not None,
                           has_main=LIB is not None)


@app.post("/api/detector/train")
def api_detector_train():
    f = request.files.get("file")
    if not f or not f.filename:
        return jsonify(error="Please choose a .csv or .xlsx file."), 400
    ext = Path(f.filename).suffix.lower()
    if ext not in (".csv", ".xlsx", ".xls"):
        return jsonify(error="Use a .csv or .xlsx file."), 400
    folder = DATA_DIR / "detector"
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("uploaded_detector_data.*"):
        old.unlink()
    path = folder / ("uploaded_detector_data" + ext)
    f.save(path)
    try:
        meta = detector.train(path, detector.main_tagore_texts(DATA_DIR, clean), clean, MODEL_PATH.parent)
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    except Exception as exc:
        return jsonify(error="Training failed: " + str(exc)), 500
    load_detector()
    return jsonify(ok=True, meta=meta)


@app.post("/api/detector/remove")
def api_detector_remove():
    for p in (DET_PATH, DET_META_PATH):
        if p.exists():
            p.unlink()
    load_detector()
    return jsonify(ok=True)


@app.get("/detector/template.csv")
def detector_template_csv():
    body = "\ufefftitle,lyrics,type\n"
    return Response(body, mimetype="text/csv", headers={"Content-Disposition": "attachment; filename=detector_template.csv"})


@app.get("/detector/template.xlsx")
def detector_template_xlsx():
    from openpyxl import Workbook
    wb = Workbook()
    ws = wb.active
    ws.title = "songs"
    ws.append(["title", "lyrics", "type"])
    ws.column_dimensions["B"].width = 80
    info = wb.create_sheet("instructions")
    for line in ["Fill the 'songs' sheet, one song per row.",
                 "title: optional.",
                 "lyrics: the full song text (Bengali).",
                 "type: write  tagore  for Rabindra Sangeet, or  non_tagore  for any other song.",
                 "Rows with type = tagore are optional: the main dataset is already counted as Tagore.",
                 "Add at least 30 non-Tagore songs (150 or more is much better, from different composers and styles).",
                 "Save, then upload the file on the website's Detector page."]:
        info.append([line])
    info.column_dimensions["A"].width = 110
    buf = io.BytesIO()
    wb.save(buf)
    return Response(buf.getvalue(), mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    headers={"Content-Disposition": "attachment; filename=detector_template.xlsx"})


@app.get("/api/health")
def health():
    return jsonify(ok=True, classes=CLASSES, library=None if LIB is None else len(LIB), detector=DET is not None)


if __name__ == "__main__":
    app.run(debug=True, port=5000)
