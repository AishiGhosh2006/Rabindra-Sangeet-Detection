"""Shared helpers. clean() must stay identical to the notebook's clean()."""
import re, unicodedata
from pathlib import Path


def clean(t):
    t = unicodedata.normalize("NFC", str(t))
    t = t.replace("\\n", " ").replace("\n", " ")
    t = re.sub(r"[॥।|–—\-,;:!?\"'‘’“”()\[\]\.]", " ", t)
    t = re.sub(r"[0-9০-৯]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def dataset_files(data_dir):
    """The main Rabindra Sangeet .xlsx files in data/ (names containing 'rabindra' first)."""
    return sorted(Path(data_dir).glob("*.xlsx"), key=lambda p: ("rabindra" not in p.name.lower(), p.name.lower()))
