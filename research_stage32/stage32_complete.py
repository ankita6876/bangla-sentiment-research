# ============================================================
# STAGE 32 — SENTIMENT-SPECIFIC TRANSFER LEARNING
# STEPS 441–450
# ONE COMPLETE CELL
# NO GOOGLE DRIVE / NO MANUAL FILE SAVING
# ============================================================

import os
import re
import gc
import sys
import json
import math
import time
import random
import shutil
import hashlib
import getpass
import zipfile
import subprocess
import unicodedata
from pathlib import Path

import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import (
    accuracy_score, f1_score,
    precision_score, recall_score,
    confusion_matrix
)
from scipy.stats import binomtest

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup
)

from huggingface_hub import HfApi, hf_hub_download

START = time.time()

WORK = Path("/kaggle/working")
ROOT = WORK / "sentiment_research_stage32"

REC = ROOT / "recovery"
TABLE = ROOT / "tables"
FIG = ROOT / "figures"
AUDIT = ROOT / "audit"
PRED = ROOT / "private_predictions"
CKPT = ROOT / "checkpoints"

for p in [ROOT, REC, TABLE, FIG, AUDIT, PRED, CKPT]:
    p.mkdir(parents=True, exist_ok=True)

OWNER = "ankita6876"
PRIVATE = "bangla-sentiment-research-artifacts"
PUBLIC = "bangla-sentiment-research"
BRANCH = "research/reconstruction-20261127-080232"

TAG = "stage32-sentiment-adaptation-v1"

API = f"https://api.github.com/repos/{OWNER}/{PRIVATE}"

def section(title):
    print("\n" + "=" * 90)
    print(title)
    print("=" * 90)

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()

def text_hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

def save_json(path, obj):
    Path(path).write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8"
    )

def save_table(df, name):
    df.to_csv(TABLE / f"{name}.csv", index=False)
    (TABLE / f"{name}.tex").write_text(
        df.to_latex(index=False, float_format="%.6f"),
        encoding="utf-8"
    )

def normalize(text):
    text = unicodedata.normalize("NFC", str(text))
    text = re.sub(r"[\u200b\u200c\u200d\u2060\ufeff]", "", text)
    return re.sub(r"\s+", " ", text).strip().casefold()

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

# ============================================================
# STEP 441 — ENVIRONMENT AND AUTHENTICATION
# ============================================================

section("STEP 441 — ENVIRONMENT AND AUTHENTICATION")

require(torch.cuda.is_available(), "Enable Kaggle GPU.")

DEVICE = torch.device("cuda:0")

print("GPU:", torch.cuda.get_device_name(0))
print("GPU count:", torch.cuda.device_count())
print("PyTorch:", torch.__version__)
print("Free disk GiB:", shutil.disk_usage(WORK).free / 2**30)

try:
    from normalizer import normalize as bn_normalize
except ImportError:
    subprocess.check_call([
        sys.executable, "-m", "pip", "install", "-q",
        "git+https://github.com/csebuetnlp/normalizer"
    ])
    from normalizer import normalize as bn_normalize

TOKEN32 = globals().get("TOKEN31")

if not isinstance(TOKEN32, str) or not TOKEN32:
    TOKEN32 = getpass.getpass("Enter working GitHub token: ").strip()

SESSION32 = requests.Session()
SESSION32.headers.update({
    "Authorization": f"Bearer {TOKEN32}",
    "Accept": "application/vnd.github+json",
    "X-GitHub-Api-Version": "2022-11-28"
})

def api(method, url, **kwargs):
    response = SESSION32.request(
        method, url, timeout=120, **kwargs
    )
    if not response.ok:
        raise RuntimeError(
            f"GitHub HTTP {response.status_code}: "
            + response.text[:300].replace(TOKEN32, "[REDACTED]")
        )
    return response

api("GET", "https://api.github.com/user")

require(
    api("GET", API).json()["private"],
    "Artifact repository must be private."
)

def paginate(url):
    result = []
    page = 1
    while True:
        batch = api(
            "GET", url,
            params={"per_page": 100, "page": page}
        ).json()
        result.extend(batch)
        if len(batch) < 100:
            return result
        page += 1

def release_assets(tag):
    release = api("GET", f"{API}/releases/tags/{tag}").json()
    return paginate(f"{API}/releases/{release['id']}/assets")

def recover(tag, prefix, suffix):
    matches = [
        a for a in release_assets(tag)
        if a["name"].startswith(prefix)
        and a["name"].endswith(suffix)
    ]

    require(len(matches) == 1, f"Ambiguous asset: {prefix}")

    a = matches[0]
    digest = a.get("digest") or ""

    require(digest.startswith("sha256:"), "Remote digest unavailable.")

    expected = digest.split(":", 1)[1]
    folder = REC / tag
    folder.mkdir(exist_ok=True)

    path = folder / a["name"]

    if path.exists() and sha(path) == expected:
        print("Verified local:", path.name)
        return path

    tmp = path.with_suffix(path.suffix + ".partial")

    with SESSION32.get(
        a["url"],
        headers={"Accept": "application/octet-stream"},
        stream=True,
        timeout=(30, 900)
    ) as response:
        response.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in response.iter_content(1048576):
                if chunk:
                    f.write(chunk)

    require(tmp.stat().st_size == a["size"], "Size mismatch.")
    require(sha(tmp) == expected, "SHA256 mismatch.")

    tmp.replace(path)
    print("Recovered:", path.name)
    return path

existing = SESSION32.get(
    f"{API}/releases/tags/{TAG}", timeout=60
)

if existing.status_code == 404:
    RELEASE = api(
        "POST", f"{API}/releases",
        json={
            "tag_name": TAG,
            "name": "Stage 32 sentiment-specific adaptation",
            "draft": False,
            "prerelease": True,
            "body": "Development-only controlled transfer-learning pilot."
        }
    ).json()
else:
    existing.raise_for_status()
    RELEASE = existing.json()

REMOTE = {
    a["name"]: a
    for a in paginate(f"{API}/releases/{RELEASE['id']}/assets")
}

def upload(path):
    path = Path(path)
    digest = sha(path)
    name = f"{path.stem}_{digest[:12]}{path.suffix}"

    if name not in REMOTE:
        with open(path, "rb") as f:
            response = SESSION32.post(
                RELEASE["upload_url"].split("{")[0],
                params={"name": name},
                headers={"Content-Type": "application/octet-stream"},
                data=f,
                timeout=(30, 1800)
            )
            response.raise_for_status()
            REMOTE[name] = response.json()

    verified = api("GET", REMOTE[name]["url"]).json()

    require(
        verified.get("digest") == f"sha256:{digest}",
        f"Remote digest mismatch: {name}"
    )
    require(
        verified["size"] == path.stat().st_size,
        f"Remote size mismatch: {name}"
    )

    REMOTE[name] = verified
    print("Remote verified:", name)
    return name

SOURCE = ROOT / "stage32_complete.py"

source_candidates = [
    s for s in get_ipython().user_ns.get("In", [])
    if isinstance(s, str)
    and "STEP 441 — ENVIRONMENT AND AUTHENTICATION" in s
    and "STEP 450 — FINAL BACKUP" in s
    and len(s) > 10000
]

require(bool(source_candidates), "Complete source unavailable.")

SOURCE.write_text(source_candidates[-1], encoding="utf-8")
upload(SOURCE)

print("Authentication and backup: PASS")

# ============================================================
# STEP 442 — DATASET DISCOVERY AND PROVENANCE
# ============================================================

section("STEP 442 — DATASET DISCOVERY AND PROVENANCE")

HF = HfApi()

AUX_ID = "nahid-hub/BLUGE-bengali-sentiment-classification"

MODEL_ID = "csebuetnlp/banglabert"
MODEL_REV = "9ce791f330578f50da6bc52b54205166fb5d1c8c"

# Pin dataset versions before loading.

dataset_info = HF.dataset_info(AUX_ID)
AUX_REV = dataset_info.sha

card = dataset_info.card_data

license_value = getattr(card, "license", None)

require(
    license_value == "cc-by-4.0"
    or (
        isinstance(license_value, list)
        and "cc-by-4.0" in license_value
    ),
    f"Unexpected dataset license: {license_value}"
)

readme_path = hf_hub_download(
    repo_id=AUX_ID,
    filename="README.md",
    repo_type="dataset",
    revision=AUX_REV
)

README = Path(readme_path).read_text(
    encoding="utf-8", errors="replace"
)

(AUDIT / "bluge_dataset_card.md").write_text(
    README, encoding="utf-8"
)

PROVENANCE = {
    "dataset": AUX_ID,
    "revision": AUX_REV,
    "declared_license": license_value,
    "dataset_url": f"https://huggingface.co/datasets/{AUX_ID}",
    "paper_doi": "10.1109/ACCESS.2026.3701520",
    "source_components": "Merged existing corpora and new annotations",
    "source_component_attribution_complete": False,
    "usage": "Exploratory academic research",
    "raw_redistribution": False,
    "label_mapping": {
        "0": "neutral",
        "1": "positive",
        "2": "negative"
    },
    "official_train_only": True
}

save_json(AUDIT / "stage32_provenance.json", PROVENANCE)
upload(AUDIT / "stage32_provenance.json")
upload(AUDIT / "bluge_dataset_card.md")

print("Dataset:", AUX_ID)
print("Revision:", AUX_REV)
print("Declared license:", license_value)

# ============================================================
# STEP 443 — RECOVER LOCKED BECS DATA
# ============================================================

section("STEP 443 — RECOVER LOCKED BECS DATA")

PACKAGE = recover(
    "stage6b-locked-baselines-v1",
    "stage6b_reproducibility_package",
    ".zip"
)

PART = REC / "partitions"
PART.mkdir(exist_ok=True)

with zipfile.ZipFile(PACKAGE) as z:
    for member in z.infolist():
        filename = Path(member.filename).name
        if filename in {"seed42_train.csv", "seed42_val.csv"}:
            (PART / filename).write_bytes(z.read(member))

RAW_SHA = (
    "4580950af06bbfbe5bd79e20957b63a2ed"
    "122af2a6a3e685b10576d3f70241c5"
)

raw_paths = [
    p for p in Path("/kaggle/input").rglob("*.csv")
    if "becs" in p.name.lower()
]

raw_paths = [p for p in raw_paths if sha(p) == RAW_SHA]

require(bool(raw_paths), "Original BECS dataset unavailable.")

RAW = pd.read_csv(raw_paths[0])
require(len(RAW) == 15584, "Raw dataset count mismatch.")

LABEL_MAP = {
    "negative": 0,
    "neutral": 1,
    "positive": 2
}

def recover_partition(name):
    df = pd.read_csv(
        PART / f"seed42_{name}.csv"
    ).sort_values("partition_order").reset_index(drop=True)

    rows = RAW.iloc[
        df.raw_row_id.to_numpy(int)
    ].reset_index(drop=True)

    df["text_norm"] = rows.Bangla.map(normalize)
    df["model_text"] = df.text_norm.map(bn_normalize)

    df["label_id"] = (
        rows.Label.astype(str).str.strip().str.lower()
        .map(LABEL_MAP)
    )

    require(df.label_id.notna().all(), "Unknown BECS label.")

    require(
        np.array_equal(
            df.text_norm.map(text_hash).to_numpy(str),
            df.sample_id.to_numpy(str)
        ),
        "Sample identity mismatch."
    )

    archived = df.Label.astype(str).str.strip().str.lower()

    if set(archived).issubset(LABEL_MAP):
        archived = archived.map(LABEL_MAP).to_numpy(int)
    else:
        archived = pd.to_numeric(archived).to_numpy(int)

    require(
        np.array_equal(archived, df.label_id.to_numpy(int)),
        "Archived labels mismatch."
    )

    return df

TRAIN = recover_partition("train")
VAL = recover_partition("val")

require(len(TRAIN) == 9204, "Train count mismatch.")
require(len(VAL) == 1840, "Validation count mismatch.")

require(
    not set(TRAIN.group_id) & set(VAL.group_id),
    "Group leakage."
)

require(
    not set(TRAIN.model_text) & set(VAL.model_text),
    "Normalization leakage."
)

YVA = VAL.label_id.to_numpy(np.int64)

print("BECS train:", len(TRAIN))
print("BECS validation:", len(VAL))

# ============================================================
# STEP 444 — ACQUIRE ADDITIONAL TRAINING SUPERVISION
# ============================================================

section("STEP 444 — ACQUIRE ADDITIONAL TRAINING SUPERVISION")

def load_hf_tables(repo_id, revision, split=None):

    files = HF.list_repo_files(
        repo_id,
        repo_type="dataset",
        revision=revision
    )

    candidates = [
        f for f in files
        if f.lower().endswith((".csv", ".parquet"))
    ]

    if split is not None:
        candidates = [
            f for f in candidates
            if re.search(
                rf"(^|[/_.-]){split}([/_.-]|$)",
                f.lower()
            )
        ]

    require(bool(candidates), f"No data files: {repo_id}/{split}")

    frames = []
    manifest = []

    for filename in sorted(candidates):
        path = Path(hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            repo_type="dataset",
            revision=revision
        ))

        if filename.lower().endswith(".parquet"):
            df = pd.read_parquet(path)
        else:
            df = pd.read_csv(path)

        frames.append(df)

        manifest.append({
            "repo": repo_id,
            "revision": revision,
            "file": filename,
            "sha256": sha(path),
            "rows": len(df)
        })

    return pd.concat(frames, ignore_index=True), manifest

AUX_RAW, AUX_MANIFEST = load_hf_tables(
    AUX_ID, AUX_REV, split="train"
)

require(
    {"text", "label"}.issubset(AUX_RAW.columns),
    f"Unexpected BLUGE columns: {AUX_RAW.columns.tolist()}"
)

require(
    len(AUX_RAW) == 17836,
    f"Unexpected official training count: {len(AUX_RAW)}"
)

AUX = AUX_RAW[["text", "label"]].copy()

AUX = AUX.dropna(subset=["text", "label"])

# BLUGE: 0 neutral, 1 positive, 2 negative.
# BECS: 0 negative, 1 neutral, 2 positive.

AUX_MAP = {0: 1, 1: 2, 2: 0}

AUX["label_id"] = pd.to_numeric(
    AUX.label, errors="coerce"
).map(AUX_MAP)

require(AUX.label_id.notna().all(), "Unknown BLUGE label.")

AUX["label_id"] = AUX.label_id.astype(int)

AUX["text_norm"] = AUX.text.map(normalize)
AUX = AUX[AUX.text_norm.str.len() > 0].copy()

AUX["model_text"] = AUX.text_norm.map(bn_normalize)

AUX = AUX[AUX.model_text.str.strip().str.len() > 0].copy()

conflicting = (
    AUX.groupby("model_text").label_id.nunique()
)

conflicting = set(conflicting[conflicting > 1].index)

conflict_removed = int(
    AUX.model_text.isin(conflicting).sum()
)

AUX = AUX[~AUX.model_text.isin(conflicting)].copy()

before_dedup = len(AUX)

AUX = AUX.drop_duplicates(
    subset="model_text"
).reset_index(drop=True)

duplicate_removed = before_dedup - len(AUX)

print("Official auxiliary train:", len(AUX_RAW))
print("Conflicting rows removed:", conflict_removed)
print("Duplicate rows removed:", duplicate_removed)
print("Cleaned auxiliary rows:", len(AUX))

# ============================================================
# STEP 445 — CONTAMINATION SCREENING
# ============================================================

section("STEP 445 — CONTAMINATION SCREENING")

# Use ALL original BECS texts as an exclusion corpus.
# Also exclude overlap with all original external texts.
# No held-out labels are used for model fitting or selection.

PROTECTED = {
    "BECS_all": RAW.Bangla.dropna().map(normalize).tolist()
}

EXTERNAL_MANIFEST = []

EXTERNAL_SPECS = [
    ("SentNoB", "khondoker/SentNoB", "Data"),
    ("SentiGOLD", "SayedShaun/sentigold", "Text")
]

for name, repo, text_col in EXTERNAL_SPECS:

    revision = HF.dataset_info(repo).sha

    df, manifest = load_hf_tables(repo, revision)

    require(
        text_col in df.columns,
        f"Unexpected external schema: {name}"
    )

    PROTECTED[name] = (
        df[text_col].dropna().map(normalize).tolist()
    )

    EXTERNAL_MANIFEST.extend(manifest)

    print(
        "Protected corpus:", name,
        "| rows:", len(PROTECTED[name])
    )

    del df
    gc.collect()

require(
    len(PROTECTED["SentNoB"]) == 15728,
    "SentNoB source count changed; inspect before training."
)

require(
    len(PROTECTED["SentiGOLD"]) == 70000,
    "SentiGOLD source count changed; inspect before training."
)

# Exact normalized and official-normalized exclusion.

protected_texts = sorted({
    text
    for texts in PROTECTED.values()
    for text in texts
    if text
})

protected_set = set(protected_texts)

protected_official = {
    bn_normalize(text) for text in protected_texts
}

exact_mask = (
    AUX.text_norm.isin(protected_set)
    | AUX.model_text.isin(protected_official)
)

exact_removed = int(exact_mask.sum())

AUX = AUX[~exact_mask].reset_index(drop=True)

print("Exact overlap removed:", exact_removed)

# Character n-gram near-duplicate exclusion.
# Vectorizer fit on protected text only for this audit.
# It is never used as a model input.

protected_official = sorted({
    t for t in protected_official if t.strip()
})

VECT = TfidfVectorizer(
    analyzer="char",
    ngram_range=(3, 5),
    min_df=1,
    max_features=150000,
    dtype=np.float32,
    norm="l2"
)

XP = VECT.fit_transform(protected_official)
XA = VECT.transform(AUX.model_text.tolist())

zero_mask = np.asarray(
    XA.getnnz(axis=1) == 0
).ravel()

nearest_similarity = np.zeros(len(AUX), dtype=np.float32)

# Sparse blockwise multiplication avoids constructing
# the complete auxiliary-by-protected dense matrix.

BLOCK = 64
PROTECTED_BLOCK = 8192

for start in range(0, len(AUX), BLOCK):

    stop = min(start + BLOCK, len(AUX))

    query = XA[start:stop]

    maximum = np.zeros(stop - start, dtype=np.float32)

    for pstart in range(0, XP.shape[0], PROTECTED_BLOCK):

        pend = min(pstart + PROTECTED_BLOCK, XP.shape[0])

        similarity = query @ XP[pstart:pend].T

        local_max = similarity.max(axis=1).toarray().ravel()

        maximum = np.maximum(maximum, local_max)

    nearest_similarity[start:stop] = maximum

    if start % 1024 == 0:
        print(
            f"Near-duplicate audit: {stop}/{len(AUX)}"
        )

near_mask = nearest_similarity >= 0.90 - 1e-7

near_removed = int(near_mask.sum())
zero_removed = int((zero_mask & ~near_mask).sum())

AUX["nearest_protected_similarity"] = nearest_similarity

AUX = AUX[
    ~(near_mask | zero_mask)
].reset_index(drop=True)

del XP, XA, VECT
gc.collect()

# Additional token-level screening.

MAXLEN = 96

TOKENIZER = AutoTokenizer.from_pretrained(
    MODEL_ID, revision=MODEL_REV
)

def token_keys(texts, batch_size=512):

    keys = []

    texts = list(texts)

    for start in range(0, len(texts), batch_size):

        encoded = TOKENIZER(
            texts[start:start + batch_size],
            truncation=True,
            max_length=MAXLEN,
            padding="max_length",
            return_tensors="np"
        )["input_ids"]

        keys.extend([
            hashlib.sha256(
                row.astype(np.int32).tobytes()
            ).hexdigest()
            for row in encoded
        ])

    return keys

protected_tokens = set(
    token_keys(protected_official)
)

AUX["token_hash"] = token_keys(AUX.model_text)

token_overlap = AUX.token_hash.isin(protected_tokens)

token_removed = int(token_overlap.sum())

AUX = AUX[~token_overlap].copy()

token_conflicts = (
    AUX.groupby("token_hash").label_id.nunique()
)

token_conflicts = set(
    token_conflicts[token_conflicts > 1].index
)

token_conflict_removed = int(
    AUX.token_hash.isin(token_conflicts).sum()
)

AUX = AUX[
    ~AUX.token_hash.isin(token_conflicts)
].copy()

before = len(AUX)

AUX = AUX.drop_duplicates("token_hash").reset_index(drop=True)

token_duplicate_removed = before - len(AUX)

require(
    not set(AUX.token_hash) & protected_tokens,
    "Residual token overlap."
)

require(
    not set(AUX.model_text) & set(protected_official),
    "Residual exact overlap."
)

AUX["sample_id"] = AUX.text_norm.map(text_hash)

AUDIT_COUNTS = {
    "official_training_rows": len(AUX_RAW),
    "conflicting_rows_removed": conflict_removed,
    "normalized_duplicates_removed": duplicate_removed,
    "exact_protected_overlap_removed": exact_removed,
    "near_protected_overlap_removed": near_removed,
    "zero_feature_rows_removed": zero_removed,
    "token_overlap_removed": token_removed,
    "token_conflict_removed": token_conflict_removed,
    "token_duplicate_removed": token_duplicate_removed,
    "final_auxiliary_rows": len(AUX),
    "near_duplicate_threshold": 0.90,
    "protected_corpora": {
        name: len(texts)
        for name, texts in PROTECTED.items()
    },
    "heldout_labels_used_for_training": False
}

save_json(AUDIT / "stage32_contamination_audit.json", AUDIT_COUNTS)

save_json(
    AUDIT / "stage32_dataset_manifest.json",
    AUX_MANIFEST + EXTERNAL_MANIFEST
)

upload(AUDIT / "stage32_contamination_audit.json")
upload(AUDIT / "stage32_dataset_manifest.json")

print(json.dumps(AUDIT_COUNTS, indent=2))

require(len(AUX) >= 1500, "Insufficient clean auxiliary supervision.")

require(
    AUX.label_id.value_counts().min() >= 200
    and AUX.label_id.nunique() == 3,
    "Insufficient class coverage."
)

# Private membership only: no raw source sentences.

MEMBERSHIP = AUDIT / "stage32_auxiliary_membership.csv"

AUX[[
    "sample_id",
    "label_id",
    "token_hash",
    "nearest_protected_similarity"
]].to_csv(MEMBERSHIP, index=False)

upload(MEMBERSHIP)

# ============================================================
# STEP 446 — CONSTRUCT TRAINING CORPUS AND LOCK PROTOCOL
# ============================================================

section("STEP 446 — TRAINING CORPUS AND PROTOCOL")

SEED = 42
MICRO = 16
ACCUM = 2
LR = 2e-5
WD = 0.01

AUX_EPOCHS = 2
TARGET_EPOCHS = 4
JOINT_EPOCHS = 4

# Bound compute cost while preserving class coverage.

MAX_AUX = 18000

if len(AUX) > MAX_AUX:

    parts = []

    for label, subset in AUX.groupby("label_id"):

        n = min(
            len(subset),
            int(MAX_AUX * len(subset) / len(AUX))
        )

        parts.append(
            subset.sample(n=n, random_state=SEED)
        )

    AUX = pd.concat(parts, ignore_index=True)

AUX = AUX.sort_values("sample_id").reset_index(drop=True)

CORPUS_DF = pd.DataFrame([
    {
        "corpus": name,
        "samples": len(df),
        "negative": int((df.label_id == 0).sum()),
        "neutral": int((df.label_id == 1).sum()),
        "positive": int((df.label_id == 2).sum())
    }
    for name, df in [
        ("BECS train", TRAIN),
        ("BECS validation", VAL),
        ("BLUGE screened train", AUX)
    ]
])

save_table(CORPUS_DF, "stage32_corpus_distribution")

print(CORPUS_DF.to_string(index=False))

PROTOCOL = {
    "stage": 32,
    "seed": SEED,
    "model": MODEL_ID,
    "model_revision": MODEL_REV,
    "auxiliary_dataset": AUX_ID,
    "auxiliary_revision": AUX_REV,
    "auxiliary_membership_hash": text_hash(
        "\n".join(
            AUX.sample_id.astype(str)
            + ":"
            + AUX.label_id.astype(str)
        )
    ),
    "train_membership_sha256": sha(PART / "seed42_train.csv"),
    "val_membership_sha256": sha(PART / "seed42_val.csv"),
    "source_sha256": sha(SOURCE),
    "max_length": MAXLEN,
    "microbatch": MICRO,
    "accumulation": ACCUM,
    "lr": LR,
    "weight_decay": WD,
    "auxiliary_epochs": AUX_EPOCHS,
    "target_epochs": TARGET_EPOCHS,
    "joint_epochs": JOINT_EPOCHS,
    "selection": "fixed_final_epoch",
    "development_only": True,
    "test_evaluation": False,
    "external_evaluation": False
}

CONFIG_HASH = text_hash(
    json.dumps(PROTOCOL, sort_keys=True)
)

PROTOCOL["config_hash"] = CONFIG_HASH

PROTOCOL_PATH = AUDIT / "stage32_protocol.json"

save_json(PROTOCOL_PATH, PROTOCOL)
upload(PROTOCOL_PATH)

def tokenize_dataframe(df):

    encoded = TOKENIZER(
        df.model_text.tolist(),
        max_length=MAXLEN,
        truncation=True,
        padding="max_length",
        return_tensors="pt"
    )

    encoded = dict(encoded)

    encoded["labels"] = torch.tensor(
        df.label_id.to_numpy(np.int64),
        dtype=torch.long
    )

    return encoded

TRTOK = tokenize_dataframe(TRAIN)
VATOK = tokenize_dataframe(VAL)
AUXTOK = tokenize_dataframe(AUX)

JOINTTOK = {
    key: torch.cat([TRTOK[key], AUXTOK[key]], dim=0)
    for key in TRTOK
}

def encoded_hashes(encoded):
    return {
        hashlib.sha256(
            row.numpy().astype(np.int32).tobytes()
        ).hexdigest()
        for row in encoded["input_ids"]
    }

require(
    not encoded_hashes(JOINTTOK) & encoded_hashes(VATOK),
    "Training-validation token overlap."
)

# ============================================================
# STEP 447 — TRAINING AND METRICS ENGINE
# ============================================================

section("STEP 447 — TRAINING ENGINE")

def metrics(y, p):

    p = np.asarray(p, dtype=np.float64)

    p = np.clip(p, 1e-12, 1)
    p /= p.sum(axis=1, keepdims=True)

    pred = p.argmax(axis=1)

    classes = f1_score(
        y, pred,
        labels=[0, 1, 2],
        average=None,
        zero_division=0
    )

    confidence = p.max(axis=1)
    correct = pred == y

    bins = np.minimum(
        (confidence * 15).astype(int), 14
    )

    ece = 0.0

    for b in range(15):
        mask = bins == b
        if mask.any():
            ece += mask.mean() * abs(
                correct[mask].mean() - confidence[mask].mean()
            )

    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(classes.mean()),
        "macro_precision": float(
            precision_score(
                y, pred, labels=[0, 1, 2],
                average="macro", zero_division=0
            )
        ),
        "macro_recall": float(
            recall_score(
                y, pred, labels=[0, 1, 2],
                average="macro", zero_division=0
            )
        ),
        "negative_f1": float(classes[0]),
        "neutral_f1": float(classes[1]),
        "positive_f1": float(classes[2]),
        "nll": float(-np.log(p[np.arange(len(y)), y]).mean()),
        "brier": float(((p - np.eye(3)[y])**2).sum(axis=1).mean()),
        "ece": float(ece)
    }

def fresh_model():

    seed_everything(SEED)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID,
        revision=MODEL_REV,
        num_labels=3
    ).float().to(DEVICE)

    require(
        all(
            p.dtype == torch.float32
            for p in model.parameters()
            if p.requires_grad
        ),
        "Trainable parameters must be FP32."
    )

    return model

def make_batch(tokens, indices):

    indices = torch.as_tensor(indices, dtype=torch.long)

    return {
        key: value[indices].to(DEVICE)
        for key, value in tokens.items()
    }

@torch.no_grad()
def evaluate(model):

    model.eval()
    logits = []

    for start in range(0, len(YVA), 32):

        batch = make_batch(
            VATOK,
            np.arange(start, min(start + 32, len(YVA)))
        )

        batch.pop("labels")

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16
        ):
            output = model(**batch).logits

        logits.append(output.float().cpu().numpy())

    logits = np.concatenate(logits)

    p = torch.softmax(
        torch.tensor(logits), dim=-1
    ).numpy()

    return logits, p

def train_phase(
    model,
    tokens,
    epochs,
    name,
    balanced=False,
    monitor_validation=True
):

    n = len(tokens["labels"])

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=WD
    )

    updates_per_epoch = math.ceil(
        math.ceil(n / MICRO) / ACCUM
    )

    total_updates = updates_per_epoch * epochs

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_updates * 0.1),
        num_training_steps=total_updates
    )

    scaler = torch.amp.GradScaler("cuda")

    class_weights = None

    if balanced:

        counts = np.bincount(
            tokens["labels"].numpy(),
            minlength=3
        )

        weights = np.sqrt(
            counts.sum() / (3 * counts)
        )

        weights /= weights.mean()

        class_weights = torch.tensor(
            weights,
            dtype=torch.float32,
            device=DEVICE
        )

    history = []
    successful_updates = 0

    for epoch in range(epochs):

        model.train()

        order = np.random.default_rng(
            SEED + epoch
        ).permutation(n)

        optimizer.zero_grad(set_to_none=True)

        losses = []

        effective_batch = MICRO * ACCUM

        for window_start in range(0, n, effective_batch):

            window = order[
                window_start:window_start + effective_batch
            ]

            for start in range(0, len(window), MICRO):

                batch = make_batch(
                    tokens, window[start:start + MICRO]
                )

                labels = batch.pop("labels")

                with torch.autocast(
                    device_type="cuda",
                    dtype=torch.float16
                ):

                    logits = model(**batch).logits

                    individual = F.cross_entropy(
                        logits.float(),
                        labels,
                        reduction="none"
                    )

                    if class_weights is not None:
                        individual = (
                            individual * class_weights[labels]
                        )

                    loss = individual.sum() / len(window)

                require(
                    torch.isfinite(loss).item(),
                    f"Nonfinite loss: {name}"
                )

                scaler.scale(loss).backward()

                losses.extend(
                    individual.detach().cpu().tolist()
                )

            scaler.unscale_(optimizer)

            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0
            )

            old_scale = scaler.get_scale()

            scaler.step(optimizer)
            scaler.update()

            if scaler.get_scale() >= old_scale:
                scheduler.step()
                successful_updates += 1

            optimizer.zero_grad(set_to_none=True)

        row = {
            "phase": name,
            "epoch": epoch + 1,
            "training_loss": float(np.mean(losses)),
            "successful_updates": successful_updates
        }

        if monitor_validation:

            _, probs = evaluate(model)

            row.update(metrics(YVA, probs))

            print(
                f"{name} | epoch {epoch+1}/{epochs} | "
                f"loss={row['training_loss']:.5f} | "
                f"F1={row['macro_f1']:.6f} | "
                f"neutral={row['neutral_f1']:.6f}"
            )

        else:

            print(
                f"{name} | epoch {epoch+1}/{epochs} | "
                f"loss={row['training_loss']:.5f}"
            )

        history.append(row)

    del optimizer, scheduler, scaler
    gc.collect()
    torch.cuda.empty_cache()

    return history

def save_checkpoint(model, path):

    state = {
        key: (
            value.detach().cpu().half()
            if value.is_floating_point()
            else value.detach().cpu()
        )
        for key, value in model.state_dict().items()
    }

    torch.save(state, path)
    del state

def load_checkpoint(model, path):

    state = torch.load(
        path,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(state, strict=True)

    del state

def verify_asset(name, digest):

    require(name in REMOTE, f"Missing asset: {name}")

    a = api("GET", REMOTE[name]["url"]).json()

    require(
        a.get("digest") == f"sha256:{digest}",
        f"Digest mismatch: {name}"
    )

def completed_metadata(name):

    matches = [
        a for a in REMOTE
        if a.startswith(f"{name}_completed_")
        and a.endswith(".json")
    ]

    valid = []

    for asset_name in matches:

        path = recover(TAG, asset_name, ".json")
        meta = json.loads(path.read_text())

        if meta.get("config_hash") == CONFIG_HASH:
            valid.append(meta)

    require(
        len(valid) <= 1,
        f"Multiple matching completed runs: {name}"
    )

    return valid[0] if valid else None

# ============================================================
# STEP 448 — SENTIMENT ADAPTATION AND FOUR EXPERIMENTS
# ============================================================

section("STEP 448 — CONTROLLED TRANSFER EXPERIMENTS")

EXPERIMENTS = [
    ("E1_standard", "standard"),
    ("E2_adapted", "adapted"),
    ("E3_joint", "joint"),
    ("E4_adapted_balanced", "balanced")
]

RESULTS = []
HISTORY = []
PROBS = {}
FAILURES = []

ADAPT_PATH = CKPT / "auxiliary_adapted_model.pt"

def get_adapted_checkpoint():

    name = "auxiliary_adaptation"

    meta = completed_metadata(name)

    if meta is not None:

        verify_asset(
            meta["checkpoint_asset"],
            meta["checkpoint_sha256"]
        )

        path = recover(
            TAG, meta["checkpoint_asset"], ".pt"
        )

        print("RESUMED auxiliary adaptation")

        return path, meta["history"]

    model = fresh_model()

    history = train_phase(
        model,
        AUXTOK,
        AUX_EPOCHS,
        "auxiliary_adaptation",
        monitor_validation=False
    )

    save_checkpoint(model, ADAPT_PATH)

    checkpoint_asset = upload(ADAPT_PATH)

    meta = {
        "config_hash": CONFIG_HASH,
        "checkpoint_asset": checkpoint_asset,
        "checkpoint_sha256": sha(ADAPT_PATH),
        "history": history
    }

    meta_path = AUDIT / f"{name}_completed.json"

    save_json(meta_path, meta)
    upload(meta_path)

    del model
    gc.collect()
    torch.cuda.empty_cache()

    return ADAPT_PATH, history

ADAPTED_CHECKPOINT = None

def run_experiment(name, mode):

    global ADAPTED_CHECKPOINT

    meta = completed_metadata(name)

    if meta is not None:

        verify_asset(
            meta["checkpoint_asset"],
            meta["checkpoint_sha256"]
        )

        verify_asset(
            meta["prediction_asset"],
            meta["prediction_sha256"]
        )

        path = recover(
            TAG, meta["prediction_asset"], ".npz"
        )

        with np.load(path, allow_pickle=False) as z:

            require(
                np.array_equal(
                    z["sample_id"].astype(str),
                    VAL.sample_id.to_numpy(str)
                ),
                "Prediction membership mismatch."
            )

            require(
                np.array_equal(z["labels"], YVA),
                "Prediction labels mismatch."
            )

            p = z["probabilities"].copy()

        require(
            abs(
                metrics(YVA, p)["macro_f1"]
                - meta["result"]["macro_f1"]
            ) < 1e-8,
            "Recovered metric mismatch."
        )

        print("RESUMED:", name)

        return meta, p

    run_start = time.time()

    # Resolve adaptation before allocating the target model.

    if mode in {"adapted", "balanced"}:

        if ADAPTED_CHECKPOINT is None:

            ADAPTED_CHECKPOINT, aux_history = (
                get_adapted_checkpoint()
            )

            HISTORY.extend(aux_history)

    model = fresh_model()

    if mode in {"adapted", "balanced"}:

        load_checkpoint(model, ADAPTED_CHECKPOINT)

    seed_everything(SEED)

    if mode == "joint":

        history = train_phase(
            model,
            JOINTTOK,
            JOINT_EPOCHS,
            name
        )

    else:

        history = train_phase(
            model,
            TRTOK,
            TARGET_EPOCHS,
            name,
            balanced=(mode == "balanced")
        )

    path = CKPT / f"{name}_model.pt"

    save_checkpoint(model, path)

    # Evaluate the actual archived FP16 weights,
    # loaded into an FP32 model.

    load_checkpoint(model, path)

    logits, p = evaluate(model)

    pred_path = PRED / f"{name}_val.npz"

    np.savez_compressed(
        pred_path,
        sample_id=VAL.sample_id.to_numpy(str),
        labels=YVA,
        logits=logits,
        probabilities=p
    )

    result = metrics(YVA, p)

    meta = {
        "experiment": name,
        "mode": mode,
        "config_hash": CONFIG_HASH,
        "parameters": sum(
            p.numel() for p in model.parameters()
        ),
        "result": result,
        "history": history,
        "checkpoint_asset": upload(path),
        "checkpoint_sha256": sha(path),
        "prediction_asset": upload(pred_path),
        "prediction_sha256": sha(pred_path),
        "runtime_minutes": (time.time() - run_start) / 60
    }

    meta_path = AUDIT / f"{name}_completed.json"

    save_json(meta_path, meta)
    upload(meta_path)

    path.unlink()

    del model
    gc.collect()
    torch.cuda.empty_cache()

    return meta, p

for name, mode in EXPERIMENTS:

    section(f"TRAINING — {name}")

    try:

        meta, p = run_experiment(name, mode)

        PROBS[name] = p

        HISTORY.extend(meta["history"])

        RESULTS.append({
            "experiment": name,
            "mode": mode,
            "parameters": meta["parameters"],
            "runtime_minutes": meta["runtime_minutes"],
            **meta["result"]
        })

    except Exception as exc:

        failure = {
            "experiment": name,
            "type": type(exc).__name__,
            "message": str(exc).replace(
                TOKEN32, "[REDACTED]"
            )
        }

        FAILURES.append(failure)

        print("FAILED:", failure)

        gc.collect()
        torch.cuda.empty_cache()

    finally:

        save_json(
            AUDIT / "stage32_failures.json",
            FAILURES
        )

        upload(AUDIT / "stage32_failures.json")

require(bool(RESULTS), "No completed experiment.")

RESULT_DF = pd.DataFrame(RESULTS).sort_values(
    "macro_f1", ascending=False
)

HISTORY_DF = pd.DataFrame(HISTORY)

save_table(RESULT_DF, "stage32_model_comparison")
save_table(HISTORY_DF, "stage32_training_history")

print(RESULT_DF.to_string(index=False))

ALIGNED = PRED / "stage32_aligned_validation.npz"

np.savez_compressed(
    ALIGNED,
    sample_id=VAL.sample_id.to_numpy(str),
    labels=YVA,
    group_id=VAL.group_id.to_numpy(),
    model_names=np.array(list(PROBS)),
    probabilities=np.stack(list(PROBS.values()), axis=1)
)

upload(ALIGNED)

# ============================================================
# STEP 449 — STATISTICS, ERROR ANALYSIS AND FIGURES
# ============================================================

section("STEP 449 — STATISTICAL ANALYSIS")

HISTORICAL_BEST = 0.8358872128074695

def fast_f1(y, pred):

    cm = np.bincount(
        3 * y + pred,
        minlength=9
    ).reshape(3, 3)

    denominator = cm.sum(0) + cm.sum(1)

    return float(
        np.divide(
            2 * np.diag(cm),
            denominator,
            out=np.zeros(3),
            where=denominator > 0
        ).mean()
    )

groups = VAL.group_id.to_numpy()

members = [
    np.flatnonzero(groups == g)
    for g in np.unique(groups)
]

BOOTSTRAPS = 5000

COMPARISONS = []
BOOT_ARRAYS = {}

if "E1_standard" in PROBS:

    baseline = PROBS["E1_standard"].argmax(axis=1)

    for name, p in PROBS.items():

        if name == "E1_standard":
            continue

        pred = p.argmax(axis=1)

        delta = (
            fast_f1(YVA, pred)
            - fast_f1(YVA, baseline)
        )

        rng = np.random.default_rng(2026)

        boot = np.empty(BOOTSTRAPS)

        for b in range(BOOTSTRAPS):

            sampled = rng.integers(
                0, len(members), len(members)
            )

            indices = np.concatenate([
                members[j] for j in sampled
            ])

            boot[b] = (
                fast_f1(YVA[indices], pred[indices])
                - fast_f1(YVA[indices], baseline[indices])
            )

        low, high = np.quantile(boot, [0.025, 0.975])

        gained = int(
            ((pred == YVA) & (baseline != YVA)).sum()
        )

        lost = int(
            ((pred != YVA) & (baseline == YVA)).sum()
        )

        p_value = (
            binomtest(
                min(gained, lost),
                gained + lost,
                0.5
            ).pvalue
            if gained + lost else 1.0
        )

        COMPARISONS.append({
            "candidate": name,
            "reference": "E1_standard",
            "macro_f1_delta": delta,
            "ci_lower": low,
            "ci_upper": high,
            "gained": gained,
            "lost": lost,
            "mcnemar_p": p_value
        })

        BOOT_ARRAYS[name] = boot

COMPARE_DF = pd.DataFrame(COMPARISONS)

if len(COMPARE_DF):

    p = COMPARE_DF.mcnemar_p.to_numpy()
    order = np.argsort(p)
    adjusted = np.empty(len(p))
    running = 0.0

    for rank, index in enumerate(order):

        running = max(
            running, (len(p) - rank) * p[index]
        )

        adjusted[index] = min(running, 1.0)

    COMPARE_DF["holm_mcnemar_p"] = adjusted

    save_table(
        COMPARE_DF,
        "stage32_paired_comparisons"
    )

    boot_path = PRED / "stage32_bootstrap.npz"

    np.savez_compressed(boot_path, **BOOT_ARRAYS)

    upload(boot_path)

    print(COMPARE_DF.to_string(index=False))

ERRORS = []

for name, p in PROBS.items():

    pred = p.argmax(axis=1)

    false_neutral = int(
        ((YVA != 1) & (pred == 1)).sum()
    )

    missed_neutral = int(
        ((YVA == 1) & (pred != 1)).sum()
    )

    reversal = int((
        ((YVA == 0) & (pred == 2))
        | ((YVA == 2) & (pred == 0))
    ).sum())

    errors = int((pred != YVA).sum())

    ERRORS.append({
        "experiment": name,
        "total_errors": errors,
        "false_neutral": false_neutral,
        "missed_neutral": missed_neutral,
        "polarity_reversal": reversal,
        "neutral_related_fraction": (
            (false_neutral + missed_neutral) / errors
            if errors else 0.0
        )
    })

ERROR_DF = pd.DataFrame(ERRORS)

save_table(ERROR_DF, "stage32_error_decomposition")

print(ERROR_DF.to_string(index=False))

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "svg.fonttype": "none"
})

CAPTIONS = {}

def save_figure(fig, name, caption):

    fig.tight_layout()

    for ext in ["png", "pdf", "svg"]:

        fig.savefig(
            FIG / f"{name}.{ext}",
            dpi=600 if ext == "png" else 300,
            bbox_inches="tight"
        )

    CAPTIONS[name] = caption

    plt.show()
    plt.close(fig)

# Figure 1 — Training corpus distribution.

fig, ax = plt.subplots(figsize=(8, 4))

CORPUS_DF.set_index("corpus")[
    ["negative", "neutral", "positive"]
].plot.bar(
    stacked=True,
    ax=ax,
    color=["#B85C5C", "#8C969F", "#438A78"]
)

ax.set_ylabel("Samples")
ax.set_xlabel("")
ax.legend(frameon=False)

plt.setp(ax.get_xticklabels(), rotation=15, ha="right")

save_figure(
    fig,
    "stage32_01_corpus_distribution",
    "Class distributions after auxiliary contamination screening."
)

# Figure 2 — Contamination removals.

removal_keys = [
    "conflicting_rows_removed",
    "normalized_duplicates_removed",
    "exact_protected_overlap_removed",
    "near_protected_overlap_removed",
    "zero_feature_rows_removed",
    "token_overlap_removed",
    "token_conflict_removed",
    "token_duplicate_removed"
]

fig, ax = plt.subplots(figsize=(9, 5))

bars = ax.barh(
    [k.replace("_", " ") for k in removal_keys],
    [AUDIT_COUNTS[k] for k in removal_keys],
    color="#6685A3"
)

ax.bar_label(bars, padding=3)
ax.set_xlabel("Removed samples")

save_figure(
    fig,
    "stage32_02_contamination_screening",
    "Sequential auxiliary-data exclusion counts."
)

# Figure 3 — Macro-F1.

fig, ax = plt.subplots(figsize=(8, 4))

bars = ax.barh(
    RESULT_DF.experiment,
    RESULT_DF.macro_f1 * 100,
    color="#6685A3"
)

ax.bar_label(bars, fmt="%.2f", padding=3)

ax.axvline(
    HISTORICAL_BEST * 100,
    linestyle="--",
    color="#555555",
    label="Historical development best"
)

ax.set_xlim(0, 100)
ax.set_xlabel("Macro-F1 (%)")
ax.legend(frameon=False)

save_figure(
    fig,
    "stage32_03_macro_f1",
    "Development macro-F1 across adaptation strategies."
)

# Figure 4 — Class-specific performance.

fig, ax = plt.subplots(figsize=(9, 4))

RESULT_DF.set_index("experiment")[
    ["negative_f1", "neutral_f1", "positive_f1"]
].mul(100).plot.bar(
    ax=ax,
    color=["#B85C5C", "#8C969F", "#438A78"]
)

ax.set_ylabel("F1 (%)")
ax.set_xlabel("")
ax.legend(frameon=False)

plt.setp(ax.get_xticklabels(), rotation=20, ha="right")

save_figure(
    fig,
    "stage32_04_class_f1",
    "Class-specific development F1 scores."
)

# Figure 5 — Learning curves.

if "macro_f1" in HISTORY_DF.columns:

    fig, ax = plt.subplots(figsize=(8, 4))

    for name, df in HISTORY_DF.dropna(
        subset=["macro_f1"]
    ).groupby("phase"):

        ax.plot(
            df.epoch,
            df.macro_f1 * 100,
            marker="o",
            label=name
        )

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Development macro-F1 (%)")
    ax.legend(frameon=False)

    save_figure(
        fig,
        "stage32_05_learning_curves",
        "Fixed-budget target and joint-training learning curves."
    )

# Figure 6 — Error decomposition.

fig, ax = plt.subplots(figsize=(9, 4))

ERROR_DF.set_index("experiment")[
    ["false_neutral", "missed_neutral", "polarity_reversal"]
].plot.barh(
    stacked=True,
    ax=ax,
    color=["#C49A63", "#8C969F", "#B85C5C"]
)

ax.set_xlabel("Misclassified samples")
ax.set_ylabel("")
ax.legend(frameon=False)

save_figure(
    fig,
    "stage32_06_error_decomposition",
    "Neutral-related errors and polarity reversals."
)

# Figure 7 — Calibration.

fig, ax = plt.subplots(figsize=(8, 4))

bars = ax.barh(
    RESULT_DF.experiment,
    RESULT_DF.ece * 100,
    color="#6685A3"
)

ax.bar_label(bars, fmt="%.2f", padding=3)
ax.set_xlabel("Expected calibration error (%)")

save_figure(
    fig,
    "stage32_07_calibration",
    "Expected calibration error across training strategies."
)

# Figure 8 — Bootstrap confidence intervals.

if len(COMPARE_DF):

    fig, ax = plt.subplots(figsize=(8, 4))

    delta = COMPARE_DF.macro_f1_delta.to_numpy()

    lower = COMPARE_DF.ci_lower.to_numpy()
    upper = COMPARE_DF.ci_upper.to_numpy()

    positions = np.arange(len(delta))

    ax.errorbar(
        delta * 100,
        positions,
        xerr=np.vstack([
            np.maximum(0, delta - lower),
            np.maximum(0, upper - delta)
        ]) * 100,
        fmt="o",
        capsize=4,
        color="#438A78"
    )

    ax.axvline(0, linestyle="--", color="#555555")

    ax.set_yticks(
        positions,
        COMPARE_DF.candidate
    )

    ax.set_xlabel(
        "Macro-F1 difference versus standard (percentage points)"
    )

    save_figure(
        fig,
        "stage32_08_bootstrap",
        "Paired group-bootstrap 95% confidence intervals."
    )

# Figure 9 — Best development model confusion matrix.

BEST = RESULT_DF.iloc[0].experiment

cm = confusion_matrix(
    YVA,
    PROBS[BEST].argmax(axis=1),
    labels=[0, 1, 2]
)

fig, ax = plt.subplots(figsize=(5, 4.5))

image = ax.imshow(cm, cmap="Blues")

labels = ["Negative", "Neutral", "Positive"]

ax.set_xticks(range(3), labels)
ax.set_yticks(range(3), labels)

ax.set_xlabel("Predicted label")
ax.set_ylabel("Reference label")

for i in range(3):
    for j in range(3):
        ax.text(
            j, i, str(cm[i, j]),
            ha="center", va="center",
            color=(
                "white"
                if cm[i, j] > cm.max() / 2
                else "black"
            )
        )

fig.colorbar(image, ax=ax)

save_figure(
    fig,
    "stage32_09_confusion_matrix",
    "Confusion matrix of the best development configuration."
)

save_json(FIG / "figure_captions.json", CAPTIONS)

# Development screening, not independent confirmation.

best_result = metrics(YVA, PROBS[BEST])

baseline_result = (
    metrics(YVA, PROBS["E1_standard"])
    if "E1_standard" in PROBS else None
)

gain = (
    best_result["macro_f1"] - baseline_result["macro_f1"]
    if baseline_result is not None else None
)

primary_comparison = (
    COMPARE_DF[
        COMPARE_DF.candidate == "E2_adapted"
    ]
    if len(COMPARE_DF)
    else pd.DataFrame()
)

adaptation_signal = bool(
    len(primary_comparison) == 1
    and primary_comparison.iloc[0].macro_f1_delta >= 0.01
    and primary_comparison.iloc[0].ci_lower > 0
)

SUMMARY = {
    "stage": 32,
    "config_hash": CONFIG_HASH,
    "experiments_completed": len(RESULTS),
    "experiments_planned": len(EXPERIMENTS),
    "failures": FAILURES,
    "auxiliary_dataset": AUX_ID,
    "auxiliary_revision": AUX_REV,
    "auxiliary_samples_used": len(AUX),
    "contamination_audit": AUDIT_COUNTS,
    "best_development_model": BEST,
    "best_development_result": best_result,
    "standard_baseline_result": baseline_result,
    "best_gain_over_standard": gain,
    "gain_over_historical_best": (
        best_result["macro_f1"] - HISTORICAL_BEST
    ),
    "historical_best_macro_f1": HISTORICAL_BEST,
    "primary_adaptation_signal": adaptation_signal,
    "aspirational_87_percent_reached": (
        best_result["macro_f1"] >= 0.87
    ),
    "new_figures": len(CAPTIONS),
    "proposed_architecture_established": False,
    "novelty_verified": False,
    "test_evaluation": False,
    "external_evaluation": False,
    "limitations": [
        "Single seed and repeatedly used development set.",
        "Training budgets differ across strategies.",
        "Adaptation gain may partly reflect additional optimization.",
        "Dataset card license verified; component attribution incomplete.",
        "Character and token screening cannot exclude every paraphrase.",
        "Auxiliary labels have not been independently reannotated.",
        "No independent confirmation of architectural superiority."
    ],
    "decision": (
        "PROMISING ADAPTATION SIGNAL — MATCHED-BUDGET CONFIRMATION REQUIRED"
        if adaptation_signal
        else "ADAPTATION BENEFIT NOT ESTABLISHED"
    )
}

# ============================================================
# STEP 450 — FINAL BACKUP
# ============================================================

section("STEP 450 — FINAL BACKUP")

SUMMARY_PATH = AUDIT / "stage32_final_summary.json"

save_json(SUMMARY_PATH, SUMMARY)

TOKEN_DIR = ROOT / "tokenizer_config"
TOKEN_DIR.mkdir(exist_ok=True)

TOKENIZER.save_pretrained(TOKEN_DIR)

from transformers import AutoConfig

AutoConfig.from_pretrained(
    MODEL_ID, revision=MODEL_REV,
    num_labels=3
).save_pretrained(TOKEN_DIR)

ARCHIVE = ROOT / "stage32_private_archive.zip"

with zipfile.ZipFile(
    ARCHIVE, "w",
    compression=zipfile.ZIP_DEFLATED
) as z:

    for folder in [
        TABLE, FIG, AUDIT, PRED, TOKEN_DIR
    ]:

        for path in folder.rglob("*"):

            if path.is_file():

                z.write(
                    path,
                    path.relative_to(ROOT)
                )

    z.write(SOURCE, SOURCE.name)

upload(ARCHIVE)

# Public repository: aggregate results, figures,
# provenance and reproducibility source only.

LOCAL = WORK / "sentiment_stage32_github"

ASKPASS = ROOT / "git_askpass.sh"

ASKPASS.write_text(
    '#!/bin/sh\n'
    'case "$1" in\n'
    '*Username*) echo "x-access-token" ;;\n'
    '*) echo "$GITHUB_STAGE32_TOKEN" ;;\n'
    'esac\n'
)

ASKPASS.chmod(0o700)

env = os.environ.copy()

env.update({
    "GIT_ASKPASS": str(ASKPASS),
    "GIT_TERMINAL_PROMPT": "0",
    "GITHUB_STAGE32_TOKEN": TOKEN32
})

def git(args, cwd=None):

    result = subprocess.run(
        ["git"] + args,
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True
    )

    if result.returncode:

        raise RuntimeError(
            result.stderr.replace(
                TOKEN32, "[REDACTED]"
            )
        )

    return result.stdout.strip()

try:

    if not (LOCAL / ".git").exists():

        git([
            "clone",
            "--single-branch",
            "--branch", BRANCH,
            f"https://github.com/{OWNER}/{PUBLIC}.git",
            str(LOCAL)
        ])

    else:

        git([
            "pull", "--ff-only", "origin", BRANCH
        ], cwd=LOCAL)

    DEST = LOCAL / "research_stage32"
    DEST.mkdir(parents=True, exist_ok=True)

    for folder in [TABLE, FIG]:

        shutil.copytree(
            folder,
            DEST / folder.name,
            dirs_exist_ok=True
        )

    for path in [
        SOURCE,
        PROTOCOL_PATH,
        AUDIT / "stage32_provenance.json",
        AUDIT / "stage32_contamination_audit.json",
        AUDIT / "stage32_dataset_manifest.json"
    ]:

        shutil.copy2(path, DEST / path.name)

    save_json(
        DEST / "stage32_final_summary.json",
        SUMMARY
    )

    git([
        "config", "user.name", "Research"
    ], cwd=LOCAL)

    git([
        "config", "user.email",
        "research@users.noreply.github.com"
    ], cwd=LOCAL)

    git(["add", "research_stage32"], cwd=LOCAL)

    if git(["status", "--porcelain"], cwd=LOCAL):

        git([
            "commit", "-m",
            "research: stage32 sentiment adaptation pilot"
        ], cwd=LOCAL)

        git(["push", "origin", BRANCH], cwd=LOCAL)

    local_commit = git(["rev-parse", "HEAD"], cwd=LOCAL)

    remote_commit = git([
        "ls-remote", "origin",
        f"refs/heads/{BRANCH}"
    ], cwd=LOCAL).split()[0]

    require(
        local_commit == remote_commit,
        "Remote commit mismatch."
    )

    SUMMARY["github_synchronized"] = True
    SUMMARY["public_commit"] = local_commit

    SUMMARY["figure_inventory"] = {
        ext: len(list(LOCAL.rglob(f"*.{ext}")))
        for ext in ["png", "pdf", "svg"]
    }

except Exception as exc:

    SUMMARY["github_synchronized"] = False

    SUMMARY["public_backup_error"] = (
        str(exc).replace(TOKEN32, "[REDACTED]")
    )

    print("Public backup warning:", SUMMARY["public_backup_error"])

finally:

    ASKPASS.unlink(missing_ok=True)
    env.pop("GITHUB_STAGE32_TOKEN", None)

SUMMARY["runtime_minutes"] = (time.time() - START) / 60
SUMMARY["private_release"] = RELEASE["html_url"]
SUMMARY["google_drive_used"] = False
SUMMARY["manual_saving_required"] = False

save_json(SUMMARY_PATH, SUMMARY)
upload(SUMMARY_PATH)

manifest = paginate(
    f"{API}/releases/{RELEASE['id']}/assets"
)

manifest_path = AUDIT / "stage32_remote_manifest.json"

save_json(
    manifest_path,
    [
        {
            "name": a["name"],
            "size": a["size"],
            "digest": a.get("digest")
        }
        for a in manifest
    ]
)

upload(manifest_path)

section("FINAL STAGE 32 REPORT")

print("\nCORPUS DISTRIBUTION")
print(CORPUS_DF.to_string(index=False))

print("\nCONTAMINATION AUDIT")
print(json.dumps(AUDIT_COUNTS, indent=2))

print("\nMODEL COMPARISON")
print(RESULT_DF.to_string(index=False))

print("\nSTATISTICAL COMPARISONS")
print(COMPARE_DF.to_string(index=False))

print("\nERROR DECOMPOSITION")
print(ERROR_DF.to_string(index=False))

print("\nFINAL SUMMARY")
print(json.dumps(SUMMARY, indent=2, default=str))

print(
    "\nVerified private assets:",
    len(paginate(f"{API}/releases/{RELEASE['id']}/assets"))
)

print("Private release:", RELEASE["html_url"])
print("Google Drive: NO")
print("Manual saving: NO")

if len(RESULTS) == len(EXPERIMENTS):

    section("STAGE 32 COMPLETE")

else:

    section("STAGE 32 PARTIAL — RERUN IDENTICAL CELL")