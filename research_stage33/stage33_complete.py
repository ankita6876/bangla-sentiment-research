# ============================================================
# STAGE 33 — RELIABILITY-GUIDED BOUNDARY LEARNING
# STEPS 451–460
# COMPLETE SINGLE CELL
# NO GOOGLE DRIVE / NO MANUAL SAVING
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

from sklearn.metrics import (
    accuracy_score, f1_score, precision_score,
    recall_score, confusion_matrix
)
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.stats import binomtest
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup
)

START33 = time.time()

WORK33 = Path("/kaggle/working")
ROOT33 = WORK33 / "sentiment_research_stage33"

REC33 = ROOT33 / "recovery"
AUD33 = ROOT33 / "audit"
TAB33 = ROOT33 / "tables"
FIG33 = ROOT33 / "figures"
PRED33 = ROOT33 / "predictions"
CKPT33 = ROOT33 / "checkpoints"

for p in [
    ROOT33, REC33, AUD33, TAB33,
    FIG33, PRED33, CKPT33
]:
    p.mkdir(parents=True, exist_ok=True)

OWNER33 = "ankita6876"
PRIVATE33 = "bangla-sentiment-research-artifacts"
PUBLIC33 = "bangla-sentiment-research"
BRANCH33 = "research/reconstruction-20261127-080232"

TAG33 = "stage33-rgbl-controlled-pilot-v1"

API33 = (
    f"https://api.github.com/repos/"
    f"{OWNER33}/{PRIVATE33}"
)

SEED33 = 42
MAXLEN33 = 96
EPOCHS33 = 4
MICRO33 = 16
ACCUM33 = 2
LR33 = 2e-5
WD33 = 0.01
BOOT33 = 5000

MODEL33 = "csebuetnlp/banglabert"
REV33 = "9ce791f330578f50da6bc52b54205166fb5d1c8c"

HISTORICAL33 = 0.8358872128074695

def section33(title):
    print("\n" + "=" * 90)
    print(title)
    print("=" * 90)

def require33(condition, message):
    if not condition:
        raise RuntimeError(message)

def sha33(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)
    return h.hexdigest()

def hashtext33(text):
    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()

def json33(path, data):
    Path(path).write_text(
        json.dumps(
            data,
            indent=2,
            ensure_ascii=False,
            default=str
        ),
        encoding="utf-8"
    )

def table33(df, name):
    df.to_csv(TAB33 / f"{name}.csv", index=False)
    (TAB33 / f"{name}.tex").write_text(
        df.to_latex(
            index=False,
            float_format="%.6f"
        ),
        encoding="utf-8"
    )

def norm33(text):
    text = unicodedata.normalize("NFC", str(text))
    text = re.sub(
        r"[\u200b\u200c\u200d\u2060\ufeff]",
        "",
        text
    )
    return re.sub(
        r"\s+", " ", text
    ).strip().casefold()

def seed33(seed=SEED33):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

# ============================================================
# STEP 451 — ENVIRONMENT AND PERMANENT BACKUP ENGINE
# ============================================================

section33("STEP 451 — ENVIRONMENT AND BACKUP ENGINE")

require33(
    torch.cuda.is_available(),
    "Enable Kaggle GPU."
)

DEVICE33 = torch.device("cuda:0")

print("GPU:", torch.cuda.get_device_name(0))
print("GPU count:", torch.cuda.device_count())
print("PyTorch:", torch.__version__)
print(
    "Free disk GiB:",
    shutil.disk_usage(WORK33).free / 2**30
)

try:
    from normalizer import normalize as bn_norm33
except ImportError:
    subprocess.check_call([
        sys.executable, "-m", "pip", "install", "-q",
        "git+https://github.com/csebuetnlp/normalizer"
    ])
    from normalizer import normalize as bn_norm33

TOKEN33 = globals().get("TOKEN32")

if not isinstance(TOKEN33, str) or not TOKEN33:
    TOKEN33 = getpass.getpass(
        "Enter GitHub token: "
    ).strip()

SESSION33 = requests.Session()

SESSION33.headers.update({
    "Authorization": f"Bearer {TOKEN33}",
    "Accept": "application/vnd.github+json",
    "X-GitHub-Api-Version": "2022-11-28"
})

def api33(method, url, **kwargs):

    response = SESSION33.request(
        method, url, timeout=120, **kwargs
    )

    if not response.ok:
        raise RuntimeError(
            f"HTTP {response.status_code}: "
            + response.text[:300].replace(
                TOKEN33, "[REDACTED]"
            )
        )

    return response

api33("GET", "https://api.github.com/user")

require33(
    api33("GET", API33).json()["private"],
    "Artifact repository must be private."
)

def pages33(url):

    result = []
    page = 1

    while True:

        batch = api33(
            "GET", url,
            params={
                "per_page": 100,
                "page": page
            }
        ).json()

        result.extend(batch)

        if len(batch) < 100:
            return result

        page += 1

ASSET_CACHE33 = {}

def assets33(tag, refresh=False):

    if refresh or tag not in ASSET_CACHE33:

        release = api33(
            "GET",
            f"{API33}/releases/tags/{tag}"
        ).json()

        ASSET_CACHE33[tag] = pages33(
            f"{API33}/releases/{release['id']}/assets"
        )

    return ASSET_CACHE33[tag]

def recover33(tag, prefix, suffix):

    matches = [
        a for a in assets33(tag)
        if a["name"].startswith(prefix)
        and a["name"].endswith(suffix)
    ]

    require33(
        len(matches) == 1,
        f"Missing or ambiguous asset: {tag}/{prefix}"
    )

    a = matches[0]

    digest = a.get("digest") or ""

    require33(
        digest.startswith("sha256:"),
        "Remote digest unavailable."
    )

    expected = digest.split(":", 1)[1]

    folder = REC33 / tag
    folder.mkdir(exist_ok=True)

    path = folder / a["name"]

    if path.exists() and sha33(path) == expected:
        print("Verified local:", path.name)
        return path

    tmp = path.with_suffix(
        path.suffix + ".partial"
    )

    with SESSION33.get(
        a["url"],
        headers={
            "Accept": "application/octet-stream"
        },
        stream=True,
        timeout=(30, 900)
    ) as response:

        response.raise_for_status()

        with open(tmp, "wb") as f:

            for chunk in response.iter_content(
                1024 * 1024
            ):

                if chunk:
                    f.write(chunk)

    require33(
        tmp.stat().st_size == a["size"],
        "Downloaded size mismatch."
    )

    require33(
        sha33(tmp) == expected,
        "Downloaded SHA256 mismatch."
    )

    tmp.replace(path)

    print("Recovered:", path.name)

    return path

existing33 = SESSION33.get(
    f"{API33}/releases/tags/{TAG33}",
    timeout=60
)

if existing33.status_code == 404:

    RELEASE33 = api33(
        "POST",
        f"{API33}/releases",
        json={
            "tag_name": TAG33,
            "name": "Stage 33 RGBL controlled pilot",
            "draft": False,
            "prerelease": True,
            "body": (
                "Development-only reliability-aware "
                "sentiment learning investigation."
            )
        }
    ).json()

else:

    existing33.raise_for_status()
    RELEASE33 = existing33.json()

REMOTE33 = {
    a["name"]: a
    for a in assets33(TAG33, refresh=True)
}

def upload33(path):

    path = Path(path)

    digest = sha33(path)

    name = (
        f"{path.stem}_{digest[:12]}"
        f"{path.suffix}"
    )

    if name not in REMOTE33:

        with open(path, "rb") as f:

            response = SESSION33.post(
                RELEASE33["upload_url"].split("{")[0],
                params={"name": name},
                headers={
                    "Content-Type":
                    "application/octet-stream"
                },
                data=f,
                timeout=(30, 1800)
            )

            response.raise_for_status()

            REMOTE33[name] = response.json()

    verified = api33(
        "GET", REMOTE33[name]["url"]
    ).json()

    require33(
        verified.get("digest") == f"sha256:{digest}",
        f"Remote digest mismatch: {name}"
    )

    require33(
        verified["size"] == path.stat().st_size,
        f"Remote size mismatch: {name}"
    )

    REMOTE33[name] = verified

    ASSET_CACHE33.pop(TAG33, None)

    print("Remote verified:", name)

    return name

SOURCE33 = ROOT33 / "stage33_complete.py"

source_candidates33 = [
    s for s in get_ipython().user_ns.get("In", [])
    if isinstance(s, str)
    and "STEP 451 — ENVIRONMENT AND BACKUP ENGINE" in s
    and "STEP 460 — FINAL BACKUP" in s
    and len(s) > 15000
]

if source_candidates33:

    SOURCE33.write_text(
        source_candidates33[-1],
        encoding="utf-8"
    )

elif not SOURCE33.exists():

    raise RuntimeError(
        "Complete source unavailable. "
        "Run this as one notebook cell."
    )

upload33(SOURCE33)

print("Authentication: PASS")

# ============================================================
# STEP 452 — RECOVER LOCKED TRAINING AND VALIDATION DATA
# ============================================================

section33("STEP 452 — RECOVER LOCKED DATA")

PACKAGE33 = recover33(
    "stage6b-locked-baselines-v1",
    "stage6b_reproducibility_package",
    ".zip"
)

PART33 = REC33 / "partitions"
PART33.mkdir(exist_ok=True)

with zipfile.ZipFile(PACKAGE33) as z:

    for member in z.infolist():

        name = Path(member.filename).name

        if name in {
            "seed42_train.csv",
            "seed42_val.csv"
        }:

            (PART33 / name).write_bytes(
                z.read(member)
            )

RAW_SHA33 = (
    "4580950af06bbfbe5bd79e20957b63a2ed"
    "122af2a6a3e685b10576d3f70241c5"
)

raw_candidates33 = [
    p for p in Path("/kaggle/input").rglob("*.csv")
    if "becs" in p.name.lower()
]

raw_candidates33 = [
    p for p in raw_candidates33
    if sha33(p) == RAW_SHA33
]

require33(
    bool(raw_candidates33),
    "Attach the original BECS Kaggle dataset."
)

RAW33 = pd.read_csv(raw_candidates33[0])

require33(
    len(RAW33) == 15584,
    "Raw count mismatch."
)

LABEL33 = {
    "negative": 0,
    "neutral": 1,
    "positive": 2
}

def partition33(name):

    df = pd.read_csv(
        PART33 / f"seed42_{name}.csv"
    ).sort_values(
        "partition_order"
    ).reset_index(drop=True)

    rows = RAW33.iloc[
        df.raw_row_id.to_numpy(int)
    ].reset_index(drop=True)

    df["text_norm"] = rows.Bangla.map(norm33)

    df["model_text"] = df.text_norm.map(
        bn_norm33
    )

    df["label_id"] = (
        rows.Label.astype(str)
        .str.strip()
        .str.lower()
        .map(LABEL33)
    )

    require33(
        df.label_id.notna().all(),
        "Unknown raw label."
    )

    require33(
        np.array_equal(
            df.text_norm.map(hashtext33).to_numpy(str),
            df.sample_id.to_numpy(str)
        ),
        "Sample identity mismatch."
    )

    archived = (
        df.Label.astype(str)
        .str.strip()
        .str.lower()
    )

    if set(archived).issubset(LABEL33):

        archived = archived.map(
            LABEL33
        ).to_numpy(int)

    else:

        archived = pd.to_numeric(
            archived
        ).to_numpy(int)

    require33(
        np.array_equal(
            archived,
            df.label_id.to_numpy(int)
        ),
        "Archived label mismatch."
    )

    return df

TRAIN33 = partition33("train")
VAL33 = partition33("val")

YTR33 = TRAIN33.label_id.to_numpy(np.int64)
YVA33 = VAL33.label_id.to_numpy(np.int64)

IDTR33 = TRAIN33.sample_id.to_numpy(str)
IDVA33 = VAL33.sample_id.to_numpy(str)

require33(
    len(TRAIN33) == 9204
    and len(VAL33) == 1840,
    "Locked cohort size mismatch."
)

require33(
    not set(IDTR33) & set(IDVA33),
    "Sample leakage."
)

require33(
    not set(TRAIN33.group_id)
    & set(VAL33.group_id),
    "Group leakage."
)

require33(
    not set(TRAIN33.model_text)
    & set(VAL33.model_text),
    "Normalized text leakage."
)

print("Training samples:", len(TRAIN33))
print("Validation samples:", len(VAL33))

# ============================================================
# STEP 453 — RECOVER INDEPENDENT OOF PREDICTIONS
# ============================================================

section33("STEP 453 — RECOVER OOF PREDICTIONS")

OOF_TAG33 = "stage28bc-csef-oof-pilot-v1"

OOF_MODELS33 = [
    "BanglaBERT",
    "XLM-R-Large",
    "IndicBERTv2"
]

MEM33 = recover33(
    OOF_TAG33,
    "locked_oof_membership_",
    ".npz"
)

with np.load(MEM33, allow_pickle=False) as z:

    mem_ids = z["sample_id"].astype(str)
    mem_y = z["labels"].astype(int)
    mem_fold = z["fold_id"].astype(int)

require33(
    len(set(mem_ids)) == len(mem_ids),
    "Duplicate OOF membership."
)

mem_lookup = {
    sid: i for i, sid in enumerate(mem_ids)
}

require33(
    set(mem_ids) == set(IDTR33),
    "OOF membership differs from locked training."
)

mem_order = np.array([
    mem_lookup[sid] for sid in IDTR33
])

FOLDS33 = mem_fold[mem_order]

require33(
    np.array_equal(
        mem_y[mem_order], YTR33
    ),
    "OOF label mismatch."
)

require33(
    set(FOLDS33) == {0, 1, 2},
    "Unexpected fold structure."
)

fold_audit33 = pd.DataFrame({
    "group": TRAIN33.group_id,
    "fold": FOLDS33
})

require33(
    fold_audit33.groupby("group").fold.nunique().max()
    == 1,
    "Original group crosses OOF folds."
)

OOF33 = np.full(
    (len(TRAIN33), 3, 3),
    np.nan,
    dtype=np.float64
)

OOF_MANIFEST33 = []

for model_index, model_name in enumerate(
    OOF_MODELS33
):

    for fold in range(3):

        run = f"{model_name}_oof_fold{fold}"

        metadata_path = recover33(
            OOF_TAG33,
            f"{run}_seed42_completed_",
            ".json"
        )

        metadata = json.loads(
            metadata_path.read_text()
        )

        require33(
            metadata.get(
                "token_level_validation_overlap"
            ) == 0,
            f"OOF token overlap: {run}"
        )

        require33(
            metadata.get("best_epoch") == 4,
            f"Unexpected OOF epoch: {run}"
        )

        path = recover33(
            OOF_TAG33,
            f"{run}_seed42_val_",
            ".npz"
        )

        require33(
            sha33(path)
            == metadata["prediction_sha256"],
            f"OOF metadata hash mismatch: {run}"
        )

        with np.load(path, allow_pickle=False) as z:

            ids = z["sample_id"].astype(str)
            y = z["labels"].astype(int)

            if "probabilities" in z.files:

                p = z["probabilities"].astype(
                    np.float64
                )

            else:

                logits = z["logits"].astype(
                    np.float64
                )

                logits -= logits.max(
                    axis=1, keepdims=True
                )

                p = np.exp(logits)

        p = np.clip(p, 1e-12, None)
        p /= p.sum(axis=1, keepdims=True)

        require33(
            p.shape == (len(ids), 3),
            "OOF probability shape mismatch."
        )

        require33(
            np.isfinite(p).all(),
            "Nonfinite OOF probabilities."
        )

        target_indices = np.flatnonzero(
            FOLDS33 == fold
        )

        expected_ids = IDTR33[target_indices]

        require33(
            len(set(ids)) == len(ids)
            and set(ids) == set(expected_ids),
            f"OOF fold membership mismatch: {run}"
        )

        lookup = {
            sid: i for i, sid in enumerate(ids)
        }

        order = np.array([
            lookup[sid] for sid in expected_ids
        ])

        require33(
            np.array_equal(
                y[order],
                YTR33[target_indices]
            ),
            "OOF fold labels mismatch."
        )

        OOF33[
            target_indices, model_index, :
        ] = p[order]

        OOF_MANIFEST33.append({
            "model": model_name,
            "fold": fold,
            "samples": len(ids),
            "prediction_sha256": sha33(path),
            "metadata_sha256": sha33(metadata_path),
            "token_overlap": 0
        })

        print(
            run,
            "| held-out samples:", len(ids),
            "| integrity: PASS"
        )

require33(
    np.isfinite(OOF33).all(),
    "Incomplete OOF coverage."
)

OOF_MEAN33 = OOF33.mean(axis=1)

OOF_MEAN33 /= OOF_MEAN33.sum(
    axis=1, keepdims=True
)

OOF_PRED33 = OOF33.argmax(axis=2)

OOF_VOTES33 = (
    OOF_PRED33 == YTR33[:, None]
).sum(axis=1)

TRUE_PROB33 = OOF_MEAN33[
    np.arange(len(YTR33)), YTR33
]

ENTROPY33 = -(
    OOF_MEAN33
    * np.log(
        np.clip(OOF_MEAN33, 1e-12, 1)
    )
).sum(axis=1) / np.log(3)

OOF_RELIABILITY33 = (
    0.5 * TRUE_PROB33
    + 0.5 * OOF_VOTES33 / 3
)

OOF_DISAGREEMENT33 = (
    OOF_PRED33.min(axis=1)
    != OOF_PRED33.max(axis=1)
)

OOF_SUMMARY33 = []

for j, name in enumerate(OOF_MODELS33):

    OOF_SUMMARY33.append({
        "model": name,
        "accuracy": accuracy_score(
            YTR33, OOF_PRED33[:, j]
        ),
        "macro_f1": f1_score(
            YTR33,
            OOF_PRED33[:, j],
            average="macro"
        )
    })

OOF_SUMMARY33.append({
    "model": "equal_probability_ensemble",
    "accuracy": accuracy_score(
        YTR33, OOF_MEAN33.argmax(axis=1)
    ),
    "macro_f1": f1_score(
        YTR33,
        OOF_MEAN33.argmax(axis=1),
        average="macro"
    )
})

table33(
    pd.DataFrame(OOF_SUMMARY33),
    "stage33_oof_performance"
)

json33(
    AUD33 / "stage33_oof_manifest.json",
    OOF_MANIFEST33
)

upload33(AUD33 / "stage33_oof_manifest.json")

print(pd.DataFrame(OOF_SUMMARY33).to_string(index=False))

# ============================================================
# STEP 454 — HISTORICAL PERSISTENT ERROR INVESTIGATION
# ============================================================

section33("STEP 454 — PERSISTENT ERROR INVESTIGATION")

STAGE32_PATH33 = recover33(
    "stage32-sentiment-adaptation-v1",
    "stage32_aligned_validation_",
    ".npz"
)

STAGE28_PATH33 = recover33(
    "stage28bc-csef-oof-pilot-v1",
    "stage28bc_aligned_validation_",
    ".npz"
)

def historical_predictions33(path):

    with np.load(path, allow_pickle=False) as z:

        ids = z["sample_id"].astype(str)
        y = z["labels"].astype(int)
        names = z["model_names"].astype(str)
        p = z["probabilities"].astype(np.float64)

    require33(
        len(set(ids)) == len(ids)
        and set(ids) == set(IDVA33),
        "Historical validation membership mismatch."
    )

    if p.shape == (len(names), len(ids), 3):

        p = p.transpose(1, 0, 2)

    require33(
        p.shape == (len(ids), len(names), 3),
        "Historical probability orientation unknown."
    )

    lookup = {
        sid: i for i, sid in enumerate(ids)
    }

    order = np.array([
        lookup[sid] for sid in IDVA33
    ])

    require33(
        np.array_equal(y[order], YVA33),
        "Historical label mismatch."
    )

    p = p[order]

    require33(
        np.isfinite(p).all(),
        "Nonfinite historical probabilities."
    )

    p = np.clip(p, 1e-12, None)
    p /= p.sum(axis=2, keepdims=True)

    return names, p

N32, P32 = historical_predictions33(
    STAGE32_PATH33
)

N28, P28 = historical_predictions33(
    STAGE28_PATH33
)

require33(
    "fusion_no_boundary" in N28,
    "Historical best model missing."
)

BEST_HIST_P33 = P28[
    :, np.where(N28 == "fusion_no_boundary")[0][0], :
]

historical_f133 = f1_score(
    YVA33,
    BEST_HIST_P33.argmax(axis=1),
    average="macro"
)

require33(
    abs(historical_f133 - HISTORICAL33) < 1e-8,
    "Historical best F1 verification failed."
)

HIST_NAMES33 = [
    f"stage32_{name}" for name in N32
] + [
    f"stage28bc_{name}" for name in N28
]

HIST_P33 = np.concatenate(
    [P32, P28], axis=1
)

HIST_CORRECT33 = (
    HIST_P33.argmax(axis=2)
    == YVA33[:, None]
)

HIST_ALL_WRONG33 = ~HIST_CORRECT33.any(
    axis=1
)

HIST_ALL_CORRECT33 = HIST_CORRECT33.all(
    axis=1
)

HIST_ROWS33 = []

for label in range(3):

    mask = YVA33 == label

    HIST_ROWS33.append({
        "label": label,
        "samples": int(mask.sum()),
        "all_models_wrong": int(
            (mask & HIST_ALL_WRONG33).sum()
        ),
        "all_models_correct": int(
            (mask & HIST_ALL_CORRECT33).sum()
        ),
        "persistent_error_rate": float(
            HIST_ALL_WRONG33[mask].mean()
        )
    })

HIST_DF33 = pd.DataFrame(HIST_ROWS33)

table33(
    HIST_DF33,
    "stage33_historical_persistent_errors"
)

print(HIST_DF33.to_string(index=False))

print(
    "Historical models:",
    len(HIST_NAMES33)
)

print(
    "All-model oracle accuracy:",
    HIST_CORRECT33.any(axis=1).mean()
)

# Validation diagnostics are not used
# to construct training targets.

# ============================================================
# STEP 455 — CROSS-DATASET LABEL SEMANTICS
# ============================================================

section33("STEP 455 — CROSS-DATASET LABEL SEMANTICS")

from huggingface_hub import hf_hub_download

AUX_ID33 = (
    "nahid-hub/"
    "BLUGE-bengali-sentiment-classification"
)

AUX_REV33 = (
    "e9242bc4b0595a29203d9234fe60d20399053906"
)

AUX_MEM33 = recover33(
    "stage32-sentiment-adaptation-v1",
    "stage32_auxiliary_membership_",
    ".csv"
)

aux_members33 = pd.read_csv(AUX_MEM33)

require33(
    len(aux_members33) == 14517,
    "Auxiliary membership mismatch."
)

# Reuse in-memory Stage 32 data when possible.

if (
    isinstance(globals().get("AUX"), pd.DataFrame)
    and len(globals()["AUX"]) == 14517
    and {
        "sample_id", "model_text", "label_id"
    }.issubset(globals()["AUX"].columns)
):

    AUX33 = globals()["AUX"].copy()

else:

    aux_path33 = hf_hub_download(
        repo_id=AUX_ID33,
        filename="train.parquet",
        repo_type="dataset",
        revision=AUX_REV33
    )

    aux_raw33 = pd.read_parquet(aux_path33)

    require33(
        len(aux_raw33) == 17836,
        "Auxiliary raw count mismatch."
    )

    require33(
        {"text", "label"}.issubset(
            aux_raw33.columns
        ),
        "Auxiliary schema mismatch."
    )

    AUX33 = aux_raw33[
        ["text", "label"]
    ].dropna().copy()

    AUX33["label_id"] = pd.to_numeric(
        AUX33.label,
        errors="coerce"
    ).map({0: 1, 1: 2, 2: 0})

    AUX33["text_norm"] = AUX33.text.map(
        norm33
    )

    AUX33["model_text"] = (
        AUX33.text_norm.map(bn_norm33)
    )

    AUX33["sample_id"] = (
        AUX33.text_norm.map(hashtext33)
    )

    AUX33 = AUX33.drop_duplicates(
        ["sample_id", "label_id"]
    )

AUX33 = AUX33.merge(
    aux_members33[["sample_id", "label_id"]],
    on=["sample_id", "label_id"],
    how="inner",
    validate="one_to_one"
)

require33(
    len(AUX33) == 14517,
    "Could not reconstruct screened auxiliary corpus."
)

require33(
    not set(AUX33.sample_id) & set(IDTR33),
    "Unexpected auxiliary exact overlap."
)

# Fit lexical representation on training texts only.
# No validation or test text enters this representation.

VECT33 = TfidfVectorizer(
    analyzer="char",
    ngram_range=(3, 5),
    min_df=2,
    max_features=100000,
    dtype=np.float32,
    sublinear_tf=True,
    norm="l2"
)

XTR33 = VECT33.fit_transform(
    TRAIN33.model_text.tolist()
)

XAX33 = VECT33.transform(
    AUX33.model_text.tolist()
)

YAX33 = AUX33.label_id.to_numpy(int)

NEIGHBOR_ROWS33 = []

MAX_SIM33 = np.zeros(
    len(TRAIN33), dtype=np.float32
)

NEIGHBOR_AGREE33 = np.full(
    len(TRAIN33), np.nan
)

NEIGHBOR_COUNT33 = np.zeros(
    len(TRAIN33), dtype=int
)

K33 = 5
BLOCK33 = 64

for start in range(0, len(TRAIN33), BLOCK33):

    stop = min(
        start + BLOCK33, len(TRAIN33)
    )

    sim = (
        XTR33[start:stop] @ XAX33.T
    ).toarray()

    for local, row in enumerate(sim):

        i = start + local

        top = np.argpartition(
            row, -K33
        )[-K33:]

        top = top[
            np.argsort(row[top])[::-1]
        ]

        MAX_SIM33[i] = row[top[0]]

        # Fixed diagnostic similarity threshold.
        # Lexical similarity is not semantic equivalence.

        valid = top[row[top] >= 0.40]

        NEIGHBOR_COUNT33[i] = len(valid)

        if len(valid):

            weights = row[valid]

            NEIGHBOR_AGREE33[i] = (
                weights
                * (YAX33[valid] == YTR33[i])
            ).sum() / weights.sum()

            for j in valid:

                NEIGHBOR_ROWS33.append({
                    "train_index": i,
                    "aux_index": int(j),
                    "train_label": int(YTR33[i]),
                    "aux_label": int(YAX33[j]),
                    "similarity": float(row[j])
                })

    if start % 1024 == 0:

        print(
            "Neighborhood audit:",
            stop, "/", len(TRAIN33)
        )

NEIGHBOR_DF33 = pd.DataFrame(
    NEIGHBOR_ROWS33,
    columns=[
        "train_index", "aux_index",
        "train_label", "aux_label",
        "similarity"
    ]
)

NEIGHBOR_SUMMARY33 = []

for label in range(3):

    mask = (
        (YTR33 == label)
        & np.isfinite(NEIGHBOR_AGREE33)
    )

    NEIGHBOR_SUMMARY33.append({
        "label": label,
        "training_samples": int(
            (YTR33 == label).sum()
        ),
        "samples_with_neighbors": int(mask.sum()),
        "mean_label_agreement": (
            float(NEIGHBOR_AGREE33[mask].mean())
            if mask.any() else np.nan
        )
    })

NEIGHBOR_SUMMARY_DF33 = pd.DataFrame(
    NEIGHBOR_SUMMARY33
)

table33(
    NEIGHBOR_SUMMARY_DF33,
    "stage33_cross_dataset_label_agreement"
)

print(
    NEIGHBOR_SUMMARY_DF33.to_string(
        index=False
    )
)

del XTR33, XAX33, VECT33
gc.collect()

# ============================================================
# STEP 456 — TRAINING RELIABILITY INVESTIGATION
# ============================================================

section33("STEP 456 — TRAINING RELIABILITY")

RELIABILITY_DF33 = pd.DataFrame({
    "sample_id": IDTR33,
    "label": YTR33,
    "fold": FOLDS33,
    "group_id": TRAIN33.group_id.to_numpy(),
    "oof_true_probability": TRUE_PROB33,
    "correct_model_votes": OOF_VOTES33,
    "normalized_entropy": ENTROPY33,
    "reliability_score": OOF_RELIABILITY33,
    "model_disagreement": OOF_DISAGREEMENT33,
    "auxiliary_max_similarity": MAX_SIM33,
    "auxiliary_neighbor_count": NEIGHBOR_COUNT33,
    "auxiliary_label_agreement": NEIGHBOR_AGREE33
})

RELIABILITY_PATH33 = (
    AUD33 / "stage33_private_training_reliability.csv"
)

RELIABILITY_DF33.to_csv(
    RELIABILITY_PATH33,
    index=False
)

upload33(RELIABILITY_PATH33)

REL_SUMMARY33 = []

for label in range(3):

    mask = YTR33 == label

    REL_SUMMARY33.append({
        "label": label,
        "samples": int(mask.sum()),
        "all_three_models_wrong": int(
            ((OOF_VOTES33 == 0) & mask).sum()
        ),
        "all_three_models_correct": int(
            ((OOF_VOTES33 == 3) & mask).sum()
        ),
        "mean_true_probability": float(
            TRUE_PROB33[mask].mean()
        ),
        "mean_reliability": float(
            OOF_RELIABILITY33[mask].mean()
        ),
        "mean_entropy": float(
            ENTROPY33[mask].mean()
        ),
        "model_disagreement_rate": float(
            OOF_DISAGREEMENT33[mask].mean()
        )
    })

REL_DF33 = pd.DataFrame(REL_SUMMARY33)

table33(
    REL_DF33,
    "stage33_training_reliability_by_class"
)

print(REL_DF33.to_string(index=False))

# These scores identify model difficulty.
# They are not verified annotation-error probabilities.

# ============================================================
# STEP 457 — LOCK RELIABILITY-AWARE SUPERVISION
# ============================================================

section33("STEP 457 — LOCK TRAINING SUPERVISION")

ONEHOT33 = np.eye(3)[YTR33]

# E1: ordinary hard targets.
HARD33 = ONEHOT33.copy()

# E2: standard label smoothing.
SMOOTH33 = 0.9 * ONEHOT33 + 0.1 / 3

# E3: bounded reliability weighting.
# Retain every training sample.
WEIGHTS33 = (
    0.60 + 0.40 * OOF_RELIABILITY33
)

# Normalize within each class to preserve
# the total original class contribution.

for label in range(3):

    mask = YTR33 == label

    WEIGHTS33[mask] /= (
        WEIGHTS33[mask].mean()
    )

# E4: class-stratified shuffled weights.
# Same weight distribution, no sample-specific meaning.

RANDOM_WEIGHTS33 = WEIGHTS33.copy()

rng33 = np.random.default_rng(2026)

for label in range(3):

    mask = YTR33 == label

    RANDOM_WEIGHTS33[mask] = rng33.permutation(
        WEIGHTS33[mask]
    )

# E5: limited OOF-based soft supervision.
# Original annotation retains at least 80% weight.

ALPHA33 = (
    0.05
    + 0.15 * (1 - OOF_RELIABILITY33)
)

SOFT33 = (
    (1 - ALPHA33[:, None]) * ONEHOT33
    + ALPHA33[:, None] * OOF_MEAN33
)

# E6: reliability-aware soft targets
# with explicit neutral/polar boundary supervision.

# Neutral-boundary difficulty:
# teacher disagreement between neutral and polar.

NEUTRAL_PROB33 = OOF_MEAN33[:, 1]

BOUNDARY_DIFFICULTY33 = (
    1 - np.abs(
        2 * NEUTRAL_PROB33 - 1
    )
)

BOUNDARY_WEIGHTS33 = (
    1 + 0.5 * BOUNDARY_DIFFICULTY33
)

BOUNDARY_WEIGHTS33 /= (
    BOUNDARY_WEIGHTS33.mean()
)

BOUNDARY_LAMBDA33 = 0.20

for target in [HARD33, SMOOTH33, SOFT33]:

    require33(
        np.allclose(
            target.sum(axis=1), 1
        ),
        "Invalid soft target distribution."
    )

    require33(
        np.array_equal(
            target.argmax(axis=1),
            YTR33
        ),
        "Original label changed."
    )

SUPERVISION33 = (
    AUD33 / "stage33_locked_supervision.npz"
)

np.savez_compressed(
    SUPERVISION33,
    sample_id=IDTR33,
    labels=YTR33,
    fold_id=FOLDS33,
    oof_probabilities=OOF33,
    reliability=OOF_RELIABILITY33,
    hard_targets=HARD33,
    smoothed_targets=SMOOTH33,
    soft_targets=SOFT33,
    reliability_weights=WEIGHTS33,
    random_weights=RANDOM_WEIGHTS33,
    boundary_weights=BOUNDARY_WEIGHTS33,
    alpha=ALPHA33
)

upload33(SUPERVISION33)

EXPERIMENTS33 = [
    "E1_standard",
    "E2_label_smoothing",
    "E3_reliability_weighting",
    "E4_random_weighting",
    "E5_reliability_soft_targets",
    "E6_RGBL"
]

PROTOCOL33 = {
    "stage": 33,
    "method": "Reliability-Guided Boundary Learning",
    "novelty_verified": False,
    "model": MODEL33,
    "model_revision": REV33,
    "seed": SEED33,
    "max_length": MAXLEN33,
    "epochs": EPOCHS33,
    "microbatch": MICRO33,
    "accumulation": ACCUM33,
    "learning_rate": LR33,
    "weight_decay": WD33,
    "warmup_fraction": 0.1,
    "gradient_clip": 1.0,
    "selection": "fixed_final_epoch",
    "boundary_lambda": BOUNDARY_LAMBDA33,
    "supervision_sha256": sha33(SUPERVISION33),
    "source_sha256": sha33(SOURCE33),
    "train_membership_sha256": sha33(
        PART33 / "seed42_train.csv"
    ),
    "validation_membership_sha256": sha33(
        PART33 / "seed42_val.csv"
    ),
    "oof_manifest": OOF_MANIFEST33,
    "experiments": EXPERIMENTS33,
    "auxiliary_neighborhoods_used_for_training": False,
    "training_labels_changed": False,
    "training_samples_removed": False,
    "primary_candidate": "E6_RGBL",
    "primary_control": "E5_reliability_soft_targets",
    "minimum_historical_gain": 0.02,
    "aspirational_macro_f1": 0.87,
    "test_evaluation": False,
    "external_evaluation": False
}

CONFIG33 = hashtext33(
    json.dumps(
        PROTOCOL33,
        sort_keys=True
    )
)

PROTOCOL33["config_hash"] = CONFIG33

PROTOCOL_PATH33 = (
    AUD33 / "stage33_protocol.json"
)

json33(PROTOCOL_PATH33, PROTOCOL33)

upload33(PROTOCOL_PATH33)

print("Protocol hash:", CONFIG33)
print("Original labels preserved: YES")
print("Training samples removed: 0")
print("Soft-target alpha range:", ALPHA33.min(), ALPHA33.max())
print("Reliability weight range:", WEIGHTS33.min(), WEIGHTS33.max())

# ============================================================
# STEP 458 — CONTROLLED TRAINING ENGINE
# ============================================================

section33("STEP 458 — CONTROLLED TRAINING")

TOKENIZER33 = AutoTokenizer.from_pretrained(
    MODEL33,
    revision=REV33
)

def tokenize33(df):

    return dict(
        TOKENIZER33(
            df.model_text.tolist(),
            truncation=True,
            max_length=MAXLEN33,
            padding="max_length",
            return_tensors="pt"
        )
    )

TRTOK33 = tokenize33(TRAIN33)
VATOK33 = tokenize33(VAL33)

def tokenhash33(tokens):

    return {
        hashlib.sha256(
            row.numpy().astype(
                np.int32
            ).tobytes()
        ).hexdigest()
        for row in tokens["input_ids"]
    }

require33(
    not tokenhash33(TRTOK33)
    & tokenhash33(VATOK33),
    "Training-validation token leakage."
)

def metrics33(y, p):

    p = np.asarray(p, dtype=np.float64)

    p = np.clip(p, 1e-12, 1)

    p /= p.sum(axis=1, keepdims=True)

    pred = p.argmax(axis=1)

    f1s = f1_score(
        y, pred,
        labels=[0, 1, 2],
        average=None,
        zero_division=0
    )

    confidence = p.max(axis=1)
    correct = pred == y

    bins = np.minimum(
        (confidence * 15).astype(int),
        14
    )

    ece = 0.0

    for b in range(15):

        mask = bins == b

        if mask.any():

            ece += mask.mean() * abs(
                correct[mask].mean()
                - confidence[mask].mean()
            )

    return {
        "accuracy": float(
            accuracy_score(y, pred)
        ),
        "macro_f1": float(f1s.mean()),
        "macro_precision": float(
            precision_score(
                y, pred,
                labels=[0, 1, 2],
                average="macro",
                zero_division=0
            )
        ),
        "macro_recall": float(
            recall_score(
                y, pred,
                labels=[0, 1, 2],
                average="macro",
                zero_division=0
            )
        ),
        "negative_f1": float(f1s[0]),
        "neutral_f1": float(f1s[1]),
        "positive_f1": float(f1s[2]),
        "nll": float(
            -np.log(
                p[np.arange(len(y)), y]
            ).mean()
        ),
        "brier": float(
            (
                (p - np.eye(3)[y])**2
            ).sum(axis=1).mean()
        ),
        "ece": float(ece)
    }

@torch.no_grad()
def evaluate33(model):

    model.eval()

    logits = []

    for start in range(0, len(YVA33), 32):

        batch = {
            k: v[start:start+32].to(DEVICE33)
            for k, v in VATOK33.items()
        }

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16
        ):

            output = model(**batch).logits

        logits.append(
            output.float().cpu().numpy()
        )

    logits = np.concatenate(logits)

    p = torch.softmax(
        torch.tensor(logits),
        dim=-1
    ).numpy()

    return logits, p

TARGETS33 = {
    "E1_standard": HARD33,
    "E2_label_smoothing": SMOOTH33,
    "E3_reliability_weighting": HARD33,
    "E4_random_weighting": HARD33,
    "E5_reliability_soft_targets": SOFT33,
    "E6_RGBL": SOFT33
}

SAMPLE_WEIGHTS33 = {
    name: np.ones(len(YTR33))
    for name in EXPERIMENTS33
}

SAMPLE_WEIGHTS33[
    "E3_reliability_weighting"
] = WEIGHTS33

SAMPLE_WEIGHTS33[
    "E4_random_weighting"
] = RANDOM_WEIGHTS33

ORDERS33 = [
    np.random.default_rng(
        SEED33 + epoch
    ).permutation(len(YTR33))
    for epoch in range(EPOCHS33)
]

def verify_remote33(name, expected_sha):

    require33(
        name in REMOTE33,
        f"Missing remote asset: {name}"
    )

    a = api33(
        "GET", REMOTE33[name]["url"]
    ).json()

    require33(
        a.get("digest")
        == f"sha256:{expected_sha}",
        f"Remote digest mismatch: {name}"
    )

def resume33(name):

    candidates = [
        a for a in REMOTE33
        if a.startswith(
            f"{name}_completed_"
        )
        and a.endswith(".json")
    ]

    valid = []

    for asset in candidates:

        path = recover33(
            TAG33, asset, ".json"
        )

        meta = json.loads(
            path.read_text()
        )

        if meta.get("config_hash") == CONFIG33:

            valid.append(meta)

    require33(
        len(valid) <= 1,
        "Multiple matching completed runs."
    )

    if not valid:
        return None

    meta = valid[0]

    verify_remote33(
        meta["checkpoint_asset"],
        meta["checkpoint_sha256"]
    )

    verify_remote33(
        meta["prediction_asset"],
        meta["prediction_sha256"]
    )

    path = recover33(
        TAG33,
        meta["prediction_asset"],
        ".npz"
    )

    with np.load(path, allow_pickle=False) as z:

        require33(
            np.array_equal(
                z["sample_id"].astype(str),
                IDVA33
            ),
            "Recovered sample mismatch."
        )

        require33(
            np.array_equal(
                z["labels"], YVA33
            ),
            "Recovered label mismatch."
        )

        p = z["probabilities"].copy()

    require33(
        abs(
            metrics33(YVA33, p)["macro_f1"]
            - meta["result"]["macro_f1"]
        ) < 1e-8,
        "Recovered metric mismatch."
    )

    print("RESUMED:", name)

    return meta, p

def train33(name):

    recovered = resume33(name)

    if recovered is not None:
        return recovered

    start_time = time.time()

    seed33()

    model = (
        AutoModelForSequenceClassification
        .from_pretrained(
            MODEL33,
            revision=REV33,
            num_labels=3
        )
        .float()
        .to(DEVICE33)
    )

    require33(
        all(
            p.dtype == torch.float32
            for p in model.parameters()
            if p.requires_grad
        ),
        "FP32 training parameter check failed."
    )

    # Reset RNG identically for every experiment.
    seed33()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR33,
        weight_decay=WD33
    )

    effective = MICRO33 * ACCUM33

    total_updates = (
        math.ceil(len(YTR33) / effective)
        * EPOCHS33
    )

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(
            total_updates * 0.1
        ),
        num_training_steps=total_updates
    )

    scaler = torch.amp.GradScaler("cuda")

    targets = torch.tensor(
        TARGETS33[name],
        dtype=torch.float32
    )

    weights = torch.tensor(
        SAMPLE_WEIGHTS33[name],
        dtype=torch.float32
    )

    boundary_weights = torch.tensor(
        BOUNDARY_WEIGHTS33,
        dtype=torch.float32
    )

    history = []

    attempted = 0
    successful = 0

    for epoch in range(EPOCHS33):

        model.train()

        order = ORDERS33[epoch]

        optimizer.zero_grad(
            set_to_none=True
        )

        losses = []
        boundary_losses = []

        for ws in range(
            0, len(order), effective
        ):

            window = order[
                ws:ws+effective
            ]

            for ms in range(
                0, len(window), MICRO33
            ):

                idx = torch.as_tensor(
                    window[ms:ms+MICRO33],
                    dtype=torch.long
                )

                batch = {
                    k: v[idx].to(DEVICE33)
                    for k, v in TRTOK33.items()
                }

                q = targets[idx].to(
                    DEVICE33
                )

                w = weights[idx].to(
                    DEVICE33
                )

                bw = boundary_weights[idx].to(
                    DEVICE33
                )

                with torch.autocast(
                    device_type="cuda",
                    dtype=torch.float16
                ):

                    logits = model(
                        **batch
                    ).logits.float()

                    logp = F.log_softmax(
                        logits, dim=-1
                    )

                    # Soft cross-entropy.
                    individual = -(
                        q * logp
                    ).sum(dim=1)

                    individual = (
                        individual * w
                    )

                    if name == "E6_RGBL":

                        # Neutral vs. polar logit.
                        polar_logit = torch.logsumexp(
                            logits[:, [0, 2]],
                            dim=1
                        )

                        neutral_logit = (
                            logits[:, 1]
                            - polar_logit
                        )

                        boundary_loss = (
                            F.binary_cross_entropy_with_logits(
                                neutral_logit,
                                q[:, 1],
                                reduction="none"
                            )
                        )

                        individual = (
                            individual
                            + BOUNDARY_LAMBDA33
                            * bw
                            * boundary_loss
                        )

                        boundary_losses.extend(
                            boundary_loss.detach()
                            .cpu().tolist()
                        )

                    loss = (
                        individual.sum()
                        / len(window)
                    )

                require33(
                    torch.isfinite(loss).item(),
                    f"Nonfinite loss: {name}"
                )

                scaler.scale(loss).backward()

                losses.extend(
                    individual.detach()
                    .cpu().tolist()
                )

            scaler.unscale_(optimizer)

            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0
            )

            old_scale = scaler.get_scale()

            scaler.step(optimizer)
            scaler.update()

            attempted += 1

            if scaler.get_scale() >= old_scale:

                scheduler.step()
                successful += 1

            optimizer.zero_grad(
                set_to_none=True
            )

        _, p = evaluate33(model)

        result = metrics33(YVA33, p)

        row = {
            "experiment": name,
            "epoch": epoch + 1,
            "training_loss": float(
                np.mean(losses)
            ),
            "boundary_loss": (
                float(np.mean(boundary_losses))
                if boundary_losses else 0.0
            ),
            "attempted_updates": attempted,
            "successful_updates": successful,
            **result
        }

        history.append(row)

        print(
            f"{name} | "
            f"epoch {epoch+1}/{EPOCHS33} | "
            f"loss={row['training_loss']:.5f} | "
            f"F1={result['macro_f1']:.6f} | "
            f"neutral={result['neutral_f1']:.6f}"
        )

    require33(
        attempted == total_updates,
        "Optimization budget mismatch."
    )

    checkpoint = (
        CKPT33 / f"{name}_model.pt"
    )

    state = {
        k: (
            v.detach().cpu().half()
            if v.is_floating_point()
            else v.detach().cpu()
        )
        for k, v in model.state_dict().items()
    }

    torch.save(state, checkpoint)

    del state

    # Replay actual archived weights.
    state = torch.load(
        checkpoint,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(
        state, strict=True
    )

    del state

    logits, p = evaluate33(model)

    result = metrics33(YVA33, p)

    pred_path = (
        PRED33 / f"{name}_val.npz"
    )

    np.savez_compressed(
        pred_path,
        sample_id=IDVA33,
        labels=YVA33,
        logits=logits,
        probabilities=p
    )

    meta = {
        "experiment": name,
        "config_hash": CONFIG33,
        "parameters": sum(
            p.numel()
            for p in model.parameters()
        ),
        "attempted_updates": attempted,
        "successful_updates": successful,
        "result": result,
        "history": history,
        "checkpoint_asset": upload33(
            checkpoint
        ),
        "checkpoint_sha256": sha33(
            checkpoint
        ),
        "prediction_asset": upload33(
            pred_path
        ),
        "prediction_sha256": sha33(
            pred_path
        ),
        "runtime_minutes": (
            time.time() - start_time
        ) / 60
    }

    meta_path = (
        AUD33 / f"{name}_completed.json"
    )

    json33(meta_path, meta)
    upload33(meta_path)

    checkpoint.unlink()

    del model, optimizer, scheduler, scaler

    gc.collect()
    torch.cuda.empty_cache()

    return meta, p

RESULTS33 = []
HISTORY33 = []
PROBS33 = {}
FAILURES33 = []

for name in EXPERIMENTS33:

    section33(f"TRAINING — {name}")

    try:

        meta, p = train33(name)

        PROBS33[name] = p

        HISTORY33.extend(
            meta["history"]
        )

        RESULTS33.append({
            "experiment": name,
            "parameters": meta["parameters"],
            "attempted_updates": meta[
                "attempted_updates"
            ],
            "successful_updates": meta[
                "successful_updates"
            ],
            "runtime_minutes": meta[
                "runtime_minutes"
            ],
            **meta["result"]
        })

    except Exception as exc:

        failure = {
            "experiment": name,
            "type": type(exc).__name__,
            "message": str(exc).replace(
                TOKEN33, "[REDACTED]"
            )
        }

        FAILURES33.append(failure)

        print("FAILED:", failure)

        gc.collect()
        torch.cuda.empty_cache()

    finally:

        json33(
            AUD33 / "stage33_failures.json",
            FAILURES33
        )

        upload33(
            AUD33 / "stage33_failures.json"
        )

require33(
    bool(RESULTS33),
    "No experiment completed."
)

RESULT_DF33 = pd.DataFrame(
    RESULTS33
).sort_values(
    "macro_f1",
    ascending=False
)

HISTORY_DF33 = pd.DataFrame(HISTORY33)

table33(
    RESULT_DF33,
    "stage33_model_comparison"
)

table33(
    HISTORY_DF33,
    "stage33_training_history"
)

print(RESULT_DF33.to_string(index=False))

ALIGNED33 = (
    PRED33 / "stage33_aligned_validation.npz"
)

np.savez_compressed(
    ALIGNED33,
    sample_id=IDVA33,
    labels=YVA33,
    group_id=VAL33.group_id.to_numpy(),
    model_names=np.array(list(PROBS33)),
    probabilities=np.stack(
        list(PROBS33.values()),
        axis=1
    )
)

upload33(ALIGNED33)

# ============================================================
# STEP 459 — STATISTICAL ANALYSIS AND PUBLICATION FIGURES
# ============================================================

section33("STEP 459 — STATISTICS AND FIGURES")

def fast_f133(y, pred):

    cm = np.bincount(
        3 * y + pred,
        minlength=9
    ).reshape(3, 3)

    denominator = (
        cm.sum(axis=0)
        + cm.sum(axis=1)
    )

    return float(
        np.divide(
            2 * np.diag(cm),
            denominator,
            out=np.zeros(3),
            where=denominator > 0
        ).mean()
    )

ALL_COMPARE33 = {
    **PROBS33,
    "historical_best": BEST_HIST_P33
}

GROUPS33 = VAL33.group_id.to_numpy()

MEMBERS33 = [
    np.flatnonzero(GROUPS33 == group)
    for group in np.unique(GROUPS33)
]

PAIRS33 = []

for name in EXPERIMENTS33:

    if name != "E1_standard":

        PAIRS33.append(
            (name, "E1_standard")
        )

for name in [
    "E2_label_smoothing",
    "E3_reliability_weighting",
    "E4_random_weighting",
    "E5_reliability_soft_targets",
    "historical_best"
]:

    PAIRS33.append(
        ("E6_RGBL", name)
    )

PAIRS33.append((
    "E3_reliability_weighting",
    "E4_random_weighting"
))

COMPARISONS33 = []
BOOT_ARRAYS33 = {}

for candidate, reference in PAIRS33:

    if (
        candidate not in ALL_COMPARE33
        or reference not in ALL_COMPARE33
    ):
        continue

    a = ALL_COMPARE33[
        candidate
    ].argmax(axis=1)

    b = ALL_COMPARE33[
        reference
    ].argmax(axis=1)

    delta = (
        fast_f133(YVA33, a)
        - fast_f133(YVA33, b)
    )

    rng = np.random.default_rng(2026)

    boot = np.empty(BOOT33)

    for j in range(BOOT33):

        sampled = rng.integers(
            0,
            len(MEMBERS33),
            len(MEMBERS33)
        )

        indices = np.concatenate([
            MEMBERS33[k]
            for k in sampled
        ])

        boot[j] = (
            fast_f133(
                YVA33[indices],
                a[indices]
            )
            - fast_f133(
                YVA33[indices],
                b[indices]
            )
        )

    low, high = np.quantile(
        boot, [0.025, 0.975]
    )

    gained = int(
        ((a == YVA33) & (b != YVA33)).sum()
    )

    lost = int(
        ((a != YVA33) & (b == YVA33)).sum()
    )

    p_value = (
        binomtest(
            min(gained, lost),
            gained + lost,
            0.5
        ).pvalue
        if gained + lost else 1.0
    )

    COMPARISONS33.append({
        "candidate": candidate,
        "reference": reference,
        "macro_f1_delta": delta,
        "ci_lower": low,
        "ci_upper": high,
        "gained": gained,
        "lost": lost,
        "mcnemar_p": p_value
    })

    BOOT_ARRAYS33[
        f"{candidate}_vs_{reference}"
    ] = boot

COMPARE_DF33 = pd.DataFrame(
    COMPARISONS33
)

if len(COMPARE_DF33):

    p = COMPARE_DF33.mcnemar_p.to_numpy()

    order = np.argsort(p)

    adjusted = np.empty(len(p))

    running = 0.0

    for rank, index in enumerate(order):

        running = max(
            running,
            (len(p) - rank) * p[index]
        )

        adjusted[index] = min(
            running, 1.0
        )

    COMPARE_DF33[
        "holm_mcnemar_p"
    ] = adjusted

    table33(
        COMPARE_DF33,
        "stage33_paired_comparisons"
    )

    boot_path = (
        PRED33 / "stage33_bootstrap.npz"
    )

    np.savez_compressed(
        boot_path,
        **BOOT_ARRAYS33
    )

    upload33(boot_path)

    print(
        COMPARE_DF33.to_string(
            index=False
        )
    )

ERROR_ROWS33 = []

for name, p in ALL_COMPARE33.items():

    pred = p.argmax(axis=1)

    false_neutral = int(
        ((YVA33 != 1) & (pred == 1)).sum()
    )

    missed_neutral = int(
        ((YVA33 == 1) & (pred != 1)).sum()
    )

    reversal = int((
        ((YVA33 == 0) & (pred == 2))
        | ((YVA33 == 2) & (pred == 0))
    ).sum())

    errors = int(
        (pred != YVA33).sum()
    )

    ERROR_ROWS33.append({
        "experiment": name,
        "errors": errors,
        "false_neutral": false_neutral,
        "missed_neutral": missed_neutral,
        "polarity_reversal": reversal,
        "neutral_related_fraction": (
            (false_neutral + missed_neutral)
            / errors
            if errors else 0.0
        )
    })

ERROR_DF33 = pd.DataFrame(ERROR_ROWS33)

table33(
    ERROR_DF33,
    "stage33_error_decomposition"
)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "svg.fonttype": "none"
})

CAPTIONS33 = {}

def figure33(fig, name, caption):

    fig.tight_layout()

    for ext in ["png", "pdf", "svg"]:

        fig.savefig(
            FIG33 / f"{name}.{ext}",
            dpi=600 if ext == "png" else 300,
            bbox_inches="tight"
        )

    CAPTIONS33[name] = caption

    plt.show()
    plt.close(fig)

CLASS_NAMES33 = [
    "Negative", "Neutral", "Positive"
]

COLORS33 = [
    "#B85C5C", "#8C969F", "#438A78"
]

# Figure 1: training reliability distributions.

fig, ax = plt.subplots(figsize=(8, 4))

for label in range(3):

    ax.hist(
        OOF_RELIABILITY33[YTR33 == label],
        bins=np.linspace(0, 1, 26),
        density=True,
        histtype="step",
        linewidth=1.7,
        label=CLASS_NAMES33[label],
        color=COLORS33[label]
    )

ax.set_xlabel("OOF reliability score")
ax.set_ylabel("Density")
ax.legend(frameon=False)

figure33(
    fig,
    "stage33_01_reliability_distribution",
    "Training-only out-of-fold reliability distributions."
)

# Figure 2: persistent OOF errors by class.

fig, ax = plt.subplots(figsize=(6, 4))

rates = (
    REL_DF33.all_three_models_wrong
    / REL_DF33.samples * 100
)

bars = ax.bar(
    CLASS_NAMES33,
    rates,
    color=COLORS33
)

ax.bar_label(
    bars, fmt="%.2f%%", padding=3
)

ax.set_ylabel("All three OOF models wrong (%)")

figure33(
    fig,
    "stage33_02_oof_common_errors",
    "Common training errors across three OOF backbones."
)

# Figure 3: cross-dataset label agreement.

fig, ax = plt.subplots(figsize=(6, 4))

bars = ax.bar(
    CLASS_NAMES33,
    NEIGHBOR_SUMMARY_DF33.mean_label_agreement * 100,
    color=COLORS33
)

ax.set_ylim(0, 100)
ax.set_ylabel("Weighted label agreement (%)")

figure33(
    fig,
    "stage33_03_cross_dataset_agreement",
    "Lexical neighborhood label agreement between BECS and BLUGE."
)

# Figure 4: reliability versus random weights.

fig, ax = plt.subplots(figsize=(8, 4))

ax.scatter(
    OOF_RELIABILITY33,
    RANDOM_WEIGHTS33,
    s=4,
    alpha=0.12,
    label="Shuffled control",
    color="#8C969F"
)

ax.scatter(
    OOF_RELIABILITY33,
    WEIGHTS33,
    s=4,
    alpha=0.4,
    label="Reliability weighting",
    color="#438A78"
)

ax.set_xlabel("OOF reliability")
ax.set_ylabel("Training weight")
ax.legend(frameon=False)

figure33(
    fig,
    "stage33_04_weighting_controls",
    "Reliability weights and class-stratified random control."
)

# Figure 5: overall macro-F1.

fig, ax = plt.subplots(figsize=(9, 4.5))

bars = ax.barh(
    RESULT_DF33.experiment,
    RESULT_DF33.macro_f1 * 100,
    color=[
        "#438A78"
        if n == "E6_RGBL"
        else "#6685A3"
        for n in RESULT_DF33.experiment
    ]
)

ax.bar_label(
    bars, fmt="%.2f", padding=3
)

ax.axvline(
    HISTORICAL33 * 100,
    linestyle="--",
    color="#555555",
    label="Historical development best"
)

ax.set_xlim(0, 100)
ax.set_xlabel("Macro-F1 (%)")
ax.legend(frameon=False)

figure33(
    fig,
    "stage33_05_macro_f1",
    "Fixed-budget comparison of reliability-aware training."
)

# Figure 6: class-wise F1.

fig, ax = plt.subplots(figsize=(10, 4.5))

RESULT_DF33.set_index(
    "experiment"
)[[
    "negative_f1",
    "neutral_f1",
    "positive_f1"
]].mul(100).plot.bar(
    ax=ax,
    color=COLORS33
)

ax.set_ylabel("F1 (%)")
ax.set_xlabel("")
ax.legend(frameon=False)

plt.setp(
    ax.get_xticklabels(),
    rotation=20,
    ha="right"
)

figure33(
    fig,
    "stage33_06_classwise_f1",
    "Class-specific performance across all controls."
)

# Figure 7: learning curves.

fig, ax = plt.subplots(figsize=(9, 4.5))

for name, df in HISTORY_DF33.groupby(
    "experiment"
):

    ax.plot(
        df.epoch,
        df.macro_f1 * 100,
        marker="o",
        label=name
    )

ax.set_xlabel("Epoch")
ax.set_ylabel("Macro-F1 (%)")
ax.legend(
    frameon=False,
    fontsize=8
)

figure33(
    fig,
    "stage33_07_learning_curves",
    "Development learning curves under matched training budgets."
)

# Figure 8: error decomposition.

fig, ax = plt.subplots(figsize=(10, 4.5))

ERROR_DF33.set_index(
    "experiment"
)[[
    "false_neutral",
    "missed_neutral",
    "polarity_reversal"
]].plot.barh(
    stacked=True,
    ax=ax,
    color=[
        "#C49A63",
        "#8C969F",
        "#B85C5C"
    ]
)

ax.set_xlabel("Misclassified samples")
ax.set_ylabel("")
ax.legend(frameon=False)

figure33(
    fig,
    "stage33_08_error_decomposition",
    "Neutral-related errors and polarity reversals."
)

# Figure 9: calibration.

fig, ax = plt.subplots(figsize=(9, 4))

bars = ax.barh(
    RESULT_DF33.experiment,
    RESULT_DF33.ece * 100,
    color="#6685A3"
)

ax.bar_label(
    bars, fmt="%.2f", padding=3
)

ax.set_xlabel("Expected calibration error (%)")

figure33(
    fig,
    "stage33_09_calibration",
    "Calibration across reliability-aware objectives."
)

# Figure 10: paired confidence intervals.

if len(COMPARE_DF33):

    subset = COMPARE_DF33[
        COMPARE_DF33.candidate == "E6_RGBL"
    ]

    if len(subset):

        fig, ax = plt.subplots(
            figsize=(9, 5)
        )

        delta = subset.macro_f1_delta.to_numpy()
        low = subset.ci_lower.to_numpy()
        high = subset.ci_upper.to_numpy()

        positions = np.arange(len(subset))

        ax.errorbar(
            delta * 100,
            positions,
            xerr=np.vstack([
                np.maximum(0, delta-low),
                np.maximum(0, high-delta)
            ]) * 100,
            fmt="o",
            capsize=4,
            color="#438A78"
        )

        ax.axvline(
            0,
            linestyle="--",
            color="#555555"
        )

        ax.set_yticks(
            positions,
            subset.reference
        )

        ax.set_xlabel(
            "RGBL macro-F1 difference "
            "(percentage points)"
        )

        figure33(
            fig,
            "stage33_10_bootstrap",
            "Paired group-bootstrap confidence intervals."
        )

# Figure 11: proposed method confusion matrix.

if "E6_RGBL" in PROBS33:

    cm = confusion_matrix(
        YVA33,
        PROBS33["E6_RGBL"].argmax(axis=1),
        labels=[0, 1, 2]
    )

    fig, ax = plt.subplots(
        figsize=(5, 4.5)
    )

    image = ax.imshow(
        cm, cmap="Blues"
    )

    ax.set_xticks(
        range(3), CLASS_NAMES33
    )

    ax.set_yticks(
        range(3), CLASS_NAMES33
    )

    ax.set_xlabel("Predicted label")
    ax.set_ylabel("Reference label")

    for i in range(3):

        for j in range(3):

            ax.text(
                j, i, str(cm[i, j]),
                ha="center",
                va="center",
                color=(
                    "white"
                    if cm[i, j] > cm.max()/2
                    else "black"
                )
            )

    fig.colorbar(image, ax=ax)

    figure33(
        fig,
        "stage33_11_rgbl_confusion_matrix",
        "Confusion matrix of the RGBL pilot."
    )

json33(
    FIG33 / "figure_captions.json",
    CAPTIONS33
)

# ============================================================
# STEP 460 — FINAL BACKUP
# ============================================================

section33("STEP 460 — FINAL BACKUP")

BEST33 = RESULT_DF33.iloc[0].experiment

HIST_METRICS33 = metrics33(
    YVA33, BEST_HIST_P33
)

PROPOSED33 = (
    metrics33(
        YVA33, PROBS33["E6_RGBL"]
    )
    if "E6_RGBL" in PROBS33
    else None
)

METRIC_ROWS33 = []

if PROPOSED33 is not None:

    for metric in HIST_METRICS33:

        old = HIST_METRICS33[metric]
        new = PROPOSED33[metric]

        lower_is_better = metric in {
            "nll", "brier", "ece"
        }

        improved = (
            new < old
            if lower_is_better
            else new > old
        )

        METRIC_ROWS33.append({
            "metric": metric,
            "historical_best": old,
            "RGBL": new,
            "difference": new - old,
            "improved": bool(improved)
        })

METRIC_DF33 = pd.DataFrame(
    METRIC_ROWS33
)

if len(METRIC_DF33):

    table33(
        METRIC_DF33,
        "stage33_historical_metric_comparison"
    )

    print(
        METRIC_DF33.to_string(
            index=False
        )
    )

primary33 = (
    COMPARE_DF33[
        (COMPARE_DF33.candidate == "E6_RGBL")
        & (
            COMPARE_DF33.reference
            == "E5_reliability_soft_targets"
        )
    ]
    if len(COMPARE_DF33)
    else pd.DataFrame()
)

hist_comparison33 = (
    COMPARE_DF33[
        (COMPARE_DF33.candidate == "E6_RGBL")
        & (
            COMPARE_DF33.reference
            == "historical_best"
        )
    ]
    if len(COMPARE_DF33)
    else pd.DataFrame()
)

metrics_improved33 = (
    int(METRIC_DF33.improved.sum())
    if len(METRIC_DF33)
    else 0
)

strict_gate33 = bool(
    len(RESULTS33) == len(EXPERIMENTS33)
    and PROPOSED33 is not None
    and len(primary33) == 1
    and len(hist_comparison33) == 1
    and primary33.iloc[0].ci_lower > 0
    and hist_comparison33.iloc[0].ci_lower > 0
    and hist_comparison33.iloc[0].macro_f1_delta >= 0.02
    and metrics_improved33 == 10
    and all(
        PROPOSED33["macro_f1"]
        > metrics33(YVA33, PROBS33[name])["macro_f1"]
        for name in EXPERIMENTS33
        if name != "E6_RGBL"
    )
)

SUMMARY33 = {
    "stage": 33,
    "config_hash": CONFIG33,
    "experiments_completed": len(RESULTS33),
    "experiments_planned": len(EXPERIMENTS33),
    "failures": FAILURES33,
    "training_samples": len(TRAIN33),
    "validation_samples": len(VAL33),
    "oof_models": OOF_MODELS33,
    "oof_folds": 3,
    "oof_complete_coverage": True,
    "training_labels_changed": False,
    "training_samples_removed": 0,
    "historical_models_analyzed": len(HIST_NAMES33),
    "historical_all_models_wrong": int(
        HIST_ALL_WRONG33.sum()
    ),
    "historical_all_models_correct": int(
        HIST_ALL_CORRECT33.sum()
    ),
    "historical_oracle_accuracy": float(
        HIST_CORRECT33.any(axis=1).mean()
    ),
    "training_all_three_oof_wrong": int(
        (OOF_VOTES33 == 0).sum()
    ),
    "best_development_model": BEST33,
    "best_development_result": metrics33(
        YVA33, PROBS33[BEST33]
    ),
    "proposed_result": PROPOSED33,
    "historical_best_result": HIST_METRICS33,
    "metrics_improved_over_historical": metrics_improved33,
    "strict_development_gate_passed": strict_gate33,
    "aspirational_87_percent_reached": bool(
        PROPOSED33 is not None
        and PROPOSED33["macro_f1"] >= 0.87
    ),
    "new_figures": len(CAPTIONS33),
    "novelty_verified": False,
    "architectural_superiority_established": False,
    "test_evaluation": False,
    "external_evaluation": False,
    "limitations": [
        "Single training seed.",
        "Repeatedly reused development cohort.",
        "OOF confidence is not annotation correctness.",
        "Lexical similarity is not semantic equivalence.",
        "Auxiliary label semantics require human verification.",
        "RGBL is an objective-level method, not a new backbone.",
        "Novelty requires independent literature verification.",
        "Bootstrap intervals are exploratory and unadjusted.",
        "No independent test confirmation."
    ],
    "decision": (
        "PROMISING DEVELOPMENT SIGNAL — "
        "INDEPENDENT CONFIRMATION REQUIRED"
        if strict_gate33
        else "RELIABILITY-GUIDED SUPERIORITY NOT ESTABLISHED"
    )
}

SUMMARY_PATH33 = (
    AUD33 / "stage33_final_summary.json"
)

json33(SUMMARY_PATH33, SUMMARY33)

TOKEN_DIR33 = ROOT33 / "tokenizer_config"
TOKEN_DIR33.mkdir(exist_ok=True)

TOKENIZER33.save_pretrained(TOKEN_DIR33)

from transformers import AutoConfig

AutoConfig.from_pretrained(
    MODEL33,
    revision=REV33,
    num_labels=3
).save_pretrained(TOKEN_DIR33)

ARCHIVE33 = (
    ROOT33 / "stage33_private_archive.zip"
)

with zipfile.ZipFile(
    ARCHIVE33,
    "w",
    compression=zipfile.ZIP_DEFLATED
) as z:

    for folder in [
        AUD33, TAB33, FIG33,
        PRED33, TOKEN_DIR33
    ]:

        for path in folder.rglob("*"):

            if path.is_file():

                z.write(
                    path,
                    path.relative_to(ROOT33)
                )

    z.write(
        SOURCE33,
        SOURCE33.name
    )

upload33(ARCHIVE33)

# Public backup: aggregate results only.
# No raw sentences or sample-level reliability data.

LOCAL33 = (
    WORK33 / "sentiment_stage33_github"
)

ASKPASS33 = ROOT33 / "git_askpass.sh"

ASKPASS33.write_text(
    '#!/bin/sh\n'
    'case "$1" in\n'
    '*Username*) echo "x-access-token" ;;\n'
    '*) echo "$GITHUB_STAGE33_TOKEN" ;;\n'
    'esac\n'
)

ASKPASS33.chmod(0o700)

env33 = os.environ.copy()

env33.update({
    "GIT_ASKPASS": str(ASKPASS33),
    "GIT_TERMINAL_PROMPT": "0",
    "GITHUB_STAGE33_TOKEN": TOKEN33
})

def git33(args, cwd=None):

    result = subprocess.run(
        ["git"] + args,
        cwd=cwd,
        env=env33,
        capture_output=True,
        text=True
    )

    if result.returncode:

        raise RuntimeError(
            result.stderr.replace(
                TOKEN33, "[REDACTED]"
            )
        )

    return result.stdout.strip()

try:

    if not (LOCAL33 / ".git").exists():

        git33([
            "clone",
            "--single-branch",
            "--branch", BRANCH33,
            f"https://github.com/{OWNER33}/{PUBLIC33}.git",
            str(LOCAL33)
        ])

    else:

        git33([
            "pull",
            "--ff-only",
            "origin",
            BRANCH33
        ], cwd=LOCAL33)

    DEST33 = LOCAL33 / "research_stage33"

    DEST33.mkdir(
        parents=True,
        exist_ok=True
    )

    for folder in [TAB33, FIG33]:

        shutil.copytree(
            folder,
            DEST33 / folder.name,
            dirs_exist_ok=True
        )

    for path in [
        SOURCE33,
        PROTOCOL_PATH33,
        AUD33 / "stage33_oof_manifest.json"
    ]:

        shutil.copy2(
            path,
            DEST33 / path.name
        )

    save_summary33 = (
        DEST33 / "stage33_final_summary.json"
    )

    json33(save_summary33, SUMMARY33)

    git33([
        "config",
        "user.name",
        "Research"
    ], cwd=LOCAL33)

    git33([
        "config",
        "user.email",
        "research@users.noreply.github.com"
    ], cwd=LOCAL33)

    git33([
        "add",
        "research_stage33"
    ], cwd=LOCAL33)

    if git33([
        "status", "--porcelain"
    ], cwd=LOCAL33):

        git33([
            "commit",
            "-m",
            "research: stage33 reliability-guided boundary pilot"
        ], cwd=LOCAL33)

        git33([
            "push",
            "origin",
            BRANCH33
        ], cwd=LOCAL33)

    local_commit33 = git33(
        ["rev-parse", "HEAD"],
        cwd=LOCAL33
    )

    remote_commit33 = git33([
        "ls-remote",
        "origin",
        f"refs/heads/{BRANCH33}"
    ], cwd=LOCAL33).split()[0]

    require33(
        local_commit33 == remote_commit33,
        "Public commit verification failed."
    )

    SUMMARY33["github_synchronized"] = True

    SUMMARY33["public_commit"] = (
        local_commit33
    )

    SUMMARY33["figure_inventory"] = {
        ext: len(
            list(LOCAL33.rglob(f"*.{ext}"))
        )
        for ext in ["png", "pdf", "svg"]
    }

except Exception as exc:

    SUMMARY33["github_synchronized"] = False

    SUMMARY33["public_backup_error"] = (
        str(exc).replace(
            TOKEN33, "[REDACTED]"
        )
    )

    print(
        "Public backup warning:",
        SUMMARY33["public_backup_error"]
    )

finally:

    ASKPASS33.unlink(missing_ok=True)

    env33.pop(
        "GITHUB_STAGE33_TOKEN",
        None
    )

SUMMARY33["runtime_minutes"] = (
    time.time() - START33
) / 60

SUMMARY33["private_release"] = (
    RELEASE33["html_url"]
)

SUMMARY33["google_drive_used"] = False
SUMMARY33["manual_saving_required"] = False

json33(
    SUMMARY_PATH33,
    SUMMARY33
)

upload33(SUMMARY_PATH33)

manifest33 = assets33(
    TAG33,
    refresh=True
)

manifest_path33 = (
    AUD33 / "stage33_remote_manifest.json"
)

json33(
    manifest_path33,
    [
        {
            "name": a["name"],
            "size": a["size"],
            "digest": a.get("digest")
        }
        for a in manifest33
    ]
)

upload33(manifest_path33)

section33("FINAL STAGE 33 REPORT")

print("\nOOF PERFORMANCE")
print(
    pd.DataFrame(
        OOF_SUMMARY33
    ).to_string(index=False)
)

print("\nTRAINING RELIABILITY")
print(
    REL_DF33.to_string(index=False)
)

print("\nCROSS-DATASET LABEL AGREEMENT")
print(
    NEIGHBOR_SUMMARY_DF33.to_string(
        index=False
    )
)

print("\nPERSISTENT HISTORICAL ERRORS")
print(
    HIST_DF33.to_string(index=False)
)

print("\nMODEL COMPARISON")
print(
    RESULT_DF33.to_string(index=False)
)

print("\nSTATISTICAL COMPARISONS")
print(
    COMPARE_DF33.to_string(index=False)
)

print("\nERROR DECOMPOSITION")
print(
    ERROR_DF33.to_string(index=False)
)

print("\nHISTORICAL METRIC COMPARISON")
print(
    METRIC_DF33.to_string(index=False)
)

print("\nFINAL SUMMARY")

print(
    json.dumps(
        SUMMARY33,
        indent=2,
        default=str
    )
)

print(
    "\nVerified private assets:",
    len(assets33(TAG33, refresh=True))
)

print(
    "Private release:",
    RELEASE33["html_url"]
)

print("Google Drive: NO")
print("Manual saving: NO")

if (
    len(RESULTS33) == len(EXPERIMENTS33)
    and SUMMARY33["github_synchronized"]
):

    section33("STAGE 33 COMPLETE")

else:

    section33(
        "STAGE 33 PARTIAL — RERUN IDENTICAL CELL"
    )