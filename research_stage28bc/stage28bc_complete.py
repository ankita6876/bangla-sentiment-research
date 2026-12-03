# ================================================================
# STAGE 28B–28C — OOF EVIDENCE AND CSEF-NET PILOT
# STEPS 396–407
# SINGLE CELL | RESUMABLE | AUTOMATIC GITHUB BACKUP
# ================================================================

import os
import gc
import io
import re
import json
import time
import shutil
import random
import hashlib
import getpass
import zipfile
import requests
import subprocess
import base64

from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

from scipy.special import softmax
from scipy.optimize import minimize
from scipy.stats import binomtest

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    f1_score, accuracy_score,
    confusion_matrix, log_loss
)

START29 = time.time()

WORK29 = Path("/kaggle/working")
ROOT29 = WORK29 / "sentiment_research_stage28bc"

REC29 = ROOT29 / "recovered"
TABLE29 = ROOT29 / "tables"
FIG29 = ROOT29 / "figures"
AUD29 = ROOT29 / "audit"
PRED29 = ROOT29 / "private_predictions"
MODEL29 = ROOT29 / "fusion_checkpoints"

for p in [
    REC29, TABLE29, FIG29,
    AUD29, PRED29, MODEL29
]:
    p.mkdir(parents=True, exist_ok=True)

for fmt in ["png", "pdf", "svg"]:
    (FIG29 / fmt).mkdir(exist_ok=True)

OWNER29 = "ankita6876"
PUBLIC29 = "bangla-sentiment-research"
PRIVATE29 = "bangla-sentiment-research-artifacts"

BRANCH29 = "research/reconstruction-20261127-080232"
PREVIOUS29 = "f83db2252015f8188f8dd72429f0b8cced130331"

TAG29 = "stage28bc-csef-oof-pilot-v1"

SELECTED29 = [
    "BanglaBERT",
    "XLM-R-Large",
    "IndicBERTv2"
]

FOLDS29 = 3
OOF_EPOCHS29 = 4
FUSION_SEEDS29 = [42, 123, 2026]

TARGET29 = .87
SCREEN_GAIN29 = .02
REFERENCE_F129 = .8302054178756193

def section29(title):
    print("\n" + "=" * 90)
    print(title)
    print("=" * 90)

def require29(condition, message):
    if not condition:
        raise RuntimeError(message)

def sha29(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()

def json29(path, data):
    path.write_text(
        json.dumps(
            data, ensure_ascii=False,
            indent=2, default=str
        ),
        encoding="utf-8"
    )

def table29(name, frame):
    frame = pd.DataFrame(frame)

    frame.to_csv(
        TABLE29 / f"{name}.csv",
        index=False
    )

    (TABLE29 / f"{name}.tex").write_text(
        frame.to_latex(
            index=False,
            escape=True,
            float_format="%.4f"
        ),
        encoding="utf-8"
    )

    return frame

# ================================================================
# STEP 396 — ENVIRONMENT AND VERIFIED AUTHENTICATION
# ================================================================

section29("STEP 396 — ENVIRONMENT AND AUTHENTICATION")

require29(
    torch.cuda.is_available(),
    "Enable Kaggle GPU."
)

print("GPU:", torch.cuda.get_device_name(0))
print("GPU count:", torch.cuda.device_count())
print("PyTorch:", torch.__version__)

TOKEN29 = getpass.getpass(
    "Enter your working GitHub token: "
).strip()

SESSION29 = requests.Session()

SESSION29.headers.update({
    "Authorization": f"Bearer {TOKEN29}",
    "Accept": "application/vnd.github+json",
    "X-GitHub-Api-Version": "2022-11-28"
})

API29 = "https://api.github.com"
PUBAPI29 = f"{API29}/repos/{OWNER29}/{PUBLIC29}"
PRIVAPI29 = f"{API29}/repos/{OWNER29}/{PRIVATE29}"

def api29(method, url, **kwargs):

    r = SESSION29.request(
        method, url,
        timeout=120, **kwargs
    )

    if not r.ok:
        raise RuntimeError(
            f"GitHub HTTP {r.status_code}: "
            + r.text[:400].replace(
                TOKEN29, "[REDACTED]"
            )
        )

    return r

api29("GET", f"{API29}/user")

require29(
    api29("GET", PRIVAPI29).json()["private"],
    "Artifact repository is not private."
)

api29(
    "GET",
    f"{PUBAPI29}/commits/{PREVIOUS29}"
)

def paginate29(url):

    output = []
    page = 1

    while True:

        batch = api29(
            "GET", url,
            params={
                "per_page": 100,
                "page": page
            }
        ).json()

        output.extend(batch)

        if len(batch) < 100:
            return output

        page += 1

def release29(tag):

    return api29(
        "GET",
        f"{PRIVAPI29}/releases/tags/{tag}"
    ).json()

def assets29(tag):

    rel = release29(tag)

    return paginate29(
        f"{PRIVAPI29}/releases/"
        f"{rel['id']}/assets"
    )

def download29(asset):

    path = REC29 / asset["name"]

    digest = asset.get("digest", "")

    require29(
        digest.startswith("sha256:"),
        "Missing remote SHA256."
    )

    expected = digest.split(":", 1)[1]

    if not (
        path.exists()
        and sha29(path) == expected
    ):

        r = SESSION29.get(
            asset["url"],
            headers={
                "Accept": "application/octet-stream"
            },
            stream=True,
            timeout=1200
        )

        r.raise_for_status()

        tmp = path.with_suffix(
            path.suffix + ".partial"
        )

        with open(tmp, "wb") as f:

            for block in r.iter_content(1048576):
                if block:
                    f.write(block)

        require29(
            sha29(tmp) == expected,
            "Download integrity failure."
        )

        tmp.replace(path)

    require29(
        path.stat().st_size == asset["size"],
        "Remote asset size mismatch."
    )

    print("Recovered:", path.name)

    return path

def recover29(tag, prefix, suffix):

    matches = [
        a for a in assets29(tag)
        if a["name"].startswith(prefix)
        and a["name"].endswith(suffix)
    ]

    require29(
        len(matches) == 1,
        f"Missing or ambiguous artifact: {prefix}"
    )

    return download29(matches[0])

# ================================================================
# STEP 397 — RECOVER EXACT TRAINING IMPLEMENTATION
# ================================================================

section29("STEP 397 — TRAINING ENGINE RECOVERY")

SOURCE29 = recover29(
    "stage28a-backbone-recovery-v1",
    "stage28a_repaired_engine_",
    ".py"
)

CONFIG29 = recover29(
    "stage27-alternative-backbone-screening-v1",
    "stage27_config_",
    ".json"
)

PREDS29 = recover29(
    "stage28a-backbone-recovery-v1",
    "stage28a_aligned_predictions_",
    ".npz"
)

SUMMARY_OLD29 = recover29(
    "stage28a-backbone-recovery-v1",
    "stage28a_final_summary_",
    ".json"
)

ENGINE29 = SOURCE29.read_text(
    encoding="utf-8"
)

require29(
    "TOKEN = TOKEN28" in ENGINE29,
    "Unexpected recovered engine format."
)

ENGINE29 = ENGINE29.replace(
    "TOKEN = TOKEN28",
    "TOKEN = TOKEN29",
    1
)

ENGINE29 = ENGINE29.replace(
    'WORK / "sentiment_research_stage28a_engine"',
    'WORK / "sentiment_research_stage28bc_engine"',
    1
)

ENGINE_ROOT29 = (
    WORK29 / "sentiment_research_stage28bc_engine"
)

(ENGINE_ROOT29 / "audit").mkdir(
    parents=True, exist_ok=True
)

shutil.copy2(
    CONFIG29,
    ENGINE_ROOT29 / "audit" / "stage27_config.json"
)

PATCHED29 = ROOT29 / "recovered_training_engine.py"

PATCHED29.write_text(
    ENGINE29,
    encoding="utf-8"
)

exec(
    compile(
        ENGINE29,
        str(PATCHED29),
        "exec"
    ),
    globals()
)

require29(
    len(TRAIN) == 9204
    and len(VAL) == 1840,
    "Locked partition mismatch."
)

require29(
    CONFIG_HASH ==
    "5240106ca4f4cd2f4284ee9936036cfd9"
    "dcb16be9508bf18082b07957a805506",
    "Original protocol mismatch."
)

TRAIN_FULL29 = TRAIN.copy()
VAL_FULL29 = VAL.copy()

YTRAIN29 = YTR.copy()
YVALID29 = YVA.copy()

print("Training:", len(TRAIN_FULL29))
print("Validation:", len(VAL_FULL29))

# ================================================================
# STEP 398 — PRIVATE RELEASE AND OOF PROTOCOL
# ================================================================

section29("STEP 398 — OOF PROTOCOL LOCK")

r29 = SESSION29.get(
    f"{PRIVAPI29}/releases/tags/{TAG29}",
    timeout=60
)

if r29.status_code == 404:

    RELEASE29 = api29(
        "POST",
        f"{PRIVAPI29}/releases",
        json={
            "tag_name": TAG29,
            "name": "Stage 28BC CSEF OOF Pilot",
            "draft": False,
            "prerelease": False
        }
    ).json()

else:

    r29.raise_for_status()
    RELEASE29 = r29.json()

# Reuse verified uploader from recovered engine.

RELEASE = RELEASE29
REMOTE = {}

PROTOCOL29 = {
    "stage": "28BC",
    "backbones": SELECTED29,
    "folds": FOLDS29,
    "fold_seed": 42,
    "fold_epochs": OOF_EPOCHS29,
    "fusion_seeds": FUSION_SEEDS29,
    "base_config_hash": CONFIG_HASH,
    "training_samples": len(TRAIN_FULL29),
    "validation_samples": len(VAL_FULL29),
    "max_length": MAXLEN,
    "effective_batch": EFFECTIVE_BATCH,
    "target_macro_f1": TARGET29,
    "minimum_screening_gain": SCREEN_GAIN29,
    "validation_training": False,
    "test_evaluation": False,
    "external_evaluation": False
}

PROTOCOL_PATH29 = AUD29 / "stage28bc_protocol.json"

json29(PROTOCOL_PATH29, PROTOCOL29)

OOF_HASH29 = hashlib.sha256(
    json.dumps(
        PROTOCOL29,
        sort_keys=True
    ).encode()
).hexdigest()

upload(PROTOCOL_PATH29)
upload(PATCHED29)

# ================================================================
# STEP 399 — TOKEN-AWARE GROUP-DISJOINT FOLDS
# ================================================================

section29("STEP 399 — GROUP-DISJOINT FOLD CONSTRUCTION")

N29 = len(TRAIN_FULL29)

PARENT29 = np.arange(N29)

def root29(i):

    while PARENT29[i] != i:

        PARENT29[i] = PARENT29[
            PARENT29[i]
        ]

        i = PARENT29[i]

    return int(i)

def union29(a, b):

    a = root29(a)
    b = root29(b)

    if a != b:
        PARENT29[max(a,b)] = min(a,b)

# Preserve original near-duplicate groups.

first29 = {}

for i, group in enumerate(
    TRAIN_FULL29.group_id
):

    if group in first29:
        union29(i, first29[group])
    else:
        first29[group] = i

TOKEN_AUDIT29 = []

# Also group identical tokenized representations
# for every selected backbone.

for name in SELECTED29:

    spec = SPECS[name]

    tokenizer = AutoTokenizer.from_pretrained(
        spec["repo"],
        revision=spec["revision"],
        trust_remote_code=False
    )

    col = (
        "official_text"
        if spec["official_normalizer"]
        else "text_norm"
    )

    enc, audit = tokenize(
        tokenizer,
        TRAIN_FULL29[col]
    )

    seen = {}
    duplicate_count = 0

    for i, row in enumerate(
        enc["input_ids"].tolist()
    ):

        key = tuple(row)

        if key in seen:

            union29(i, seen[key])
            duplicate_count += 1

        else:

            seen[key] = i

    TOKEN_AUDIT29.append({
        "model": name,
        "identical_token_rows": duplicate_count,
        **audit
    })

    del tokenizer, enc, seen
    gc.collect()

GROUP_OOF29 = np.asarray([
    root29(i) for i in range(N29)
])

splitter29 = StratifiedGroupKFold(
    n_splits=FOLDS29,
    shuffle=True,
    random_state=42
)

FOLD_LIST29 = list(
    splitter29.split(
        np.zeros(N29),
        YTRAIN29,
        groups=GROUP_OOF29
    )
)

FOLD_ID29 = np.full(
    N29, -1, dtype=int
)

FOLD_ROWS29 = []

for fold, (tr, va) in enumerate(
    FOLD_LIST29
):

    require29(
        not set(
            GROUP_OOF29[tr]
        ).intersection(
            GROUP_OOF29[va]
        ),
        "OOF group leakage."
    )

    require29(
        (FOLD_ID29[va] == -1).all(),
        "Repeated OOF membership."
    )

    FOLD_ID29[va] = fold

    FOLD_ROWS29.append({
        "fold": fold,
        "training_samples": len(tr),
        "heldout_samples": len(va),
        "training_groups": len(
            np.unique(GROUP_OOF29[tr])
        ),
        "heldout_groups": len(
            np.unique(GROUP_OOF29[va])
        )
    })

require29(
    (FOLD_ID29 >= 0).all(),
    "Incomplete OOF membership."
)

FOLD_PATH29 = (
    PRED29 / "locked_oof_membership.npz"
)

np.savez_compressed(
    FOLD_PATH29,
    sample_id=TRAIN_FULL29.sample_id.to_numpy(
        dtype=str
    ),
    labels=YTRAIN29,
    fold_id=FOLD_ID29,
    group_id=GROUP_OOF29
)

MEMBERSHIP_HASH29 = sha29(FOLD_PATH29)

upload(FOLD_PATH29)

table29(
    "28bc_01_oof_fold_audit",
    FOLD_ROWS29
)

table29(
    "28bc_02_tokenization_audit",
    TOKEN_AUDIT29
)

print(pd.DataFrame(FOLD_ROWS29))

# ================================================================
# STEP 400 — RECOVER OR TRAIN NINE OOF MODELS
# ================================================================

section29("STEP 400 — OOF BACKBONE TRAINING")

OOF29 = {
    name: np.full(
        (N29, 3),
        np.nan,
        dtype=np.float64
    )
    for name in SELECTED29
}

OOF_HISTORY29 = []

# Critical:
# No OOF fold labels may select its own checkpoint.
# Use the fixed final epoch for every fold.

require29(
    "if result[\"macro_f1\"] > best_f1:" in ENGINE29,
    "Expected checkpoint selection code missing."
)

import inspect

TRAIN_FUNCTION29 = inspect.getsource(
    train_model
)

TRAIN_FUNCTION29 = TRAIN_FUNCTION29.replace(
    "def train_model(name, spec):",
    "def train_oof29(name, spec):",
    1
)

TRAIN_FUNCTION29 = TRAIN_FUNCTION29.replace(
    'if result["macro_f1"] > best_f1:',
    "if epoch == EPOCHS:",
    1
)

# Prevent fold-heldout metrics from influencing
# checkpoint selection or hyperparameters.

TRAIN_FUNCTION29 = TRAIN_FUNCTION29.replace(
    'if name == "XLM-R-Large":',
    'if name.startswith("XLM-R-Large"):',
    1
)

OOF_SOURCE29 = ROOT29 / "fixed_epoch_oof_training.py"

OOF_SOURCE29.write_text(
    TRAIN_FUNCTION29,
    encoding="utf-8"
)

exec(
    compile(
        TRAIN_FUNCTION29,
        str(OOF_SOURCE29),
        "exec"
    ),
    globals()
)

upload(OOF_SOURCE29)

ORIGINAL_CONFIG_HASH29 = CONFIG_HASH
ORIGINAL_EPOCHS29 = EPOCHS

for name in SELECTED29:

    for fold, (tr, va) in enumerate(
        FOLD_LIST29
    ):

        section29(
            f"OOF {name} — FOLD {fold+1}/{FOLDS29}"
        )

        TRAIN = (
            TRAIN_FULL29.iloc[tr]
            .reset_index(drop=True)
        )

        VAL = (
            TRAIN_FULL29.iloc[va]
            .reset_index(drop=True)
        )

        YTR = YTRAIN29[tr]
        YVA = YTRAIN29[va]

        EPOCHS = OOF_EPOCHS29

        CONFIG_HASH = hashlib.sha256(
            (
                OOF_HASH29
                + MEMBERSHIP_HASH29
                + name
                + str(fold)
            ).encode()
        ).hexdigest()

        rng = np.random.default_rng(42)

        ORDERS = [
            rng.permutation(len(TRAIN))
            for _ in range(EPOCHS)
        ]

        TOTAL_UPDATES = (
            EPOCHS
            * int(
                np.ceil(
                    len(TRAIN)
                    / EFFECTIVE_BATCH
                )
            )
        )

        run_name = (
            f"{name}_oof_fold{fold}"
        )

        meta = train_oof29(
            run_name,
            SPECS[name]
        )

        require29(
            meta["best_epoch"] == EPOCHS,
            "OOF checkpoint is not final epoch."
        )

        require29(
            meta[
                "token_level_validation_overlap"
            ] == 0,
            "Identical token leakage across folds."
        )

        path = (
            PRED / f"{run_name}_seed42_val.npz"
        )

        with np.load(
            path,
            allow_pickle=False
        ) as p:

            require29(
                np.array_equal(
                    p["sample_id"],
                    VAL.sample_id.to_numpy(
                        dtype=str
                    )
                ),
                "OOF prediction ID mismatch."
            )

            require29(
                np.array_equal(
                    p["labels"],
                    YTRAIN29[va]
                ),
                "OOF label mismatch."
            )

            probs = p[
                "probabilities"
            ].astype(np.float64)

        probs /= probs.sum(
            axis=1, keepdims=True
        )

        OOF29[name][va] = probs

        OOF_HISTORY29.append({
            "model": name,
            "fold": fold,
            "heldout_samples": len(va),
            "macro_f1": macro(
                YTRAIN29[va],
                probs.argmax(axis=1)
            ),
            "checkpoint_asset":
                meta["checkpoint_asset"],
            "prediction_asset":
                meta["prediction_asset"],
            "successful_updates":
                meta["successful_updates"]
        })

        table29(
            "28bc_03_oof_progress",
            OOF_HISTORY29
        )

        gc.collect()
        torch.cuda.empty_cache()

    require29(
        np.isfinite(OOF29[name]).all(),
        f"Incomplete OOF predictions: {name}"
    )

# Restore the original full training and
# development validation cohorts.

TRAIN = TRAIN_FULL29
VAL = VAL_FULL29

YTR = YTRAIN29
YVA = YVALID29

CONFIG_HASH = ORIGINAL_CONFIG_HASH29
EPOCHS = ORIGINAL_EPOCHS29

OOF_PATH29 = (
    PRED29 / "stage28bc_oof_predictions.npz"
)

np.savez_compressed(
    OOF_PATH29,
    sample_id=TRAIN.sample_id.to_numpy(
        dtype=str
    ),
    labels=YTRAIN29,
    fold_id=FOLD_ID29,
    group_id=GROUP_OOF29,
    model_names=np.asarray(
        SELECTED29, dtype=str
    ),
    probabilities=np.stack([
        OOF29[n] for n in SELECTED29
    ])
)

upload(OOF_PATH29)

# ================================================================
# STEP 401 — ALIGNED FULL-MODEL VALIDATION EVIDENCE
# ================================================================

section29("STEP 401 — VALIDATION EVIDENCE RECOVERY")

with np.load(
    PREDS29,
    allow_pickle=False
) as p:

    require29(
        np.array_equal(
            p["sample_id"],
            VAL.sample_id.to_numpy(dtype=str)
        ),
        "Validation membership mismatch."
    )

    require29(
        np.array_equal(
            p["labels"],
            YVALID29
        ),
        "Validation label mismatch."
    )

    VALID_PROBS29 = {
        str(n): a.astype(np.float64)
        for n, a in zip(
            p["model_names"],
            p["probabilities"]
        )
    }

for name in VALID_PROBS29:

    VALID_PROBS29[name] /= (
        VALID_PROBS29[name].sum(
            axis=1, keepdims=True
        )
    )

P_TRAIN29 = np.stack([
    OOF29[n] for n in SELECTED29
], axis=1)

P_VALID29 = np.stack([
    VALID_PROBS29[n] for n in SELECTED29
], axis=1)

OOF_ROWS29 = []

for i, name in enumerate(SELECTED29):

    OOF_ROWS29.append({
        "model": name,
        "oof_macro_f1": macro(
            YTRAIN29,
            P_TRAIN29[:,i].argmax(axis=1)
        ),
        "full_model_validation_macro_f1": macro(
            YVALID29,
            P_VALID29[:,i].argmax(axis=1)
        )
    })

table29(
    "28bc_04_oof_performance",
    OOF_ROWS29
)

print(pd.DataFrame(OOF_ROWS29))

# ================================================================
# STEP 402 — STRONG FUSION BASELINES
# ================================================================

section29("STEP 402 — STRONG FUSION BASELINES")

SYSTEMS29 = {
    name: VALID_PROBS29[name]
    for name in VALID_PROBS29
}

SYSTEMS29["equal_pair"] = .5 * (
    VALID_PROBS29["BanglaBERT"]
    + VALID_PROBS29["XLM-R-Large"]
)

SYSTEMS29["equal_three"] = (
    P_VALID29.mean(axis=1)
)

SYSTEMS29["equal_all_five"] = np.mean(
    np.stack(
        list(VALID_PROBS29.values())
    ),
    axis=0
)

def weighted29(p, weights):

    return np.einsum(
        "nmc,m->nc",
        p, weights
    )

# Fit global weights on training OOF data only.

opt29 = minimize(
    lambda w: log_loss(
        YTRAIN29,
        weighted29(P_TRAIN29, w),
        labels=[0,1,2]
    ),
    x0=np.ones(3)/3,
    method="SLSQP",
    bounds=[(0,1)]*3,
    constraints=[{
        "type": "eq",
        "fun": lambda w: w.sum()-1
    }]
)

require29(
    opt29.success,
    "Weighted averaging optimization failed."
)

WEIGHTS29 = opt29.x

SYSTEMS29["weighted_average"] = (
    weighted29(
        P_VALID29,
        WEIGHTS29
    )
)

json29(
    AUD29 / "weighted_average.json",
    dict(zip(
        SELECTED29,
        WEIGHTS29.tolist()
    ))
)

# Logistic stacking baseline.

def log_features29(p):

    return np.log(
        np.clip(p, 1e-8, 1)
    ).reshape(len(p), -1)

STACK29 = LogisticRegression(
    C=1.0,
    max_iter=2000,
    random_state=42
)

STACK29.fit(
    log_features29(P_TRAIN29),
    YTRAIN29
)

SYSTEMS29["logistic_stacking"] = (
    STACK29.predict_proba(
        log_features29(P_VALID29)
    )
)

np.savez_compressed(
    MODEL29 / "logistic_stacking.npz",
    coef=STACK29.coef_,
    intercept=STACK29.intercept_,
    classes=STACK29.classes_
)

# ================================================================
# STEP 403 — PROPOSED CSEF-NET ARCHITECTURE
# ================================================================

section29("STEP 403 — CSEF-NET ARCHITECTURE")

# Evidence inputs:
# probabilities, log probabilities,
# entropy, confidence, margins,
# pairwise class disagreement.

def evidence29(p):

    p = np.clip(
        p, 1e-8, 1
    )

    logp = np.log(p)

    entropy = -(
        p*logp
    ).sum(
        axis=-1, keepdims=True
    ) / np.log(3)

    sorted_p = np.sort(
        p, axis=-1
    )

    margin = (
        sorted_p[:,:,-1:]
        - sorted_p[:,:,-2:-1]
    )

    confidence = p.max(
        axis=-1, keepdims=True
    )

    pairs = []

    for a,b in combinations(range(3),2):

        pairs.append(
            np.abs(
                p[:,a]-p[:,b]
            )
        )

    return np.concatenate([
        p.reshape(len(p),-1),
        logp.reshape(len(p),-1),
        entropy.reshape(len(p),-1),
        margin.reshape(len(p),-1),
        confidence.reshape(len(p),-1),
        *pairs
    ], axis=1).astype(np.float32)

XTRAIN29 = evidence29(P_TRAIN29)
XVALID29 = evidence29(P_VALID29)

MEAN29 = XTRAIN29.mean(
    axis=0, keepdims=True
)

STD29 = XTRAIN29.std(
    axis=0, keepdims=True
).clip(1e-5)

XTRAIN29 = (
    XTRAIN29-MEAN29
) / STD29

XVALID29 = (
    XVALID29-MEAN29
) / STD29

np.savez_compressed(
    MODEL29 / "feature_normalization.npz",
    mean=MEAN29,
    std=STD29
)

DIM29 = XTRAIN29.shape[1]

class CSEFNet29(nn.Module):

    def __init__(
        self,
        input_dim,
        mode="full",
        hidden=64
    ):

        super().__init__()

        self.mode = mode

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(.15),
            nn.Linear(hidden, hidden),
            nn.GELU()
        )

        self.reliability = nn.Linear(
            hidden, 9
        )

        self.interaction = nn.Linear(
            hidden, 3
        )

        self.neutral_boundary = nn.Linear(
            hidden, 1
        )

        self.global_router = nn.Linear(
            hidden, 3
        )

        for layer in [
            self.reliability,
            self.interaction,
            self.neutral_boundary,
            self.global_router
        ]:

            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x, p):

        h = self.encoder(x)

        if self.mode == "global_router":

            weights = torch.softmax(
                self.global_router(h),
                dim=1
            ).unsqueeze(-1)

        else:

            weights = torch.softmax(
                self.reliability(h).reshape(
                    -1,3,3
                ),
                dim=1
            )

        if self.mode == "fixed_fusion":

            weights = torch.full_like(
                weights, 1/3
            )

        evidence = (
            weights*p
        ).sum(dim=1)

        evidence = evidence / evidence.sum(
            dim=1, keepdim=True
        ).clamp_min(1e-8)

        logits = torch.log(
            evidence.clamp_min(1e-8)
        )

        if self.mode in [
            "full",
            "no_boundary",
            "fixed_fusion"
        ]:

            logits = logits + .5*torch.tanh(
                self.interaction(h)
            )

        if self.mode in [
            "full",
            "no_interaction"
        ]:

            neutral = .5*torch.tanh(
                self.neutral_boundary(h)
            )

            logits = logits + torch.cat([
                -.5*neutral,
                neutral,
                -.5*neutral
            ], dim=1)

        return logits, weights

class GenericFusion29(nn.Module):

    def __init__(
        self,
        input_dim,
        hidden
    ):

        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(.15),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden,3)
        )

    def forward(self, x, p):

        logits = self.network(x)

        return logits, None

def params29(model):

    return sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

TARGET_PARAMS29 = params29(
    CSEFNet29(DIM29)
)

MATCH_WIDTH29 = min(
    range(8,257),
    key=lambda h: abs(
        params29(
            GenericFusion29(DIM29,h)
        ) - TARGET_PARAMS29
    )
)

MATCH_PARAMS29 = params29(
    GenericFusion29(
        DIM29, MATCH_WIDTH29
    )
)

print(
    "CSEF-Net parameters:",
    TARGET_PARAMS29
)

print(
    "Generic control parameters:",
    MATCH_PARAMS29
)

print(
    "Parameter difference:",
    MATCH_PARAMS29-TARGET_PARAMS29
)

# ================================================================
# STEP 404 — TRAINING-ONLY FUSION SCREENING
# ================================================================

section29("STEP 404 — FUSION TRAINING")

MODES29 = [
    "generic_control",
    "global_router",
    "class_router",
    "fixed_fusion",
    "no_boundary",
    "no_interaction",
    "full"
]

# Fixed training budget for every mode.
# No validation-based checkpoint selection.

FUSION_EPOCHS29 = 40
FUSION_BATCH29 = 128
FUSION_LR29 = 5e-4

DEVICE_F29 = torch.device(
    "cuda:0"
)

XT29 = torch.tensor(
    XTRAIN29,
    device=DEVICE_F29
)

XV29 = torch.tensor(
    XVALID29,
    device=DEVICE_F29
)

PT29 = torch.tensor(
    P_TRAIN29,
    dtype=torch.float32,
    device=DEVICE_F29
)

PV29 = torch.tensor(
    P_VALID29,
    dtype=torch.float32,
    device=DEVICE_F29
)

YT29 = torch.tensor(
    YTRAIN29,
    dtype=torch.long,
    device=DEVICE_F29
)

FUSION_ROWS29 = []
FUSION_HISTORY29 = []
FUSION_PROBS29 = {}
ROUTING29 = []

for mode in MODES29:

    seed_probs = []

    for seed in FUSION_SEEDS29:

        set_seed(seed)

        if mode == "generic_control":

            model = GenericFusion29(
                DIM29, MATCH_WIDTH29
            )

        else:

            model = CSEFNet29(
                DIM29, mode=mode
            )

        model = model.to(
            DEVICE_F29
        )

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=FUSION_LR29,
            weight_decay=.01
        )

        rng = np.random.default_rng(seed)

        for epoch in range(
            FUSION_EPOCHS29
        ):

            model.train()

            order = rng.permutation(
                len(YTRAIN29)
            )

            losses = []

            for start in range(
                0,
                len(order),
                FUSION_BATCH29
            ):

                idx = order[
                    start:start+FUSION_BATCH29
                ]

                optimizer.zero_grad(
                    set_to_none=True
                )

                logits, weights = model(
                    XT29[idx],
                    PT29[idx]
                )

                loss = F.cross_entropy(
                    logits,
                    YT29[idx]
                )

                require29(
                    torch.isfinite(loss).item(),
                    "Nonfinite fusion loss."
                )

                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1
                )

                optimizer.step()

                losses.append(
                    loss.item()
                )

            FUSION_HISTORY29.append({
                "mode": mode,
                "seed": seed,
                "epoch": epoch+1,
                "training_loss": float(
                    np.mean(losses)
                )
            })

        # Evaluate only after fixed training.

        model.eval()

        with torch.no_grad():

            logits, weights = model(
                XV29, PV29
            )

            p = torch.softmax(
                logits, dim=1
            ).cpu().numpy().astype(
                np.float64
            )

        p /= p.sum(
            axis=1, keepdims=True
        )

        result = metrics(
            YVALID29, p
        )

        seed_probs.append(p)

        FUSION_ROWS29.append({
            "mode": mode,
            "seed": seed,
            "parameters": params29(model),
            **result
        })

        if weights is not None:

            w = weights.detach().cpu().numpy()

            if w.shape[-1] == 1:

                w = np.repeat(
                    w, 3, axis=-1
                )

            for i,name in enumerate(
                SELECTED29
            ):

                for c,label in enumerate(
                    LABELS
                ):

                    ROUTING29.append({
                        "mode": mode,
                        "seed": seed,
                        "backbone": name,
                        "evidence_class": label,
                        "mean_weight": float(
                            w[:,i,c].mean()
                        )
                    })

        model_path = (
            MODEL29 /
            f"{mode}_seed{seed}.pt"
        )

        torch.save({
            "state_dict": {
                k:v.detach().cpu()
                for k,v in model.state_dict().items()
            },
            "mode": mode,
            "input_dim": DIM29,
            "hidden": (
                MATCH_WIDTH29
                if mode=="generic_control"
                else 64
            ),
            "seed": seed
        }, model_path)

        upload(model_path)

        np.savez_compressed(
            PRED29 /
            f"{mode}_seed{seed}_val.npz",
            sample_id=VAL.sample_id.to_numpy(
                dtype=str
            ),
            labels=YVALID29,
            probabilities=p
        )

        print(
            mode,
            seed,
            "macro-F1:",
            round(result["macro_f1"],6)
        )

        del model, optimizer

    FUSION_PROBS29[mode] = np.mean(
        np.stack(seed_probs),
        axis=0
    )

    SYSTEMS29[
        f"fusion_{mode}"
    ] = FUSION_PROBS29[mode]

table29(
    "28bc_05_fusion_seed_results",
    FUSION_ROWS29
)

table29(
    "28bc_06_fusion_training_history",
    FUSION_HISTORY29
)

table29(
    "28bc_07_routing_weights",
    ROUTING29
)

# ================================================================
# STEP 405 — PERFORMANCE AND STATISTICAL EVALUATION
# ================================================================

section29("STEP 405 — PERFORMANCE EVALUATION")

RESULTS29 = table29(
    "28bc_08_all_system_results",
    [
        {
            "system": name,
            **metrics(YVALID29,p)
        }
        for name,p in SYSTEMS29.items()
    ]
).sort_values(
    "macro_f1",
    ascending=False
)

print(
    RESULTS29.to_string(index=False)
)

# Paired group bootstrap.

groups29 = VAL.group_id.to_numpy()

unique29, inverse29 = np.unique(
    groups29,
    return_inverse=True
)

G29 = len(unique29)

def cm_f129(cm):

    cm = np.asarray(cm).reshape(3,3)

    tp = np.diag(cm)

    den = (
        cm.sum(axis=0)
        + cm.sum(axis=1)
    )

    return np.divide(
        2*tp, den,
        out=np.zeros(3),
        where=den>0
    ).mean()

GROUP_CM29 = {}

for name,p in SYSTEMS29.items():

    cm = np.zeros(
        (G29,9),
        dtype=np.int64
    )

    np.add.at(
        cm,
        (
            inverse29,
            YVALID29*3+p.argmax(axis=1)
        ),
        1
    )

    GROUP_CM29[name] = cm

B29 = 5000

BOOT29 = {
    name:np.empty(B29)
    for name in SYSTEMS29
}

rng = np.random.default_rng(42)

for b in range(B29):

    weights = np.bincount(
        rng.integers(
            0,G29,size=G29
        ),
        minlength=G29
    )

    for name in SYSTEMS29:

        BOOT29[name][b] = cm_f129(
            weights @ GROUP_CM29[name]
        )

CANDIDATE29 = "fusion_full"

REFERENCES29 = [
    "equal_pair",
    "equal_three",
    "weighted_average",
    "logistic_stacking",
    "fusion_generic_control",
    "fusion_global_router",
    "fusion_class_router",
    "fusion_fixed_fusion",
    "fusion_no_boundary",
    "fusion_no_interaction"
]

STAT29 = []

candidate_pred = SYSTEMS29[
    CANDIDATE29
].argmax(axis=1)

candidate_correct = (
    candidate_pred==YVALID29
)

for ref in REFERENCES29:

    ref_pred = SYSTEMS29[
        ref
    ].argmax(axis=1)

    ref_correct = (
        ref_pred==YVALID29
    )

    delta = (
        BOOT29[CANDIDATE29]
        - BOOT29[ref]
    )

    gained = int(
        (
            candidate_correct
            & ~ref_correct
        ).sum()
    )

    lost = int(
        (
            ~candidate_correct
            & ref_correct
        ).sum()
    )

    STAT29.append({
        "candidate": CANDIDATE29,
        "reference": ref,
        "delta_macro_f1": (
            macro(
                YVALID29,
                candidate_pred
            )
            - macro(
                YVALID29,
                ref_pred
            )
        ),
        "ci_low": float(
            np.quantile(delta,.025)
        ),
        "ci_high": float(
            np.quantile(delta,.975)
        ),
        "gained": gained,
        "lost": lost,
        "mcnemar_p": float(
            binomtest(
                gained,
                gained+lost,
                p=.5
            ).pvalue
            if gained+lost else 1
        )
    })

STAT29 = pd.DataFrame(STAT29)

p = STAT29.mcnemar_p.to_numpy()
order = np.argsort(p)
adjusted = np.empty_like(p)

adjusted[order] = np.minimum(
    1,
    np.maximum.accumulate(
        p[order]*(
            len(p)-np.arange(len(p))
        )
    )
)

STAT29["mcnemar_holm_p"] = adjusted

table29(
    "28bc_09_paired_statistics",
    STAT29
)

ERROR29 = []

for name,p in SYSTEMS29.items():

    pred = p.argmax(axis=1)

    ERROR29.append({
        "system": name,
        "errors": int(
            (pred!=YVALID29).sum()
        ),
        "false_neutral": int(
            (
                (YVALID29!=1)
                & (pred==1)
            ).sum()
        ),
        "missed_neutral": int(
            (
                (YVALID29==1)
                & (pred!=1)
            ).sum()
        ),
        "polarity_reversal": int(
            (
                (YVALID29!=1)
                & (pred!=1)
                & (pred!=YVALID29)
            ).sum()
        )
    })

ERROR29 = table29(
    "28bc_10_error_decomposition",
    ERROR29
)

print(STAT29.to_string(index=False))

# ================================================================
# STEP 406 — PUBLICATION FIGURES
# ================================================================

section29("STEP 406 — PUBLICATION FIGURES")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "svg.fonttype": "none"
})

FIG_MANIFEST29 = []

def fig29(fig,name,caption):

    fig.tight_layout()

    for fmt in ["png","pdf","svg"]:

        path = (
            FIG29 / fmt /
            f"{name}.{fmt}"
        )

        fig.savefig(
            path,
            dpi=600 if fmt=="png" else None,
            bbox_inches="tight",
            facecolor="white"
        )

        FIG_MANIFEST29.append({
            "name":name,
            "format":fmt,
            "path":str(
                path.relative_to(ROOT29)
            ),
            "sha256":sha29(path),
            "caption":caption
        })

    plt.show()
    plt.close(fig)

# Figure 1: All-system comparison.

fig,ax = plt.subplots(figsize=(9,8))

bars = ax.barh(
    RESULTS29.system,
    RESULTS29.macro_f1
)

ax.bar_label(
    bars,fmt="%.4f",padding=3
)

ax.axvline(
    REFERENCE_F129,
    linestyle="--",
    color="gray"
)

ax.invert_yaxis()

ax.set_xlabel(
    "Validation macro-F1"
)

ax.set_xlim(
    max(0,RESULTS29.macro_f1.min()-.04),
    min(1,RESULTS29.macro_f1.max()+.05)
)

fig29(
    fig,
    "28bc_01_all_system_performance",
    "Validation performance of backbone and "
    "fusion systems."
)

# Figure 2: Fusion ablation.

ablation29 = RESULTS29[
    RESULTS29.system.str.startswith(
        "fusion_"
    )
]

fig,ax = plt.subplots(figsize=(8,5))

ax.barh(
    ablation29.system,
    ablation29.macro_f1
)

ax.axvline(
    REFERENCE_F129,
    linestyle="--",
    color="gray"
)

ax.invert_yaxis()

ax.set_xlabel(
    "Validation macro-F1"
)

fig29(
    fig,
    "28bc_02_fusion_ablation",
    "Component ablation of the provisional "
    "CSEF-Net fusion mechanism."
)

# Figure 3: Class-wise F1.

selected_fig29 = RESULTS29[
    RESULTS29.system.isin([
        "equal_pair",
        "equal_three",
        "weighted_average",
        "logistic_stacking",
        "fusion_generic_control",
        "fusion_full"
    ])
]

fig,ax = plt.subplots(figsize=(10,5))

x = np.arange(
    len(selected_fig29)
)

for j,(col,label) in enumerate([
    ("negative_f1","Negative"),
    ("neutral_f1","Neutral"),
    ("positive_f1","Positive")
]):

    ax.bar(
        x+(j-1)*.25,
        selected_fig29[col],
        .25,
        label=label
    )

ax.set_xticks(
    x,
    selected_fig29.system,
    rotation=25,
    ha="right"
)

ax.set_ylabel("Class F1")
ax.legend(frameon=False,ncol=3)

fig29(
    fig,
    "28bc_03_classwise_performance",
    "Class-specific performance of major "
    "fusion controls and CSEF-Net."
)

# Figure 4: Statistical comparisons.

fig,ax = plt.subplots(figsize=(9,6))

y = np.arange(len(STAT29))

ax.hlines(
    y,
    100*STAT29.ci_low,
    100*STAT29.ci_high
)

ax.scatter(
    100*STAT29.delta_macro_f1,
    y
)

ax.axvline(
    0,
    linestyle="--",
    color="gray"
)

ax.set_yticks(
    y,
    STAT29.reference
)

ax.set_xlabel(
    "CSEF-Net macro-F1 difference "
    "(percentage points)"
)

fig29(
    fig,
    "28bc_04_paired_bootstrap",
    "Paired group-bootstrap intervals "
    "against fusion controls."
)

# Figure 5: Learned routing weights.

route29 = pd.DataFrame(ROUTING29)

route29 = route29[
    route29["mode"]=="full"
]

matrix29 = route29.pivot_table(
    index="backbone",
    columns="evidence_class",
    values="mean_weight"
).reindex(
    index=SELECTED29,
    columns=LABELS
)

fig,ax = plt.subplots(figsize=(6,4))

im = ax.imshow(
    matrix29.to_numpy(),
    cmap="Blues",
    vmin=0,vmax=1
)

for i in range(3):
    for j in range(3):

        ax.text(
            j,i,
            f"{matrix29.iloc[i,j]:.3f}",
            ha="center",
            va="center"
        )

ax.set_xticks(
    range(3),LABELS
)

ax.set_yticks(
    range(3),SELECTED29
)

fig.colorbar(im,ax=ax)

fig29(
    fig,
    "28bc_05_class_specific_routing",
    "Average learned class-specific "
    "backbone evidence weights."
)

# Figure 6: Error decomposition.

errors_plot29 = ERROR29[
    ERROR29.system.isin([
        "equal_pair",
        "equal_three",
        "weighted_average",
        "logistic_stacking",
        "fusion_generic_control",
        "fusion_full"
    ])
]

fig,ax = plt.subplots(figsize=(9,5))

bottom = np.zeros(
    len(errors_plot29)
)

for col in [
    "false_neutral",
    "missed_neutral",
    "polarity_reversal"
]:

    values = errors_plot29[
        col
    ].to_numpy()

    ax.bar(
        errors_plot29.system,
        values,
        bottom=bottom,
        label=col.replace("_"," ")
    )

    bottom += values

ax.tick_params(
    axis="x",rotation=25
)

ax.set_ylabel("Errors")
ax.legend(frameon=False)

fig29(
    fig,
    "28bc_06_neutral_error_decomposition",
    "Comparison of neutral-related errors "
    "and polarity reversals."
)

# Figure 7: Calibration.

fig,ax = plt.subplots(figsize=(9,5))

ax.barh(
    selected_fig29.system,
    selected_fig29.ece
)

ax.set_xlabel(
    "Expected calibration error"
)

fig29(
    fig,
    "28bc_07_calibration",
    "Calibration of major fusion systems."
)

# Figure 8: Training loss.

hist29 = pd.DataFrame(
    FUSION_HISTORY29
)

fig,ax = plt.subplots(figsize=(8,5))

for mode,df in hist29.groupby("mode"):

    mean = df.groupby(
        "epoch"
    ).training_loss.mean()

    ax.plot(
        mean.index,
        mean.values,
        label=mode
    )

ax.set_xlabel("Epoch")
ax.set_ylabel("OOF training loss")
ax.legend(frameon=False,fontsize=8)

fig29(
    fig,
    "28bc_08_fusion_learning_curves",
    "Fusion training loss using OOF "
    "backbone predictions."
)

table29(
    "28bc_11_figure_manifest",
    FIG_MANIFEST29
)

# ================================================================
# STEP 407 — STRICT DECISION AND PERMANENT BACKUP
# ================================================================

section29("STEP 407 — FINAL DECISION AND BACKUP")

R29 = RESULTS29.set_index(
    "system"
)

full29 = R29.loc[
    "fusion_full"
]

ref29 = R29.loc[
    "equal_pair"
]

strongest_control29 = max(
    REFERENCES29,
    key=lambda n:R29.loc[n,"macro_f1"]
)

gain29 = float(
    full29.macro_f1
    - R29.loc[
        strongest_control29,
        "macro_f1"
    ]
)

METRIC_CHECK29 = {}

for col in [
    "accuracy",
    "macro_f1",
    "macro_precision",
    "macro_recall",
    "negative_f1",
    "neutral_f1",
    "positive_f1"
]:

    METRIC_CHECK29[col] = bool(
        full29[col]>ref29[col]
    )

for col in [
    "nll","brier","ece"
]:

    METRIC_CHECK29[col] = bool(
        full29[col]<ref29[col]
    )

PRIMARY_STAT29 = STAT29[
    STAT29.reference==
    strongest_control29
].iloc[0]

SCREEN29 = bool(
    gain29>=SCREEN_GAIN29
    and PRIMARY_STAT29.ci_low>0
    and all(METRIC_CHECK29.values())
)

SUMMARY_FINAL29 = {
    "stage":"28BC",
    "oof_backbones":SELECTED29,
    "oof_models_completed":len(
        OOF_HISTORY29
    ),
    "oof_training_samples":len(
        YTRAIN29
    ),
    "validation_samples":len(
        YVALID29
    ),
    "fusion_modes":MODES29,
    "fusion_seeds":FUSION_SEEDS29,
    "best_system":str(
        RESULTS29.iloc[0].system
    ),
    "best_macro_f1":float(
        RESULTS29.iloc[0].macro_f1
    ),
    "csef_full_macro_f1":float(
        full29.macro_f1
    ),
    "csef_full_metrics":{
        k:float(v)
        for k,v in full29.items()
    },
    "previous_pair_macro_f1":float(
        ref29.macro_f1
    ),
    "strongest_control":
        strongest_control29,
    "gain_over_strongest_control":
        gain29,
    "minimum_screening_gain":
        SCREEN_GAIN29,
    "desired_macro_f1":TARGET29,
    "desired_target_reached":bool(
        full29.macro_f1>=TARGET29
    ),
    "metric_improvements":
        METRIC_CHECK29,
    "screening_gate_pass":
        SCREEN29,
    "csef_fusion_parameters":
        TARGET_PARAMS29,
    "generic_control_parameters":
        MATCH_PARAMS29,
    "validation_used_for_training":
        False,
    "test_evaluation":False,
    "external_evaluation":False,
    "novelty_verified":False,
    "independent_superiority_established":
        False,
    "new_figures":
        len(FIG_MANIFEST29)//3,
    "new_figure_files":
        len(FIG_MANIFEST29),
    "decision":(
        "PROMISING CSEF-NET PILOT"
        if SCREEN29 else
        "STRICT PERFORMANCE REQUIREMENT NOT MET"
    )
}

json29(
    AUD29/"stage28bc_summary.json",
    SUMMARY_FINAL29
)

ALIGNED_FINAL29 = (
    PRED29 /
    "stage28bc_aligned_validation.npz"
)

np.savez_compressed(
    ALIGNED_FINAL29,
    sample_id=VAL.sample_id.to_numpy(
        dtype=str
    ),
    labels=YVALID29,
    group_id=groups29.astype(str),
    model_names=np.asarray(
        list(SYSTEMS29),dtype=str
    ),
    probabilities=np.stack(
        list(SYSTEMS29.values())
    )
)

BOOT_PATH29 = (
    PRED29/"stage28bc_bootstrap.npz"
)

np.savez_compressed(
    BOOT_PATH29,
    **BOOT29
)

LIMITATIONS29 = """
STAGE 28BC LIMITATIONS

1. CSEF-Net is a provisional proposed
   probability-level fusion architecture.

2. Backbone training uses three group-disjoint
   folds and fixed final-epoch checkpoints.

3. Fusion training uses only OOF predictions.

4. Full-model validation predictions come
   from earlier development-selected checkpoints.

5. Fold models use less training data than
   full-data backbone models, which may cause
   a distribution mismatch for the fusion head.

6. The three backbone identities were selected
   using historical development results.

7. XLM-R-Large uses Adafactor, while the other
   selected backbones use AdamW.

8. Fusion seeds do not constitute independent
   multi-seed backbone training.

9. The generic neural control is approximately
   parameter matched, not exactly identical.

10. Some CSEF-Net ablations retain unused
    parameters. Effective active capacity differs.

11. Bootstrap intervals are exploratory and
    not adjusted for model-selection effects.

12. McNemar tests concern accuracy rather
    than macro-F1 directly.

13. No new independent test or external
    evaluation has been performed.

14. Novelty requires a separate literature audit.

15. No claim of independent superiority is
    authorized by this development experiment.
"""

(AUD29/"limitations.txt").write_text(
    LIMITATIONS29,
    encoding="utf-8"
)

# Preserve exact notebook source.

history29 = get_ipython().user_ns.get(
    "In",[]
)

source_candidates29 = [
    c for c in history29
    if "STAGE 28B–28C — OOF EVIDENCE" in c
    and "STEP 407" in c
    and len(c)>10000
]

require29(
    bool(source_candidates29),
    "Executed source not found."
)

COMPLETE29 = (
    ROOT29/"stage28bc_complete.py"
)

COMPLETE29.write_text(
    source_candidates29[-1],
    encoding="utf-8"
)

require29(
    TOKEN29 not in COMPLETE29.read_text(),
    "Credential detected in source."
)

upload(COMPLETE29)
upload(ALIGNED_FINAL29)
upload(BOOT_PATH29)

ARCHIVE29 = (
    WORK29/"stage28bc_private_archive.zip"
)

with zipfile.ZipFile(
    ARCHIVE29,
    "w",
    compression=zipfile.ZIP_DEFLATED
) as z:

    for folder in [
        TABLE29,FIG29,AUD29,
        PRED29,MODEL29
    ]:

        for path in folder.rglob("*"):

            if path.is_file():

                z.write(
                    path,
                    path.relative_to(ROOT29)
                )

    for path in [
        COMPLETE29,
        PATCHED29,
        OOF_SOURCE29
    ]:

        z.write(path,path.name)

with zipfile.ZipFile(ARCHIVE29) as z:

    require29(
        z.testzip() is None,
        "Archive integrity failure."
    )

upload(ARCHIVE29)

# Public repository: aggregate tables,
# figures, protocols and source only.

REPO29 = (
    WORK29/"sentiment_stage28bc_github"
)

AUTH29 = base64.b64encode(
    f"x-access-token:{TOKEN29}".encode()
).decode()

ENV29 = os.environ.copy()

ENV29.update({
    "GIT_TERMINAL_PROMPT":"0",
    "GIT_CONFIG_COUNT":"1",
    "GIT_CONFIG_KEY_0":
        "http.https://github.com/.extraheader",
    "GIT_CONFIG_VALUE_0":
        f"AUTHORIZATION: basic {AUTH29}"
})

def git29(*args,cwd=None):

    r = subprocess.run(
        ["git",*args],
        cwd=cwd,
        env=ENV29,
        capture_output=True,
        text=True
    )

    if r.returncode:

        raise RuntimeError(
            (r.stdout+r.stderr)
            .replace(
                TOKEN29,"[REDACTED]"
            )
            .replace(
                AUTH29,"[REDACTED]"
            )[:1500]
        )

    return r.stdout.strip()

if not REPO29.exists():

    git29(
        "clone",
        "--branch",BRANCH29,
        "--single-branch",
        f"https://github.com/{OWNER29}/{PUBLIC29}.git",
        str(REPO29)
    )

else:

    require29(
        git29(
            "branch",
            "--show-current",
            cwd=REPO29
        )==BRANCH29,
        "Unexpected branch."
    )

    git29(
        "pull","--ff-only",
        cwd=REPO29
    )

git29(
    "merge-base",
    "--is-ancestor",
    PREVIOUS29,
    "HEAD",
    cwd=REPO29
)

BACKUP29 = (
    REPO29/"research_stage28bc"
)

BACKUP29.mkdir(exist_ok=True)

for folder in [
    TABLE29,FIG29,AUD29
]:

    shutil.copytree(
        folder,
        BACKUP29/folder.name,
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns(
            "*remote_manifest*",
            "*final_summary*"
        )
    )

for path in [
    COMPLETE29,
    PATCHED29,
    OOF_SOURCE29
]:

    shutil.copy2(
        path,
        BACKUP29/path.name
    )

git29(
    "config","user.name",
    "Research Backup",
    cwd=REPO29
)

git29(
    "config","user.email",
    "research-backup@users.noreply.github.com",
    cwd=REPO29
)

git29(
    "add","research_stage28bc",
    cwd=REPO29
)

if git29(
    "status","--porcelain",
    "--","research_stage28bc",
    cwd=REPO29
):

    git29(
        "commit","-m",
        "Stage 28BC: group-disjoint OOF "
        "evidence and CSEF-Net fusion pilot",
        cwd=REPO29
    )

git29(
    "push","origin",
    f"HEAD:{BRANCH29}",
    cwd=REPO29
)

LOCAL29 = git29(
    "rev-parse","HEAD",
    cwd=REPO29
)

REMOTE_HEAD29 = git29(
    "ls-remote","origin",
    f"refs/heads/{BRANCH29}",
    cwd=REPO29
).split()[0]

require29(
    LOCAL29==REMOTE_HEAD29,
    "GitHub synchronization failure."
)

for record in FIG_MANIFEST29:

    path = BACKUP29/record["path"]

    require29(
        path.exists()
        and sha29(path)==record["sha256"],
        "Figure verification failed."
    )

tracked29 = git29(
    "ls-files",
    cwd=REPO29
).splitlines()

INVENTORY29 = {
    fmt:sum(
        p.lower().endswith("."+fmt)
        for p in tracked29
    )
    for fmt in ["png","pdf","svg"]
}

SUMMARY_FINAL29.update({
    "github_synchronized":True,
    "final_public_commit":LOCAL29,
    "private_release":RELEASE29["html_url"],
    "github_image_inventory":INVENTORY29,
    "google_drive_used":False,
    "manual_saving_required":False,
    "runtime_minutes":(
        time.time()-START29
    )/60
})

FINAL29 = (
    AUD29/"stage28bc_final_summary.json"
)

json29(
    FINAL29,
    SUMMARY_FINAL29
)

upload(FINAL29)

MANIFEST29 = (
    AUD29/"stage28bc_remote_manifest.json"
)

json29(
    MANIFEST29,
    list(REMOTE.values())
)

upload(MANIFEST29)

section29("FINAL STAGE 28BC RESEARCH REPORT")

print("\nOOF BACKBONE PERFORMANCE")

print(
    pd.DataFrame(
        OOF_ROWS29
    ).to_string(index=False)
)

print("\nALL SYSTEM RESULTS")

print(
    RESULTS29.to_string(index=False)
)

print("\nPAIRED STATISTICS")

print(
    STAT29.to_string(index=False)
)

print("\nFINAL SUMMARY")

print(
    json.dumps(
        SUMMARY_FINAL29,
        indent=2
    )
)

print("\nPublic commit:",LOCAL29)
print("Private release:",RELEASE29["html_url"])
print("Verified assets:",len(REMOTE))
print("GitHub figures:",INVENTORY29)
print("GitHub synchronized: True")
print("Google Drive used: NO")

section29(
    "STAGE 28BC COMPLETE — "
    + SUMMARY_FINAL29["decision"]
)