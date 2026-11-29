# =====================================================================
# STAGE 15 — RELIABILITY-AWARE SENTIMENT NETWORK (RAS-NET)
# STEPS 291–305
# TRAINING + EVALUATION + FIGURES + PERMANENT GITHUB BACKUP
# =====================================================================

import os
import gc
import re
import io
import sys
import json
import math
import time
import random
import shutil
import hashlib
import zipfile
import getpass
import base64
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

from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoModel,
    AutoTokenizer,
    get_linear_schedule_with_warmup
)

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    log_loss
)

from scipy.stats import binomtest

START = time.time()

def section(title):
    print("\n" + "=" * 90)
    print(title)
    print("=" * 90)

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

require(
    torch.cuda.is_available(),
    "Enable GPU acceleration in Kaggle."
)

DEVICE = torch.device("cuda")

WORK = Path("/kaggle/working")
INPUT = Path("/kaggle/input")

ROOT = WORK / "sentiment_research_stage15"

REC = ROOT / "recovered"
TABLES = ROOT / "tables"
AUDIT = ROOT / "audit"
MODELS = ROOT / "checkpoints"
PRED = ROOT / "private_predictions"
FIGURES = ROOT / "figures"

for folder in [
    REC, TABLES, AUDIT,
    MODELS, PRED, FIGURES
]:
    folder.mkdir(parents=True, exist_ok=True)

for fmt in ["png", "pdf", "svg"]:
    (FIGURES / fmt).mkdir(exist_ok=True)

OWNER = "ankita6876"

PUBLIC_REPO = "bangla-sentiment-research"

PRIVATE_REPO = (
    "bangla-sentiment-research-artifacts"
)

BRANCH = (
    "research/reconstruction-20261127-080232"
)

PREVIOUS_COMMIT = (
    "8b68c48f61bb5b2aee940d407af5e65c41e0619e"
)

NEW_TAG = "stage15-rasnet-development-v1"

BASELINE_TAG = "stage6b-locked-baselines-v1"

OOF_TAG = "stage7de-dgsl-screening-v1"

RAW_SHA = (
    "4580950af06bbfbe5bd79e20957b63a2"
    "ed122af2a6a3e685b10576d3f70241c5"
)

LABELS = ["Negative", "Neutral", "Positive"]

LABEL_MAP = {
    label: i
    for i, label in enumerate(LABELS)
}

CONFIG = {
    "backbone": "csebuetnlp/banglabert_large",
    "max_length": 96,
    "micro_batch": 8,
    "accumulation": 4,
    "eval_batch": 16,
    "epochs": 4,
    "encoder_lr": 1e-5,
    "head_lr": 1e-4,
    "weight_decay": .01,
    "warmup_fraction": .10,
    "hidden_dim": 128,
    "dropout": .15,
    "maximum_softening": .15,
    "minimum_sample_weight": .70,
    "reliability_loss_weight": .10,
    "screening_seed": 42,
    "confirmation_seeds": [123, 2026],
    "minimum_screening_gain": .01,
    "bootstrap_repetitions": 5000
}

def sha256(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)

    return h.hexdigest()

def save_json(path, obj):
    path.write_text(
        json.dumps(
            obj,
            indent=2,
            ensure_ascii=False,
            default=str
        ),
        encoding="utf-8"
    )

def save_table(name, data):
    df = (
        data.copy()
        if isinstance(data, pd.DataFrame)
        else pd.DataFrame(data)
    )

    df.to_csv(
        TABLES / f"{name}.csv",
        index=False
    )

    (TABLES / f"{name}.tex").write_text(
        df.to_latex(
            index=False,
            escape=True,
            float_format="%.4f"
        ),
        encoding="utf-8"
    )

    return df

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def clean_gpu():
    gc.collect()
    torch.cuda.empty_cache()

# =====================================================================
# STEP 291 — GITHUB AUTHENTICATION AND SOURCE BACKUP
# =====================================================================

section("STEP 291 — VERIFIED GITHUB CONNECTION")

TOKEN = getpass.getpass(
    "Enter your GitHub token: "
).strip()

SESSION = requests.Session()

SESSION.headers.update({
    "Authorization": f"Bearer {TOKEN}",
    "Accept": "application/vnd.github+json",
    "X-GitHub-Api-Version": "2022-11-28"
})

API = "https://api.github.com"

PUBAPI = f"{API}/repos/{OWNER}/{PUBLIC_REPO}"

PRIVAPI = f"{API}/repos/{OWNER}/{PRIVATE_REPO}"

def api(method, url, **kwargs):

    response = SESSION.request(
        method,
        url,
        timeout=120,
        **kwargs
    )

    if not response.ok:
        raise RuntimeError(
            f"GitHub HTTP {response.status_code}: "
            + response.text[:500]
        )

    return response

api("GET", f"{API}/user")

require(
    api("GET", PRIVAPI).json()["private"],
    "Artifact repository must be private."
)

api(
    "GET",
    f"{PUBAPI}/commits/{PREVIOUS_COMMIT}"
)

def assets(tag):

    release = api(
        "GET",
        f"{PRIVAPI}/releases/tags/{tag}"
    ).json()

    output = []
    page = 1

    while True:

        batch = api(
            "GET",
            f"{PRIVAPI}/releases/"
            f"{release['id']}/assets",
            params={
                "per_page": 100,
                "page": page
            }
        ).json()

        output.extend(batch)

        if len(batch) < 100:
            break

        page += 1

    return output

def download(asset):

    path = REC / asset["name"]

    expected = asset.get("digest", "")

    require(
        expected.startswith("sha256:"),
        "Remote SHA256 unavailable."
    )

    expected = expected.split(":", 1)[1]

    if (
        path.exists()
        and path.stat().st_size == asset["size"]
        and sha256(path) == expected
    ):
        return path

    response = SESSION.get(
        asset["url"],
        headers={
            "Accept": "application/octet-stream"
        },
        stream=True,
        timeout=600
    )

    response.raise_for_status()

    temporary = path.with_suffix(
        path.suffix + ".part"
    )

    with open(temporary, "wb") as f:

        for chunk in response.iter_content(
            chunk_size=1024 * 1024
        ):
            if chunk:
                f.write(chunk)

    require(
        temporary.stat().st_size == asset["size"],
        "Downloaded size mismatch."
    )

    require(
        sha256(temporary) == expected,
        "Downloaded SHA256 mismatch."
    )

    temporary.replace(path)

    print("Recovered:", path.name)

    return path

def find_asset(tag, prefix, suffix):

    matches = [
        a for a in assets(tag)
        if a["name"].startswith(prefix)
        and a["name"].endswith(suffix)
    ]

    require(
        len(matches) == 1,
        f"Ambiguous or missing asset: {prefix}"
    )

    return matches[0]

response = SESSION.get(
    f"{PRIVAPI}/releases/tags/{NEW_TAG}",
    timeout=60
)

if response.status_code == 404:

    RELEASE = api(
        "POST",
        f"{PRIVAPI}/releases",
        json={
            "tag_name": NEW_TAG,
            "name": "Stage 15 RAS-Net Development",
            "draft": False,
            "prerelease": False
        }
    ).json()

else:

    response.raise_for_status()
    RELEASE = response.json()

REMOTE_MANIFEST = []

def upload(path):

    path = Path(path)

    digest = sha256(path)

    name = (
        f"{path.stem}_{digest[:12]}"
        f"{path.suffix}"
    )

    matches = [
        a for a in assets(NEW_TAG)
        if a["name"] == name
    ]

    if matches:

        asset = matches[0]

    else:

        url = RELEASE["upload_url"].split("{")[0]

        with open(path, "rb") as f:

            response = SESSION.post(
                url,
                params={"name": name},
                headers={
                    "Content-Type":
                        "application/octet-stream"
                },
                data=f,
                timeout=1200
            )

        response.raise_for_status()

        asset = response.json()

    remote = api(
        "GET",
        f"{PRIVAPI}/releases/assets/"
        f"{asset['id']}"
    ).json()

    require(
        remote["size"] == path.stat().st_size,
        "Remote asset size mismatch."
    )

    require(
        remote.get("digest")
        == "sha256:" + digest,
        "Remote asset SHA256 mismatch."
    )

    record = {
        "name": name,
        "asset_id": remote["id"],
        "sha256": digest,
        "size_bytes": remote["size"]
    }

    REMOTE_MANIFEST.append(record)

    print("Remote verified:", name)

    return record

history = get_ipython().user_ns.get("In", [])

source_candidates = [
    cell for cell in history
    if "STAGE 15 — RELIABILITY-AWARE" in cell
    and "STEP 305" in cell
    and len(cell) > 10000
]

require(
    bool(source_candidates),
    "Could not recover executed cell source."
)

SOURCE = ROOT / "stage15_complete.py"

SOURCE.write_text(
    source_candidates[-1],
    encoding="utf-8"
)

require(
    TOKEN not in SOURCE.read_text(),
    "Unexpected token in source."
)

SOURCE_SHA = sha256(SOURCE)

CONFIG_PATH = AUDIT / "stage15_config.json"

save_json(CONFIG_PATH, CONFIG)

CONFIG_SHA = sha256(CONFIG_PATH)

upload(SOURCE)
upload(CONFIG_PATH)

print("GPU:", torch.cuda.get_device_name(0))
print("Authentication: PASS")
print("Source and configuration backed up.")

# =====================================================================
# STEP 292 — EXACT DATASET RECOVERY
# =====================================================================

section("STEP 292 — LOCKED DATASET RECOVERY")

raw_candidates = list(
    INPUT.rglob("BECS Dataset.csv")
)

require(
    bool(raw_candidates),
    "Attach the original BECS Kaggle dataset."
)

verified_raw = [
    p for p in raw_candidates
    if sha256(p) == RAW_SHA
]

require(
    bool(verified_raw),
    "Original dataset SHA256 mismatch."
)

RAW = pd.read_csv(verified_raw[0])

require(
    len(RAW) == 15584,
    "Unexpected raw dataset size."
)

PACKAGE = download(
    find_asset(
        BASELINE_TAG,
        "stage6b_reproducibility_package",
        ".zip"
    )
)

def zip_member(path, suffix):

    with zipfile.ZipFile(path) as z:

        matches = [
            name for name in z.namelist()
            if name.endswith(suffix)
        ]

        require(
            len(matches) == 1,
            f"Missing or ambiguous member: {suffix}"
        )

        return z.read(matches[0])

def normalize_text(text):

    text = unicodedata.normalize(
        "NFC", str(text)
    )

    text = re.sub(
        r"[\u200b\u200c\u200d\u2060\ufeff]",
        "",
        text
    )

    return re.sub(
        r"\s+", " ", text
    ).strip().casefold()

try:

    from normalizer import normalize as bn_normalize

except ImportError:

    subprocess.check_call([
        sys.executable,
        "-m", "pip", "install", "-q",
        "git+https://github.com/csebuetnlp/normalizer"
    ])

    from normalizer import normalize as bn_normalize

def recover_partition(split):

    membership = pd.read_csv(
        io.BytesIO(
            zip_member(
                PACKAGE,
                f"seed42_{split}.csv"
            )
        ),
        dtype={
            "sample_id": str,
            "group_id": str
        }
    ).sort_values("partition_order")

    frame = RAW.iloc[
        membership.raw_row_id.to_numpy()
    ].copy().reset_index(drop=True)

    frame["text_norm"] = (
        frame.Bangla.map(normalize_text)
    )

    frame["sample_id"] = (
        frame.text_norm.map(
            lambda t: hashlib.sha256(
                t.encode("utf-8")
            ).hexdigest()
        )
    )

    frame["Label"] = (
        frame.Label.astype(str)
        .str.strip().str.title()
    )

    require(
        np.array_equal(
            frame.sample_id.to_numpy(),
            membership.sample_id.to_numpy()
        ),
        "Sample identity mismatch."
    )

    require(
        np.array_equal(
            frame.Label.to_numpy(),
            membership.Label.to_numpy()
        ),
        "Label mismatch."
    )

    frame["group_id"] = (
        membership.group_id.to_numpy()
    )

    frame["label_id"] = (
        frame.Label.map(LABEL_MAP)
    )

    frame["model_text"] = (
        frame.text_norm.map(bn_normalize)
    )

    frame["word_count"] = (
        frame.text_norm.str.split().str.len()
    )

    return frame

TRAIN = recover_partition("train")
VAL = recover_partition("val")

require(
    len(TRAIN) == 9204 and len(VAL) == 1840,
    "Locked partition size mismatch."
)

for column in [
    "sample_id", "group_id", "model_text"
]:

    require(
        not (
            set(TRAIN[column])
            & set(VAL[column])
        ),
        f"Partition overlap: {column}"
    )

YTR = TRAIN.label_id.to_numpy(dtype=int)
YVA = VAL.label_id.to_numpy(dtype=int)

IDS = VAL.sample_id.to_numpy(dtype=str)

GROUPS = VAL.group_id.to_numpy(dtype=str)

print("Train:", len(TRAIN))
print("Validation:", len(VAL))
print("Partition integrity: PASS")
print("Test and external datasets not loaded.")

# =====================================================================
# STEP 293 — PREPROCESSING AND LABEL AUDIT
# =====================================================================

section("STEP 293 — TRAINING QUALITY AUDIT")

RAW["text_norm"] = RAW.Bangla.map(
    normalize_text
)

RAW["label_clean"] = (
    RAW.Label.astype(str)
    .str.strip().str.title()
)

conflicts = (
    RAW.groupby("text_norm")
    .label_clean.nunique()
)

conflict_keys = set(
    conflicts[conflicts > 1].index
)

require(
    not (
        conflict_keys
        & set(TRAIN.text_norm)
    ),
    "Conflicting labels in locked training data."
)

AUDIT_ROWS = []

for split, frame in [
    ("train", TRAIN),
    ("validation", VAL)
]:

    for label in LABELS:

        sub = frame[
            frame.Label == label
        ]

        AUDIT_ROWS.append({
            "split": split,
            "class": label,
            "samples": len(sub),
            "mean_words": sub.word_count.mean(),
            "median_words": sub.word_count.median(),
            "latin_fraction": sub.text_norm.str.contains(
                r"[A-Za-z]",
                regex=True
            ).mean(),
            "question_fraction": sub.text_norm.str.contains(
                r"\?",
                regex=True
            ).mean(),
            "exclamation_fraction": sub.text_norm.str.contains(
                "!",
                regex=False
            ).mean()
        })

QUALITY = save_table(
    "15_01_preprocessing_audit",
    AUDIT_ROWS
)

print(QUALITY.to_string(index=False))

print(
    "Conflicting normalized groups:",
    len(conflict_keys)
)

# =====================================================================
# STEP 294 — OUT-OF-FOLD SUPERVISION RECOVERY
# =====================================================================

section("STEP 294 — TRAINING-ONLY OOF RECOVERY")

OOF_PATH = download(
    find_asset(
        OOF_TAG,
        "locked_oof_",
        ".npz"
    )
)

with np.load(
    OOF_PATH,
    allow_pickle=False
) as z:

    oof_ids = z["sample_id"].astype(str)

    oof_labels = z["labels"].astype(int)

    oof_probabilities = (
        z["probabilities"].astype(np.float64)
    )

    oof_folds = z["fold_id"].astype(int)

    oof_groups = z["group_id"].astype(str)

require(
    len(np.unique(oof_ids)) == len(TRAIN),
    "Duplicate or missing OOF identifiers."
)

lookup = {
    sample_id: i
    for i, sample_id in enumerate(oof_ids)
}

order = np.asarray([
    lookup[sample_id]
    for sample_id in TRAIN.sample_id
])

OOF = oof_probabilities[order]
OOF_FOLDS = oof_folds[order]
OOF_GROUPS = oof_groups[order]

require(
    np.array_equal(
        oof_labels[order], YTR
    ),
    "OOF label mismatch."
)

require(
    OOF.shape == (len(TRAIN), 3),
    "Unexpected OOF probability shape."
)

require(
    np.isfinite(OOF).all()
    and (OOF >= 0).all()
    and np.allclose(
        OOF.sum(1), 1, atol=1e-5
    ),
    "Invalid OOF probabilities."
)

fold_check = pd.DataFrame({
    "group": TRAIN.group_id,
    "fold": OOF_FOLDS
})

require(
    fold_check.groupby("group").fold.nunique().max() == 1,
    "Training group crosses OOF folds."
)

OOF_TRUE = OOF[
    np.arange(len(YTR)), YTR
]

OOF_PRED = OOF.argmax(1)

OOF_CORRECT = (
    OOF_PRED == YTR
).astype(np.float32)

OOF_ENTROPY = (
    -(OOF * np.log(
        np.clip(OOF, 1e-12, 1)
    )).sum(1) / np.log(3)
)

# Ambiguity proxy:
# high entropy indicates uncertainty,
# not confirmed annotation error.

AMBIGUITY = np.clip(
    OOF_ENTROPY,
    0, 1
).astype(np.float32)

# Conservative supervision.
# The original label always retains >= 85% mass.

SOFTEN = (
    CONFIG["maximum_softening"]
    * AMBIGUITY
)

HARD_TARGETS = np.eye(
    3, dtype=np.float32
)[YTR]

SOFT_TARGETS = (
    (1 - SOFTEN[:, None]) * HARD_TARGETS
    + SOFTEN[:, None] * OOF
).astype(np.float32)

# Reduce influence only for confident disagreement.
# Uncertain but difficult examples retain full weight.

CONFIDENT_DISAGREEMENT = (
    (1 - OOF_CORRECT)
    * (1 - OOF_ENTROPY)
)

SAMPLE_WEIGHTS = (
    1
    - (
        1 - CONFIG["minimum_sample_weight"]
    ) * CONFIDENT_DISAGREEMENT
).astype(np.float32)

# Normalize within each training class to avoid
# introducing an unintended class-prior change.

for c in range(3):

    mask = YTR == c

    SAMPLE_WEIGHTS[mask] /= (
        SAMPLE_WEIGHTS[mask].mean()
    )

# Reliability target is OOF support for the
# observed training label, not a gold noise label.

RELIABILITY = OOF_TRUE.astype(np.float32)

require(
    np.allclose(
        SOFT_TARGETS.sum(1), 1,
        atol=1e-6
    ),
    "Invalid soft targets."
)

require(
    SOFT_TARGETS[
        np.arange(len(YTR)), YTR
    ].min() >= .85 - 1e-6,
    "Excessive target softening."
)

DIAGNOSTICS = save_table(
    "15_02_supervision_diagnostics",
    [
        {
            "class": LABELS[c],
            "samples": int((YTR == c).sum()),
            "oof_accuracy": OOF_CORRECT[
                YTR == c
            ].mean(),
            "mean_oof_label_support": RELIABILITY[
                YTR == c
            ].mean(),
            "mean_entropy": AMBIGUITY[
                YTR == c
            ].mean(),
            "mean_softening": SOFTEN[
                YTR == c
            ].mean(),
            "mean_weight": SAMPLE_WEIGHTS[
                YTR == c
            ].mean()
        }
        for c in range(3)
    ]
)

print(
    "OOF macro-F1:",
    f1_score(
        YTR, OOF_PRED,
        average="macro"
    )
)

print(DIAGNOSTICS.to_string(index=False))

np.savez_compressed(
    PRED / "stage15_training_supervision.npz",
    sample_id=TRAIN.sample_id.to_numpy(dtype=str),
    labels=YTR,
    fold_id=OOF_FOLDS,
    oof_probabilities=OOF,
    soft_targets=SOFT_TARGETS,
    sample_weights=SAMPLE_WEIGHTS,
    reliability=RELIABILITY,
    ambiguity=AMBIGUITY
)

upload(
    PRED / "stage15_training_supervision.npz"
)

# =====================================================================
# STEP 295 — STRONGER BACKBONE AND TOKENIZATION
# =====================================================================

section("STEP 295 — BACKBONE AND TOKENIZATION")

BACKBONE = CONFIG["backbone"]

TOKENIZER = AutoTokenizer.from_pretrained(
    BACKBONE
)

MAX_LENGTH = CONFIG["max_length"]

def tokenize_frame(frame):

    encoded = TOKENIZER(
        frame.model_text.tolist(),
        max_length=MAX_LENGTH,
        truncation=True,
        padding="max_length",
        return_special_tokens_mask=True,
        return_tensors="pt"
    )

    valid = (
        encoded["attention_mask"].bool()
        & ~encoded["special_tokens_mask"].bool()
    )

    return {
        "input_ids": encoded["input_ids"],
        "attention_mask": encoded["attention_mask"],
        "valid": valid
    }

TRAIN_TOKENS = tokenize_frame(TRAIN)
VAL_TOKENS = tokenize_frame(VAL)

TOKEN_AUDIT = save_table(
    "15_03_tokenization",
    [
        {
            "split": split,
            "samples": len(frame),
            "mean_retained_tokens": float(
                tokens["valid"].sum(1).float().mean()
            ),
            "fraction_at_length_limit": float(
                (
                    tokens["attention_mask"].sum(1)
                    == MAX_LENGTH
                ).float().mean()
            )
        }
        for split, frame, tokens in [
            ("train", TRAIN, TRAIN_TOKENS),
            ("validation", VAL, VAL_TOKENS)
        ]
    ]
)

print(TOKEN_AUDIT.to_string(index=False))

class SentimentDataset(Dataset):

    def __init__(self, training):

        self.training = training

        self.tokens = (
            TRAIN_TOKENS
            if training
            else VAL_TOKENS
        )

        self.labels = torch.tensor(
            YTR if training else YVA,
            dtype=torch.long
        )

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):

        item = {
            key: value[i]
            for key, value in self.tokens.items()
        }

        item["labels"] = self.labels[i]

        if self.training:

            item["soft_targets"] = torch.tensor(
                SOFT_TARGETS[i],
                dtype=torch.float32
            )

            item["sample_weight"] = torch.tensor(
                SAMPLE_WEIGHTS[i],
                dtype=torch.float32
            )

            item["reliability"] = torch.tensor(
                RELIABILITY[i],
                dtype=torch.float32
            )

        return item

TRAIN_DS = SentimentDataset(True)
VAL_DS = SentimentDataset(False)

# =====================================================================
# STEP 296 — RAS-NET ARCHITECTURE
# =====================================================================

section("STEP 296 — RAS-NET ARCHITECTURE")

DIM = CONFIG["hidden_dim"]

DROPOUT = CONFIG["dropout"]

class RASNet(nn.Module):

    def __init__(self, mode):

        super().__init__()

        self.mode = mode

        self.encoder = AutoModel.from_pretrained(
            BACKBONE
        )

        if hasattr(
            self.encoder,
            "gradient_checkpointing_enable"
        ):

            self.encoder.gradient_checkpointing_enable()

        hidden = self.encoder.config.hidden_size

        self.shared = nn.Sequential(
            nn.Linear(2 * hidden, DIM),
            nn.LayerNorm(DIM),
            nn.GELU(),
            nn.Dropout(DROPOUT)
        )

        self.semantic = nn.Linear(DIM, 3)

        if mode != "standard":

            self.context = nn.Sequential(
                nn.Linear(DIM, DIM),
                nn.LayerNorm(DIM),
                nn.GELU(),
                nn.Dropout(DROPOUT)
            )

            self.reliability_head = nn.Linear(
                DIM, 1
            )

            self.correction = nn.Linear(
                DIM, 3
            )

            nn.init.normal_(
                self.correction.weight,
                std=.001
            )

            nn.init.zeros_(
                self.correction.bias
            )

    def forward(
        self,
        input_ids,
        attention_mask,
        valid
    ):

        encoded = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask
        ).last_hidden_state

        mask = valid.unsqueeze(-1).to(
            encoded.dtype
        )

        mean = (
            (encoded * mask).sum(1)
            / mask.sum(1).clamp_min(1)
        )

        shared = self.shared(
            torch.cat(
                [encoded[:, 0], mean],
                dim=-1
            )
        )

        semantic_logits = self.semantic(shared)

        if self.mode == "standard":

            return {
                "logits": semantic_logits,
                "reliability": None,
                "semantic_logits": semantic_logits
            }

        context = self.context(shared)

        reliability = torch.sigmoid(
            self.reliability_head(context)
        ).squeeze(-1)

        correction = self.correction(context)

        if self.mode == "full":

            # Low estimated training-label support
            # permits stronger contextual correction.

            gate = (
                .25 + .75 * (1 - reliability)
            )

        else:

            # Same architecture and parameters.
            # Gate is not supervised by OOF targets.

            gate = (
                .25 + .75 * reliability
            )

        logits = (
            semantic_logits
            + gate.unsqueeze(-1) * correction
        )

        return {
            "logits": logits,
            "reliability": reliability,
            "semantic_logits": semantic_logits
        }

print("Architecture: implemented")
print("Backbone:", BACKBONE)
print("Representation dimension:", DIM)

# =====================================================================
# STEP 297 — TRAINING OBJECTIVES AND STOPPING RULE
# =====================================================================

section("STEP 297 — CONTROLLED TRAINING OBJECTIVES")

def compute_loss(mode, output, batch):

    logits = output["logits"].float()

    labels = batch["labels"]

    if mode in [
        "standard",
        "matched_control"
    ]:

        return F.cross_entropy(
            logits, labels
        )

    # Conservative noise-aware supervision.

    soft_targets = batch["soft_targets"]

    weights = batch["sample_weight"]

    per_sample = -(
        soft_targets
        * F.log_softmax(logits, dim=-1)
    ).sum(-1)

    classification_loss = (
        (per_sample * weights).sum()
        / weights.sum().clamp_min(1e-8)
    )

    if mode == "noise_aware_loss":

        return classification_loss

    reliability_loss = F.mse_loss(
        output["reliability"].float(),
        batch["reliability"]
    )

    return (
        classification_loss
        + CONFIG["reliability_loss_weight"]
        * reliability_loss
    )

PROTOCOL = {
    "primary_metric": "validation_macro_f1",
    "primary_comparison": "full_vs_matched_control",
    "screening_seed": 42,
    "confirmation_rule": (
        "Full model must exceed both matched control "
        "and noise-aware loss by at least 0.01 "
        "absolute validation macro-F1."
    ),
    "confirmation_seeds": [123, 2026],
    "test_access": False,
    "external_access": False,
    "human_verified_noise_labels": False,
    "novelty_verified": False
}

save_json(
    AUDIT / "stage15_protocol.json",
    PROTOCOL
)

upload(
    AUDIT / "stage15_protocol.json"
)

print(json.dumps(PROTOCOL, indent=2))

# =====================================================================
# STEP 298 — TRAINING AND INFERENCE UTILITIES
# =====================================================================

section("STEP 298 — TRAINING ENGINE")

def move_batch(batch):

    return {
        key: value.to(
            DEVICE, non_blocking=True
        )
        for key, value in batch.items()
    }

def forward_batch(model, batch):

    return model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        valid=batch["valid"]
    )

def metrics(y, probabilities):

    pred = probabilities.argmax(1)

    confidence = probabilities.max(1)

    correct = pred == y

    ece = 0.0

    edges = np.linspace(0, 1, 16)

    for lo, hi in zip(
        edges[:-1], edges[1:]
    ):

        mask = (
            (confidence >= lo)
            & (
                confidence <= hi
                if hi == 1
                else confidence < hi
            )
        )

        if mask.any():

            ece += mask.mean() * abs(
                correct[mask].mean()
                - confidence[mask].mean()
            )

    return {
        "accuracy": float(
            accuracy_score(y, pred)
        ),
        "macro_f1": float(
            f1_score(
                y, pred,
                labels=[0, 1, 2],
                average="macro",
                zero_division=0
            )
        ),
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
        "nll": float(
            log_loss(
                y, probabilities,
                labels=[0, 1, 2]
            )
        ),
        "brier": float(
            np.mean(
                np.sum(
                    (
                        probabilities
                        - np.eye(3)[y]
                    ) ** 2,
                    axis=1
                )
            )
        ),
        "ece": float(ece)
    }

VAL_LOADER = DataLoader(
    VAL_DS,
    batch_size=CONFIG["eval_batch"],
    shuffle=False,
    num_workers=0,
    pin_memory=True
)

@torch.inference_mode()
def evaluate(model):

    model.eval()

    probabilities = []
    reliability = []

    for batch in VAL_LOADER:

        batch = move_batch(batch)

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16
        ):

            output = forward_batch(
                model, batch
            )

        p = torch.softmax(
            output["logits"].float(),
            dim=-1
        )

        probabilities.append(
            p.cpu().numpy()
        )

        if output["reliability"] is not None:

            reliability.append(
                output["reliability"]
                .float().cpu().numpy()
            )

    p = np.concatenate(probabilities)

    r = (
        np.concatenate(reliability)
        if reliability
        else np.full(
            len(YVA), np.nan,
            dtype=np.float32
        )
    )

    require(
        np.isfinite(p).all(),
        "Nonfinite validation probabilities."
    )

    return p, r, metrics(YVA, p)

RUNS = {}
PROBS = {}

def recover_completed(name):

    matches = [
        a for a in assets(NEW_TAG)
        if a["name"].startswith(
            name + "_completed_"
        )
        and a["name"].endswith(".json")
    ]

    if not matches:
        return False

    compatible = []

    for asset in matches:

        record = json.loads(
            download(asset).read_text()
        )

        if (
            record["config_sha256"] == CONFIG_SHA
            and record["source_sha256"] == SOURCE_SHA
        ):

            compatible.append(record)

    require(
        len(compatible) == 1,
        f"Incompatible or duplicate completed run: {name}"
    )

    record = compatible[0]

    current_assets = assets(NEW_TAG)

    ckpt = [
        a for a in current_assets
        if a.get("digest")
        == "sha256:" + record["checkpoint_sha256"]
        and a["name"].startswith(name + "_")
        and a["name"].endswith(".pt")
    ]

    require(
        len(ckpt) == 1,
        f"Missing checkpoint: {name}"
    )

    predictions = [
        a for a in current_assets
        if a.get("digest")
        == "sha256:" + record["prediction_sha256"]
        and a["name"].startswith(name + "_")
        and a["name"].endswith(".npz")
    ]

    require(
        len(predictions) == 1,
        f"Missing predictions: {name}"
    )

    with np.load(
        download(predictions[0]),
        allow_pickle=False
    ) as z:

        require(
            np.array_equal(
                z["sample_id"].astype(str), IDS
            ),
            "Recovered sample identity mismatch."
        )

        require(
            np.array_equal(
                z["labels"], YVA
            ),
            "Recovered label mismatch."
        )

        p = z["probabilities"]

    require(
        abs(
            metrics(YVA, p)["macro_f1"]
            - record["metrics"]["macro_f1"]
        ) < 1e-9,
        "Recovered metric mismatch."
    )

    RUNS[name] = record
    PROBS[name] = p

    print(
        "Recovered completed run:",
        name,
        record["metrics"]["macro_f1"]
    )

    return True

# =====================================================================
# STEP 299 — RESUMABLE GPU TRAINING
# =====================================================================

section("STEP 299 — GPU TRAINING")

def train_run(mode, seed):

    name = f"{mode}_seed{seed}"

    if recover_completed(name):
        return

    section(f"TRAINING — {name}")

    clean_gpu()
    seed_everything(seed)

    run_start = time.time()

    model = RASNet(mode).to(DEVICE)

    total_parameters = sum(
        p.numel()
        for p in model.parameters()
    )

    generator = torch.Generator()

    generator.manual_seed(seed)

    loader = DataLoader(
        TRAIN_DS,
        batch_size=CONFIG["micro_batch"],
        shuffle=True,
        generator=generator,
        num_workers=0,
        pin_memory=True
    )

    encoder_parameters = list(
        model.encoder.parameters()
    )

    head_parameters = [
        p for n, p in model.named_parameters()
        if not n.startswith("encoder.")
    ]

    optimizer = torch.optim.AdamW(
        [
            {
                "params": encoder_parameters,
                "lr": CONFIG["encoder_lr"]
            },
            {
                "params": head_parameters,
                "lr": CONFIG["head_lr"]
            }
        ],
        weight_decay=CONFIG["weight_decay"]
    )

    accumulation = CONFIG["accumulation"]

    steps_per_epoch = math.ceil(
        len(loader) / accumulation
    )

    total_steps = (
        steps_per_epoch * CONFIG["epochs"]
    )

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(
            total_steps
            * CONFIG["warmup_fraction"]
        ),
        num_training_steps=total_steps
    )

    scaler = torch.amp.GradScaler("cuda")

    checkpoint_path = (
        MODELS / f"{name}_model.pt"
    )

    best_f1 = -1
    best_epoch = None
    training_history = []

    for epoch in range(
        1, CONFIG["epochs"] + 1
    ):

        model.train()

        optimizer.zero_grad(
            set_to_none=True
        )

        losses = []

        for step, batch in enumerate(
            loader, start=1
        ):

            batch = move_batch(batch)

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16
            ):

                output = forward_batch(
                    model, batch
                )

                loss = compute_loss(
                    mode, output, batch
                )

            require(
                torch.isfinite(loss).item(),
                f"Nonfinite loss: {name}"
            )

            group_start = (
                (step - 1) // accumulation
            ) * accumulation

            actual_accumulation = min(
                accumulation,
                len(loader) - group_start
            )

            scaler.scale(
                loss / actual_accumulation
            ).backward()

            losses.append(
                float(loss.detach().cpu())
            )

            if (
                step % accumulation == 0
                or step == len(loader)
            ):

                scaler.unscale_(optimizer)

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    1.0
                )

                previous_scale = scaler.get_scale()

                scaler.step(optimizer)
                scaler.update()

                if (
                    scaler.get_scale()
                    >= previous_scale
                ):

                    scheduler.step()

                optimizer.zero_grad(
                    set_to_none=True
                )

            if step % 250 == 0:

                print(
                    f"{name} | epoch {epoch} | "
                    f"step {step}/{len(loader)} | "
                    f"loss {np.mean(losses):.4f}",
                    flush=True
                )

        p, r, result = evaluate(model)

        record = {
            "epoch": epoch,
            "training_loss": float(
                np.mean(losses)
            ),
            **result
        }

        training_history.append(record)

        print(
            json.dumps(record, indent=2),
            flush=True
        )

        if result["macro_f1"] > best_f1:

            best_f1 = result["macro_f1"]
            best_epoch = epoch

            # Compact checkpoint.
            # Reload and reevaluate before archiving.

            state = {
                key: (
                    value.detach().cpu().half()
                    if value.is_floating_point()
                    else value.detach().cpu()
                )
                for key, value
                in model.state_dict().items()
            }

            torch.save(
                state,
                checkpoint_path
            )

            del state

            print(
                "New best checkpoint:",
                best_f1
            )

    del optimizer, scheduler, scaler

    clean_gpu()

    state = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(
        state, strict=True
    )

    del state

    p, r, result = evaluate(model)

    prediction_path = (
        PRED / f"{name}_val.npz"
    )

    np.savez_compressed(
        prediction_path,
        sample_id=IDS,
        labels=YVA,
        group_id=GROUPS,
        probabilities=p,
        reliability=r
    )

    completed = {
        "name": name,
        "mode": mode,
        "seed": seed,
        "config_sha256": CONFIG_SHA,
        "source_sha256": SOURCE_SHA,
        "checkpoint_sha256": sha256(
            checkpoint_path
        ),
        "prediction_sha256": sha256(
            prediction_path
        ),
        "checkpoint_size_bytes":
            checkpoint_path.stat().st_size,
        "total_parameters": total_parameters,
        "best_epoch": best_epoch,
        "best_epoch_macro_f1": best_f1,
        "metrics": result,
        "history": training_history,
        "runtime_minutes": (
            time.time() - run_start
        ) / 60
    }

    completed_path = (
        AUDIT / f"{name}_completed.json"
    )

    save_json(
        completed_path,
        completed
    )

    # Save each completed model immediately.

    upload(checkpoint_path)
    upload(prediction_path)
    upload(completed_path)

    RUNS[name] = completed
    PROBS[name] = p

    print(
        "Completed and remotely verified:",
        name,
        "| F1:",
        result["macro_f1"]
    )

    del model

    clean_gpu()

    # Remote checkpoint is verified.
    # Remove local copy to conserve Kaggle storage.

    checkpoint_path.unlink(
        missing_ok=True
    )

SCREENING_MODES = [
    "standard",
    "matched_control",
    "noise_aware_loss",
    "full"
]

for mode in SCREENING_MODES:

    train_run(
        mode,
        CONFIG["screening_seed"]
    )

# =====================================================================
# STEP 300 — SCREENING DECISION AND CONDITIONAL CONFIRMATION
# =====================================================================

section("STEP 300 — SCREENING DECISION")

screening = {
    mode: RUNS[
        f"{mode}_seed42"
    ]["metrics"]["macro_f1"]
    for mode in SCREENING_MODES
}

require(
    len({
        RUNS[
            f"{mode}_seed42"
        ]["total_parameters"]
        for mode in [
            "matched_control",
            "noise_aware_loss",
            "full"
        ]
    }) == 1,
    "Parameter matching failed."
)

gain_control = (
    screening["full"]
    - screening["matched_control"]
)

gain_loss = (
    screening["full"]
    - screening["noise_aware_loss"]
)

CONTINUE = (
    gain_control
    >= CONFIG["minimum_screening_gain"]
    and gain_loss
    >= CONFIG["minimum_screening_gain"]
)

SCREENING_REPORT = {
    "scores": screening,
    "gain_vs_control": gain_control,
    "gain_vs_loss_only": gain_loss,
    "confirmation_triggered": CONTINUE
}

print(json.dumps(
    SCREENING_REPORT,
    indent=2
))

save_json(
    AUDIT / "stage15_screening_decision.json",
    SCREENING_REPORT
)

upload(
    AUDIT / "stage15_screening_decision.json"
)

if CONTINUE:

    for seed in CONFIG["confirmation_seeds"]:

        for mode in [
            "matched_control",
            "noise_aware_loss",
            "full"
        ]:

            train_run(mode, seed)

else:

    print(
        "Prespecified screening threshold not met."
    )

    print(
        "Additional seed training skipped "
        "to conserve GPU time."
    )

# =====================================================================
# STEP 301 — HISTORICAL REFERENCE RECOVERY
# =====================================================================

section("STEP 301 — HISTORICAL MODEL COMPARISON")

historical_path = download(
    find_asset(
        "stage7c-specialist-discovery-v1",
        "sentiment_stage7c_private_",
        ".zip"
    )
)

historical_bytes = zip_member(
    historical_path,
    "stage7c_aligned_15_models.npz"
)

with np.load(
    io.BytesIO(historical_bytes),
    allow_pickle=False
) as z:

    require(
        np.array_equal(
            z["sample_id"].astype(str),
            IDS
        ),
        "Historical membership mismatch."
    )

    require(
        np.array_equal(
            z["labels"], YVA
        ),
        "Historical label mismatch."
    )

    PROBS["historical_prototype_family"] = (
        z["ensemble_prototype_family"]
    )

    names = z["model_names"].astype(str)

    for name in [
        "base_standard",
        "large_standard",
        "base_pasnet",
        "large_pasnet"
    ]:

        matches = np.where(
            names == name
        )[0]

        require(
            len(matches) == 1,
            f"Missing historical model: {name}"
        )

        PROBS[f"historical_{name}"] = (
            z["probabilities"][matches[0]]
        )

    PROBS["historical_base_large_standard"] = (
        PROBS["historical_base_standard"]
        + PROBS["historical_large_standard"]
    ) / 2

baseline_bytes = zip_member(
    PACKAGE,
    "BanglaBERT_val.npz"
)

from scipy.special import softmax

with np.load(
    io.BytesIO(baseline_bytes),
    allow_pickle=False
) as z:

    require(
        np.array_equal(
            z["sample_id"].astype(str), IDS
        ),
        "Locked baseline membership mismatch."
    )

    require(
        np.array_equal(
            z["labels"], YVA
        ),
        "Locked baseline label mismatch."
    )

    PROBS["locked_banglabert"] = softmax(
        z["logits"].astype(np.float64),
        axis=1
    )

stage14_path = download(
    find_asset(
        "stage14-csenet-final-development-v1",
        "stage14_aligned_predictions_",
        ".npz"
    )
)

with np.load(
    stage14_path,
    allow_pickle=False
) as z:

    require(
        np.array_equal(
            z["sample_id"].astype(str), IDS
        ),
        "Stage 14 membership mismatch."
    )

    require(
        np.array_equal(
            z["labels"], YVA
        ),
        "Stage 14 label mismatch."
    )

    names = z["model_names"].astype(str)

    index = np.where(
        names == "full_ensemble"
    )[0]

    require(
        len(index) == 1,
        "CSE-Net ensemble missing."
    )

    PROBS["historical_csenet"] = (
        z["probabilities"][index[0]]
    )

if CONTINUE:

    for mode in [
        "matched_control",
        "noise_aware_loss",
        "full"
    ]:

        PROBS[f"{mode}_ensemble"] = np.mean(
            [
                PROBS[f"{mode}_seed{seed}"]
                for seed in [42, 123, 2026]
            ],
            axis=0
        )

CANDIDATE = (
    "full_ensemble"
    if CONTINUE
    else "full_seed42"
)

CONTROL = (
    "matched_control_ensemble"
    if CONTINUE
    else "matched_control_seed42"
)

LOSS_ONLY = (
    "noise_aware_loss_ensemble"
    if CONTINUE
    else "noise_aware_loss_seed42"
)

RESULTS = save_table(
    "15_04_model_comparison",
    pd.DataFrame([
        {
            "system": name,
            **metrics(YVA, p)
        }
        for name, p in PROBS.items()
    ]).sort_values(
        "macro_f1",
        ascending=False
    )
)

print(RESULTS.to_string(index=False))

# =====================================================================
# STEP 302 — STATISTICAL SIGNIFICANCE
# =====================================================================

section("STEP 302 — PAIRED GROUP BOOTSTRAP")

REFERENCES = [
    CONTROL,
    LOSS_ONLY,
    "standard_seed42",
    "locked_banglabert",
    "historical_prototype_family",
    "historical_base_large_standard",
    "historical_csenet"
]

unique_groups, group_index = np.unique(
    GROUPS,
    return_inverse=True
)

NG = len(unique_groups)

def group_confusion(p):

    cm = np.zeros(
        (NG, 9),
        dtype=np.int64
    )

    np.add.at(
        cm,
        (
            group_index,
            3 * YVA + p.argmax(1)
        ),
        1
    )

    return cm

def batch_macro_f1(cm):

    cm = cm.reshape(-1, 3, 3)

    tp = np.diagonal(
        cm, axis1=1, axis2=2
    )

    denominator = (
        cm.sum(1) + cm.sum(2)
    )

    return np.divide(
        2 * tp,
        denominator,
        out=np.zeros_like(
            tp, dtype=float
        ),
        where=denominator > 0
    ).mean(1)

GCM = {
    name: group_confusion(PROBS[name])
    for name in [CANDIDATE] + REFERENCES
}

rng = np.random.default_rng(42)

BOOT = {
    name: []
    for name in REFERENCES
}

B = CONFIG["bootstrap_repetitions"]

for start in range(0, B, 128):

    weights = rng.multinomial(
        NG,
        np.full(NG, 1 / NG),
        size=min(128, B - start)
    )

    candidate_scores = batch_macro_f1(
        weights @ GCM[CANDIDATE]
    )

    for name in REFERENCES:

        reference_scores = batch_macro_f1(
            weights @ GCM[name]
        )

        BOOT[name].append(
            candidate_scores - reference_scores
        )

STAT_ROWS = []

candidate_pred = (
    PROBS[CANDIDATE].argmax(1)
)

for name in REFERENCES:

    distribution = np.concatenate(
        BOOT[name]
    )

    BOOT[name] = distribution

    reference_pred = PROBS[name].argmax(1)

    gained = int(
        (
            (candidate_pred == YVA)
            & (reference_pred != YVA)
        ).sum()
    )

    lost = int(
        (
            (candidate_pred != YVA)
            & (reference_pred == YVA)
        ).sum()
    )

    pvalue = (
        binomtest(
            gained,
            gained + lost,
            p=.5
        ).pvalue
        if gained + lost
        else 1.0
    )

    STAT_ROWS.append({
        "candidate": CANDIDATE,
        "reference": name,
        "delta_macro_f1":
            metrics(
                YVA, PROBS[CANDIDATE]
            )["macro_f1"]
            - metrics(
                YVA, PROBS[name]
            )["macro_f1"],
        "ci_low": np.quantile(
            distribution, .025
        ),
        "ci_high": np.quantile(
            distribution, .975
        ),
        "gained": gained,
        "lost": lost,
        "mcnemar_p": pvalue
    })

STAT = pd.DataFrame(STAT_ROWS)

pvalues = STAT.mcnemar_p.to_numpy()

order = np.argsort(pvalues)

adjusted = np.empty_like(pvalues)

running = 0.0

for rank, index in enumerate(order):

    running = max(
        running,
        min(
            1.0,
            pvalues[index]
            * (len(pvalues) - rank)
        )
    )

    adjusted[index] = running

STAT["mcnemar_holm_p"] = adjusted

save_table(
    "15_05_paired_statistics",
    STAT
)

np.savez_compressed(
    PRED / "stage15_bootstrap.npz",
    **BOOT
)

print(STAT.to_string(index=False))

# =====================================================================
# STEP 303 — CLASSWISE AND LINGUISTIC ANALYSIS
# =====================================================================

section("STEP 303 — ERROR AND SUBGROUP ANALYSIS")

NEGATION = {
    "না", "নয়", "নয়",
    "নেই", "নাই", "নাহ",
    "কখনোই", "নাকো"
}

CONTRAST = {
    "কিন্তু", "তবে", "যদিও",
    "অথচ", "তবুও", "বরং"
}

def unicode_words(text):

    # Preserve Bengali combining marks.

    chars = []

    for char in text:

        category = unicodedata.category(char)

        if category.startswith(("L", "M")):
            chars.append(char)
        else:
            chars.append(" ")

    return set(
        "".join(chars).split()
    )

VAL_WORDS = [
    unicode_words(t)
    for t in VAL.text_norm
]

negation_mask = np.asarray([
    bool(words & NEGATION)
    for words in VAL_WORDS
])

contrast_mask = np.asarray([
    bool(words & CONTRAST)
    for words in VAL_WORDS
])

long_threshold = float(
    TRAIN.word_count.quantile(.75)
)

long_mask = (
    VAL.word_count.to_numpy()
    > long_threshold
)

SUBGROUPS = {
    "all": np.ones(len(VAL), dtype=bool),
    "negation": negation_mask,
    "no_negation": ~negation_mask,
    "contrast": contrast_mask,
    "no_contrast": ~contrast_mask,
    "long": long_mask,
    "shorter": ~long_mask
}

FOCUS = [
    "locked_banglabert",
    "historical_prototype_family",
    CONTROL,
    LOSS_ONLY,
    CANDIDATE
]

CLASS_ROWS = []
ERROR_ROWS = []
SUBGROUP_ROWS = []

for name in FOCUS:

    p = PROBS[name]

    pred = p.argmax(1)

    cm = confusion_matrix(
        YVA, pred,
        labels=[0, 1, 2]
    )

    class_f1 = f1_score(
        YVA, pred,
        labels=[0, 1, 2],
        average=None,
        zero_division=0
    )

    for c in range(3):

        CLASS_ROWS.append({
            "system": name,
            "class": LABELS[c],
            "support": int(cm[c].sum()),
            "f1": class_f1[c],
            "precision":
                cm[c, c]
                / max(cm[:, c].sum(), 1),
            "recall":
                cm[c, c]
                / max(cm[c].sum(), 1)
        })

    false_neutral = int(
        ((YVA != 1) & (pred == 1)).sum()
    )

    missed_neutral = int(
        ((YVA == 1) & (pred != 1)).sum()
    )

    reversal = int(
        (
            ((YVA == 0) & (pred == 2))
            | ((YVA == 2) & (pred == 0))
        ).sum()
    )

    errors = int((pred != YVA).sum())

    require(
        false_neutral + missed_neutral
        + reversal == errors,
        "Error decomposition mismatch."
    )

    ERROR_ROWS.append({
        "system": name,
        "errors": errors,
        "false_neutral": false_neutral,
        "missed_neutral": missed_neutral,
        "polarity_reversal": reversal,
        "neutral_error_fraction":
            (false_neutral + missed_neutral)
            / max(errors, 1)
    })

    for subgroup, mask in SUBGROUPS.items():

        if mask.sum() == 0:
            continue

        SUBGROUP_ROWS.append({
            "system": name,
            "subgroup": subgroup,
            "samples": int(mask.sum()),
            **metrics(
                YVA[mask],
                p[mask]
            )
        })

CLASS_DF = save_table(
    "15_06_classwise_results",
    CLASS_ROWS
)

ERROR_DF = save_table(
    "15_07_error_decomposition",
    ERROR_ROWS
)

SUBGROUP_DF = save_table(
    "15_08_subgroup_results",
    SUBGROUP_ROWS
)

print(CLASS_DF.to_string(index=False))

print(ERROR_DF.to_string(index=False))

# =====================================================================
# STEP 304 — PUBLICATION-QUALITY FIGURES
# =====================================================================

section("STEP 304 — PUBLICATION FIGURES")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "svg.fonttype": "none"
})

FIGURE_RECORDS = []

def save_figure(fig, name, caption):

    fig.tight_layout()

    for fmt in ["png", "pdf", "svg"]:

        path = (
            FIGURES / fmt
            / f"{name}.{fmt}"
        )

        fig.savefig(
            path,
            dpi=600 if fmt == "png" else None,
            bbox_inches="tight",
            facecolor="white"
        )

        FIGURE_RECORDS.append({
            "figure": name,
            "format": fmt,
            "path": str(
                path.relative_to(ROOT)
            ),
            "sha256": sha256(path),
            "caption": caption
        })

    plt.show()
    plt.close(fig)

# Figure 1 — Training supervision distribution

fig, ax = plt.subplots(figsize=(7, 4.5))

for c in range(3):

    ax.hist(
        RELIABILITY[YTR == c],
        bins=25,
        density=True,
        histtype="step",
        linewidth=1.8,
        label=LABELS[c]
    )

ax.set_xlabel(
    "OOF probability assigned to observed label"
)

ax.set_ylabel("Density")
ax.legend(frameon=False)

save_figure(
    fig,
    "15_01_training_label_support",
    "Out-of-fold support for observed "
    "training labels by sentiment class."
)

# Figure 2 — Supervision softening

fig, ax = plt.subplots(figsize=(7, 4.5))

ax.hist(
    SOFTEN,
    bins=30,
    color="#6488B5"
)

ax.set_xlabel("Target softening coefficient")
ax.set_ylabel("Training samples")

save_figure(
    fig,
    "15_02_target_softening",
    "Distribution of conservative "
    "training-target softening."
)

# Figure 3 — Sample weights

fig, ax = plt.subplots(figsize=(7, 4.5))

ax.boxplot(
    [
        SAMPLE_WEIGHTS[YTR == c]
        for c in range(3)
    ],
    tick_labels=LABELS,
    showfliers=False
)

ax.set_ylabel("Class-normalized sample weight")

save_figure(
    fig,
    "15_03_training_weights",
    "Class-normalized training sample weights."
)

# Figure 4 — Controlled screening comparison

fig, ax = plt.subplots(figsize=(8, 4.5))

display_modes = [
    "Standard",
    "Matched control",
    "Noise-aware loss",
    "RAS-Net"
]

values = [
    screening[mode]
    for mode in SCREENING_MODES
]

ax.barh(
    display_modes,
    values,
    color=[
        "#8495AD",
        "#6488B5",
        "#D69A45",
        "#469A78"
    ]
)

ax.invert_yaxis()
ax.set_xlim(0, 1)
ax.set_xlabel("Validation macro-F1")

for i, value in enumerate(values):

    ax.text(
        value + .008,
        i,
        f"{value:.4f}",
        va="center"
    )

save_figure(
    fig,
    "15_04_screening_comparison",
    "Controlled architecture and loss "
    "comparison at training seed 42."
)

# Figure 5 — Training curves

fig, ax = plt.subplots(figsize=(8, 5))

for mode in SCREENING_MODES:

    history = pd.DataFrame(
        RUNS[
            f"{mode}_seed42"
        ]["history"]
    )

    ax.plot(
        history.epoch,
        history.macro_f1,
        marker="o",
        label=mode.replace("_", " ")
    )

ax.set_xlabel("Epoch")
ax.set_ylabel("Validation macro-F1")
ax.set_xticks(range(1, CONFIG["epochs"] + 1))
ax.legend(frameon=False)

save_figure(
    fig,
    "15_05_training_curves",
    "Validation performance during training."
)

# Figure 6 — Historical comparison

fig, ax = plt.subplots(figsize=(9, 5.5))

selected = RESULTS[
    RESULTS.system.isin(FOCUS)
].sort_values("macro_f1")

ax.barh(
    selected.system.str.replace("_", " "),
    selected.macro_f1,
    color="#6488B5"
)

ax.set_xlim(0, 1)
ax.set_xlabel("Validation macro-F1")

for i, value in enumerate(
    selected.macro_f1
):

    ax.text(
        value + .008,
        i,
        f"{value:.4f}",
        va="center"
    )

save_figure(
    fig,
    "15_06_historical_comparison",
    "Comparison with locked historical references."
)

# Figure 7 — Confidence intervals

fig, ax = plt.subplots(figsize=(9, 5.5))

for i, row in STAT.iterrows():

    ax.plot(
        [row.ci_low, row.ci_high],
        [i, i],
        color="#6488B5",
        linewidth=2
    )

    ax.scatter(
        row.delta_macro_f1,
        i,
        color="#263D55",
        zorder=3
    )

ax.axvline(
    0,
    linestyle="--",
    color="gray"
)

ax.set_yticks(
    range(len(STAT)),
    STAT.reference.str.replace("_", " ")
)

ax.invert_yaxis()

ax.set_xlabel(
    "Macro-F1 difference (95% group-bootstrap CI)"
)

save_figure(
    fig,
    "15_07_bootstrap_comparison",
    "Paired development effect sizes."
)

# Figure 8 — Classwise F1

fig, ax = plt.subplots(figsize=(10, 5))

x = np.arange(3)

width = .15

for i, name in enumerate(FOCUS):

    values = CLASS_DF[
        CLASS_DF.system == name
    ].set_index("class").loc[
        LABELS, "f1"
    ]

    ax.bar(
        x + (i - 2) * width,
        values,
        width,
        label=name.replace("_", " ")
    )

ax.set_xticks(x, LABELS)
ax.set_ylim(0, 1)
ax.set_ylabel("Class F1")

ax.legend(
    frameon=False,
    fontsize=8
)

save_figure(
    fig,
    "15_08_classwise_f1",
    "Sentiment class-specific performance."
)

# Figure 9 — Neutral-related error counts

fig, ax = plt.subplots(figsize=(10, 5))

sub = ERROR_DF.set_index(
    "system"
).loc[FOCUS]

bottom = np.zeros(len(FOCUS))

for column, label, color in [
    (
        "false_neutral",
        "False neutral",
        "#D69A45"
    ),
    (
        "missed_neutral",
        "Missed neutral",
        "#6488B5"
    ),
    (
        "polarity_reversal",
        "Polarity reversal",
        "#BB6666"
    )
]:

    values = sub[column].to_numpy()

    ax.bar(
        np.arange(len(FOCUS)),
        values,
        bottom=bottom,
        label=label,
        color=color
    )

    bottom += values

ax.set_xticks(
    np.arange(len(FOCUS)),
    [
        name.replace("_", " ")
        for name in FOCUS
    ],
    rotation=20,
    ha="right"
)

ax.set_ylabel("Number of errors")
ax.legend(frameon=False)

save_figure(
    fig,
    "15_09_error_decomposition",
    "Neutral-boundary and polarity errors."
)

# Figure 10 — Proposed model confusion matrix

cm = confusion_matrix(
    YVA,
    PROBS[CANDIDATE].argmax(1),
    labels=[0, 1, 2]
)

cm = cm / cm.sum(1, keepdims=True)

fig, ax = plt.subplots(figsize=(5.5, 4.8))

im = ax.imshow(
    cm,
    cmap="Blues",
    vmin=0,
    vmax=1
)

for i in range(3):

    for j in range(3):

        ax.text(
            j, i,
            f"{cm[i, j]:.1%}",
            ha="center",
            va="center",
            color=(
                "white"
                if cm[i, j] > .55
                else "black"
            )
        )

ax.set_xticks(range(3), LABELS)
ax.set_yticks(range(3), LABELS)
ax.set_xlabel("Predicted class")
ax.set_ylabel("True class")

fig.colorbar(im, ax=ax)

save_figure(
    fig,
    "15_10_confusion_matrix",
    "Row-normalized proposed model confusion matrix."
)

# Figure 11 — Linguistic subgroups

fig, ax = plt.subplots(figsize=(10, 5))

groups = [
    "negation",
    "no_negation",
    "contrast",
    "no_contrast",
    "long",
    "shorter"
]

x = np.arange(len(groups))

for i, name in enumerate([
    CONTROL, LOSS_ONLY, CANDIDATE
]):

    values = (
        SUBGROUP_DF[
            SUBGROUP_DF.system == name
        ].set_index("subgroup")
        .reindex(groups)
        .macro_f1
    )

    ax.bar(
        x + (i - 1) * .25,
        values,
        .25,
        label=name.replace("_", " ")
    )

ax.set_xticks(
    x,
    [
        group.replace("_", " ")
        for group in groups
    ],
    rotation=20,
    ha="right"
)

ax.set_ylim(0, 1)
ax.set_ylabel("Macro-F1")
ax.legend(frameon=False, fontsize=8)

save_figure(
    fig,
    "15_11_linguistic_subgroups",
    "Exploratory linguistic subgroup performance."
)

# Figure 12 — Reliability diagram

fig, ax = plt.subplots(figsize=(6, 5))

ax.plot(
    [0, 1],
    [0, 1],
    "--",
    color="gray"
)

for name in [
    CONTROL, LOSS_ONLY, CANDIDATE
]:

    p = PROBS[name]

    conf = p.max(1)

    correct = p.argmax(1) == YVA

    points = []

    edges = np.linspace(0, 1, 11)

    for lo, hi in zip(
        edges[:-1], edges[1:]
    ):

        mask = (
            (conf >= lo)
            & (
                conf <= hi
                if hi == 1
                else conf < hi
            )
        )

        if mask.any():

            points.append([
                conf[mask].mean(),
                correct[mask].mean()
            ])

    points = np.asarray(points)

    ax.plot(
        points[:, 0],
        points[:, 1],
        marker="o",
        label=name.replace("_", " ")
    )

ax.set_xlim(0, 1)
ax.set_ylim(0, 1)

ax.set_xlabel("Mean confidence")
ax.set_ylabel("Observed accuracy")
ax.legend(frameon=False, fontsize=8)

save_figure(
    fig,
    "15_12_reliability_diagram",
    "Development-set probability calibration."
)

save_table(
    "15_09_figure_manifest",
    FIGURE_RECORDS
)

# =====================================================================
# STEP 305 — FINAL DECISION AND PERMANENT BACKUP
# =====================================================================

section("STEP 305 — FINAL RESEARCH DECISION")

candidate_f1 = metrics(
    YVA,
    PROBS[CANDIDATE]
)["macro_f1"]

control_f1 = metrics(
    YVA,
    PROBS[CONTROL]
)["macro_f1"]

loss_f1 = metrics(
    YVA,
    PROBS[LOSS_ONLY]
)["macro_f1"]

historical_f1 = metrics(
    YVA,
    PROBS["historical_prototype_family"]
)["macro_f1"]

primary = STAT[
    STAT.reference == CONTROL
].iloc[0]

loss_comparison = STAT[
    STAT.reference == LOSS_ONLY
].iloc[0]

if (
    CONTINUE
    and primary.ci_low > 0
    and loss_comparison.ci_low > 0
    and candidate_f1 > historical_f1
):

    DECISION = (
        "PROMISING DEVELOPMENT CANDIDATE — "
        "INDEPENDENT CONFIRMATION REQUIRED"
    )

elif CONTINUE:

    DECISION = (
        "SCREENING PASSED — "
        "CONFIRMATORY DEVELOPMENT ADVANTAGE "
        "NOT ESTABLISHED"
    )

else:

    DECISION = (
        "SCREENING THRESHOLD NOT MET — "
        "STOP ARCHITECTURE SEARCH"
    )

SUMMARY = {
    "stage": 15,
    "working_model_name": "RAS-Net",
    "backbone": BACKBONE,
    "completed_runs": len(RUNS),
    "training_samples": len(TRAIN),
    "validation_samples": len(VAL),
    "candidate": CANDIDATE,
    "candidate_macro_f1": candidate_f1,
    "matched_control_macro_f1": control_f1,
    "noise_aware_loss_macro_f1": loss_f1,
    "historical_best_macro_f1": historical_f1,
    "delta_vs_control":
        candidate_f1 - control_f1,
    "delta_vs_loss_only":
        candidate_f1 - loss_f1,
    "delta_vs_historical":
        candidate_f1 - historical_f1,
    "primary_ci": [
        float(primary.ci_low),
        float(primary.ci_high)
    ],
    "screening": SCREENING_REPORT,
    "decision": DECISION,
    "architectural_novelty_verified": False,
    "independent_superiority_established": False,
    "human_verified_label_noise": False,
    "internal_test_access": False,
    "external_data_access": False,
    "new_figures": len({
        r["figure"]
        for r in FIGURE_RECORDS
    }),
    "new_figure_files": len(FIGURE_RECORDS),
    "limitations": [
        "Repeatedly examined development cohort.",
        "OOF disagreement is a reliability proxy, "
        "not confirmed label noise.",
        "Historical training recipes differ.",
        "Screening is based on one seed unless "
        "the confirmation threshold is reached.",
        "The full model combines reliability "
        "supervision and a changed gate direction.",
        "McNemar tests paired correctness, "
        "not macro-F1.",
        "Novelty and independent evaluation "
        "remain unverified."
    ]
}

save_json(
    AUDIT / "stage15_summary.json",
    SUMMARY
)

np.savez_compressed(
    PRED / "stage15_aligned_predictions.npz",
    sample_id=IDS,
    labels=YVA,
    group_id=GROUPS,
    model_names=np.asarray(
        list(PROBS),
        dtype=str
    ),
    probabilities=np.stack(
        list(PROBS.values())
    )
)

save_table(
    "15_10_model_inventory",
    [
        {
            "system": name,
            "mode": record["mode"],
            "seed": record["seed"],
            "parameters":
                record["total_parameters"],
            "best_epoch":
                record["best_epoch"],
            "best_epoch_f1":
                record["best_epoch_macro_f1"],
            "reloaded_checkpoint_f1":
                record["metrics"]["macro_f1"],
            "checkpoint_sha256":
                record["checkpoint_sha256"],
            "runtime_minutes":
                record["runtime_minutes"]
        }
        for name, record in RUNS.items()
    ]
)

for path in [
    PRED / "stage15_aligned_predictions.npz",
    PRED / "stage15_bootstrap.npz",
    AUDIT / "stage15_summary.json"
]:

    upload(path)

ARCHIVE = WORK / "sentiment_stage15_private.zip"

with zipfile.ZipFile(
    ARCHIVE,
    "w",
    compression=zipfile.ZIP_DEFLATED
) as z:

    for folder in [
        TABLES, AUDIT, FIGURES, PRED
    ]:

        for path in folder.rglob("*"):

            if path.is_file():

                z.write(
                    path,
                    path.relative_to(ROOT)
                )

    z.write(
        SOURCE,
        SOURCE.name
    )

with zipfile.ZipFile(ARCHIVE) as z:

    require(
        z.testzip() is None,
        "Archive integrity failure."
    )

upload(ARCHIVE)

# Verify all completed-run assets,
# including those recovered after a restart.

ALL_REMOTE = assets(NEW_TAG)

for name, record in RUNS.items():

    for field in [
        "checkpoint_sha256",
        "prediction_sha256"
    ]:

        require(
            any(
                a.get("digest")
                == "sha256:" + record[field]
                for a in ALL_REMOTE
            ),
            f"Remote asset missing: {name}"
        )

save_json(
    AUDIT / "stage15_remote_manifest.json",
    [
        {
            "name": a["name"],
            "asset_id": a["id"],
            "size_bytes": a["size"],
            "digest": a.get("digest")
        }
        for a in ALL_REMOTE
    ]
)

upload(
    AUDIT / "stage15_remote_manifest.json"
)

# Public research repository backup.
# No raw texts or per-sample predictions.

REPO = WORK / "sentiment_stage15_github"

AUTH = base64.b64encode(
    f"x-access-token:{TOKEN}".encode()
).decode()

ENV = os.environ.copy()

ENV.update({
    "GIT_TERMINAL_PROMPT": "0",
    "GIT_CONFIG_COUNT": "1",
    "GIT_CONFIG_KEY_0":
        "http.https://github.com/.extraheader",
    "GIT_CONFIG_VALUE_0":
        f"AUTHORIZATION: basic {AUTH}"
})

def git(*args, cwd=None):

    result = subprocess.run(
        ["git", *args],
        cwd=cwd,
        env=ENV,
        capture_output=True,
        text=True
    )

    if result.returncode != 0:

        message = (
            result.stdout + result.stderr
        ).replace(
            TOKEN, "[REDACTED]"
        ).replace(
            AUTH, "[REDACTED]"
        )

        raise RuntimeError(message[:2000])

    return result.stdout.strip()

if not REPO.exists():

    git(
        "clone",
        "--branch", BRANCH,
        "--single-branch",
        f"https://github.com/{OWNER}/"
        f"{PUBLIC_REPO}.git",
        str(REPO)
    )

else:

    require(
        git(
            "branch", "--show-current",
            cwd=REPO
        ) == BRANCH,
        "Unexpected research branch."
    )

    git(
        "pull", "--ff-only",
        cwd=REPO
    )

git(
    "merge-base", "--is-ancestor",
    PREVIOUS_COMMIT,
    "HEAD",
    cwd=REPO
)

git(
    "config", "user.name",
    "Research Backup",
    cwd=REPO
)

git(
    "config", "user.email",
    "research-backup@users.noreply.github.com",
    cwd=REPO
)

BACKUP = REPO / "research_stage15"

BACKUP.mkdir(exist_ok=True)

for folder in [
    TABLES, AUDIT, FIGURES
]:

    shutil.copytree(
        folder,
        BACKUP / folder.name,
        dirs_exist_ok=True
    )

shutil.copy2(
    SOURCE,
    BACKUP / SOURCE.name
)

git(
    "add",
    "research_stage15",
    cwd=REPO
)

if git(
    "status",
    "--porcelain",
    "--",
    "research_stage15",
    cwd=REPO
):

    git(
        "commit",
        "-m",
        "Stage 15: reliability-aware sentiment "
        "learning and controlled evaluation",
        cwd=REPO
    )

git(
    "push",
    "origin",
    f"HEAD:{BRANCH}",
    cwd=REPO
)

LOCAL = git(
    "rev-parse",
    "HEAD",
    cwd=REPO
)

REMOTE = git(
    "ls-remote",
    "origin",
    f"refs/heads/{BRANCH}",
    cwd=REPO
).split()[0]

require(
    LOCAL == REMOTE,
    "GitHub synchronization failure."
)

for record in FIGURE_RECORDS:

    path = BACKUP / record["path"]

    require(
        path.exists()
        and sha256(path) == record["sha256"],
        "Figure backup mismatch."
    )

tracked = git(
    "ls-files",
    cwd=REPO
).splitlines()

IMAGE_INVENTORY = {
    fmt: sum(
        path.lower().endswith("." + fmt)
        for path in tracked
    )
    for fmt in ["png", "pdf", "svg"]
}

SUMMARY.update({
    "github_synchronized": True,
    "final_public_commit": LOCAL,
    "private_release": RELEASE["html_url"],
    "private_assets": len(assets(NEW_TAG)),
    "github_image_inventory": IMAGE_INVENTORY,
    "manual_saving_required": False,
    "google_drive_used": False,
    "runtime_minutes":
        (time.time() - START) / 60
})

# =====================================================================
# FINAL STAGE 15 REPORT
# =====================================================================

section("FINAL STAGE 15 RESEARCH REPORT")

print("\nSCREENING RESULTS")

print(json.dumps(
    SCREENING_REPORT,
    indent=2
))

print("\nALL MODEL RESULTS")

print(
    RESULTS.to_string(index=False)
)

print("\nSTATISTICAL COMPARISONS")

print(
    STAT.to_string(index=False)
)

print("\nCLASSWISE RESULTS")

print(
    CLASS_DF.to_string(index=False)
)

print("\nERROR DECOMPOSITION")

print(
    ERROR_DF.to_string(index=False)
)

print("\nFINAL SUMMARY")

print(json.dumps(
    SUMMARY,
    indent=2
))

print("\nDecision:", DECISION)
print("Final commit:", LOCAL)
print("Private release:", RELEASE["html_url"])
print("GitHub images:", IMAGE_INVENTORY)
print("GitHub synchronized: True")
print("Manual saving required: NO")
print("Google Drive used: NO")

section("STAGE 15 COMPLETE")