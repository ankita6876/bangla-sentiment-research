# ================================================================
# STAGE 13 — CONTEXTUAL SENTIMENT EVIDENCE NETWORK
# STEPS 267–280
#
# End-to-end GPU training
# Fresh pretrained BanglaBERT
# Capacity-matched controls
# Contextual evidence extraction
# Neutrality assessment
# Class-prior robustness
# Multi-seed confirmation
# Automatic GitHub checkpoint backup
#
# NO Google Drive
# NO external-label tuning
# NO internal test evaluation
# ================================================================

import os
import re
import io
import gc
import json
import time
import math
import copy
import random
import shutil
import hashlib
import zipfile
import getpass
import base64
import subprocess
import unicodedata
import importlib.util
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"] = "false"

import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import Dataset, DataLoader

from scipy.special import softmax
from scipy.stats import binomtest

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    log_loss
)

from transformers import (
    AutoModel,
    AutoTokenizer,
    get_linear_schedule_with_warmup
)

START13 = time.time()

# ================================================================
# STEP 267 — CONFIGURATION AND GPU VERIFICATION
# ================================================================

def section13(title):

    print("\n" + "=" * 90)
    print(title)
    print("=" * 90)

section13("STEP 267 — GPU AND EXPERIMENT CONFIGURATION")

assert torch.cuda.is_available(), (
    "Enable a GPU accelerator in Kaggle before running."
)

DEVICE13 = torch.device("cuda")

print("PyTorch:", torch.__version__)
print("GPU:", torch.cuda.get_device_name(0))

print(
    "GPU memory:",
    round(
        torch.cuda.get_device_properties(0)
        .total_memory / 1024**3, 2
    ),
    "GiB"
)

OWNER13 = "ankita6876"
PUBLIC13 = "bangla-sentiment-research"
PRIVATE13 = "bangla-sentiment-research-artifacts"

BRANCH13 = "research/reconstruction-20261127-080232"

PREVIOUS13 = (
    "01fc8b6c75e4d2610a460c70fd3234e532b6d5ef"
)

TAG13 = "stage13-csenet-training-v1"

BACKBONE13 = "csebuetnlp/banglabert"

RAW_SHA13 = (
    "4580950af06bbfbe5bd79e20957b63a2ed"
    "122af2a6a3e685b10576d3f70241c5"
)

WORK13 = Path("/kaggle/working")
INPUT13 = Path("/kaggle/input")

ROOT13 = WORK13 / "sentiment_research_stage13"

REC13 = ROOT13 / "recovered"
TABLE13 = ROOT13 / "tables"
AUDIT13 = ROOT13 / "audit"
FIG13 = ROOT13 / "figures"
MODEL13 = ROOT13 / "checkpoints"
PRED13 = ROOT13 / "private_predictions"

for p in [
    ROOT13, REC13, TABLE13, AUDIT13,
    FIG13, MODEL13, PRED13
]:

    p.mkdir(parents=True, exist_ok=True)

for fmt in ["png", "pdf", "svg"]:

    (FIG13 / fmt).mkdir(exist_ok=True)

LABELS13 = ["Negative", "Neutral", "Positive"]

LABEL_MAP13 = dict(
    zip(LABELS13, range(3))
)

CONFIG13 = {
    "backbone": BACKBONE13,
    "max_length": 96,
    "epochs": 4,
    "patience": 2,
    "micro_batch_size": 16,
    "gradient_accumulation": 2,
    "evaluation_batch_size": 64,
    "encoder_lr": 2e-5,
    "head_lr": 1e-4,
    "weight_decay": .01,
    "warmup_fraction": .10,
    "gradient_clip": 1.0,
    "hidden_dim": 128,
    "dropout": .15,
    "auxiliary_weight": .15,
    "prior_weight": .25,
    "prior_tau": 1.0,
    "bootstrap_replicates": 5000,
    "selection_metric": "validation_macro_f1",
    "training_dataset": "BECS_seed42_train",
    "validation_dataset": "BECS_seed42_val"
}

# Four seed-42 screening configurations,
# followed by two additional seeds for
# the complete model and matched control.

PLAN13 = [
    ("standard", 42),
    ("matched_control", 42),
    ("evidence_only", 42),
    ("full", 42),
    ("matched_control", 123),
    ("full", 123),
    ("matched_control", 2026),
    ("full", 2026)
]

CONFIG13["training_plan"] = PLAN13

MAXLEN13 = CONFIG13["max_length"]
DIM13 = CONFIG13["hidden_dim"]
DROP13 = CONFIG13["dropout"]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "figure.dpi": 130
})

def sha13(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):

            h.update(block)

    return h.hexdigest()

def json13(path, obj):

    path.write_text(
        json.dumps(
            obj,
            indent=2,
            ensure_ascii=False,
            default=str
        ),
        encoding="utf-8"
    )

def config_hash13(obj):

    return hashlib.sha256(
        json.dumps(
            obj,
            sort_keys=True,
            default=str
        ).encode()
    ).hexdigest()

def table13(name, rows):

    df = (
        rows.copy()
        if isinstance(rows, pd.DataFrame)
        else pd.DataFrame(rows)
    )

    df.to_csv(
        TABLE13 / f"{name}.csv",
        index=False
    )

    (TABLE13 / f"{name}.tex").write_text(
        df.to_latex(
            index=False,
            escape=True,
            float_format="%.4f"
        ),
        encoding="utf-8"
    )

    return df

def seed13(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def clean_gpu13():

    gc.collect()
    torch.cuda.empty_cache()

print(json.dumps(CONFIG13, indent=2))

# ================================================================
# STEP 268 — VERIFIED GITHUB CONNECTION
# ================================================================

section13("STEP 268 — VERIFIED GITHUB CONNECTION")

TOKEN13 = getpass.getpass(
    "Enter your working GitHub token: "
).strip()

SESSION13 = requests.Session()

SESSION13.headers.update({
    "Authorization": f"Bearer {TOKEN13}",
    "Accept": "application/vnd.github+json",
    "X-GitHub-Api-Version": "2022-11-28"
})

API13 = "https://api.github.com"

PUBAPI13 = (
    f"{API13}/repos/{OWNER13}/{PUBLIC13}"
)

PRIVAPI13 = (
    f"{API13}/repos/{OWNER13}/{PRIVATE13}"
)

def api13(method, url, **kwargs):

    response = SESSION13.request(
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

api13("GET", f"{API13}/user")

assert api13(
    "GET", PRIVAPI13
).json()["private"]

api13(
    "GET",
    f"{PUBAPI13}/commits/{PREVIOUS13}"
)

print("Authentication: PASS")
print("Private artifact vault: VERIFIED")
print("Previous research commit: VERIFIED")

def release_assets13(tag):

    release = api13(
        "GET",
        f"{PRIVAPI13}/releases/tags/{tag}"
    ).json()

    result = []
    page = 1

    while True:

        batch = api13(
            "GET",
            f"{PRIVAPI13}/releases/"
            f"{release['id']}/assets",
            params={
                "per_page": 100,
                "page": page
            }
        ).json()

        result.extend(batch)

        if len(batch) < 100:
            break

        page += 1

    return result

def find13(tag, prefix, suffix):

    matches = [
        a for a in release_assets13(tag)
        if a["name"].startswith(prefix)
        and a["name"].endswith(suffix)
    ]

    assert len(matches) == 1, (
        tag, prefix,
        [a["name"] for a in matches]
    )

    return matches[0]

def download13(asset, destination=None):

    path = (
        Path(destination)
        if destination is not None
        else REC13 / asset["name"]
    )

    path.parent.mkdir(
        parents=True, exist_ok=True
    )

    digest = asset.get("digest", "")

    assert digest.startswith("sha256:")

    expected = digest.split(":", 1)[1]

    if (
        path.exists()
        and path.stat().st_size == asset["size"]
        and sha13(path) == expected
    ):

        print("Cached and verified:", path.name)
        return path

    response = SESSION13.get(
        asset["url"],
        headers={
            "Accept": "application/octet-stream"
        },
        stream=True,
        timeout=300
    )

    response.raise_for_status()

    temp = path.with_suffix(
        path.suffix + ".part"
    )

    with open(temp, "wb") as f:

        for chunk in response.iter_content(
            chunk_size=1024 * 1024
        ):

            if chunk:
                f.write(chunk)

    assert temp.stat().st_size == asset["size"]
    assert sha13(temp) == expected

    temp.replace(path)

    print("Recovered and verified:", path.name)

    return path

release_response13 = SESSION13.get(
    f"{PRIVAPI13}/releases/tags/{TAG13}",
    timeout=60
)

if release_response13.status_code == 404:

    RELEASE13 = api13(
        "POST",
        f"{PRIVAPI13}/releases",
        json={
            "tag_name": TAG13,
            "name": "Stage 13 CSE-Net Training",
            "body": (
                "End-to-end training checkpoints, "
                "validation predictions, ablations, "
                "source code and research artifacts."
            ),
            "draft": False,
            "prerelease": False
        }
    ).json()

else:

    release_response13.raise_for_status()
    RELEASE13 = release_response13.json()

REMOTE13 = {}

def upload13(path):

    path = Path(path)

    digest = sha13(path)

    name = (
        f"{path.stem}_{digest[:12]}"
        f"{path.suffix}"
    )

    existing = [
        a for a in release_assets13(TAG13)
        if a["name"] == name
    ]

    if existing:

        asset = existing[0]

    else:

        upload_url = RELEASE13[
            "upload_url"
        ].split("{")[0]

        with open(path, "rb") as f:

            response = SESSION13.post(
                upload_url,
                params={"name": name},
                headers={
                    "Content-Type":
                        "application/octet-stream"
                },
                data=f,
                timeout=900
            )

        response.raise_for_status()
        asset = response.json()

    remote = api13(
        "GET",
        f"{PRIVAPI13}/releases/assets/"
        f"{asset['id']}"
    ).json()

    assert remote["size"] == path.stat().st_size

    assert (
        remote.get("digest")
        == f"sha256:{digest}"
    )

    record = {
        "name": name,
        "asset_id": remote["id"],
        "sha256": digest,
        "size_bytes": path.stat().st_size,
        "verified": True
    }

    REMOTE13[name] = record

    print("Remote verified:", name)

    return record

REPO13 = WORK13 / "sentiment_stage13_github"

AUTH13 = base64.b64encode(
    f"x-access-token:{TOKEN13}".encode()
).decode()

GITENV13 = os.environ.copy()

GITENV13.update({
    "GIT_TERMINAL_PROMPT": "0",
    "GIT_CONFIG_COUNT": "1",
    "GIT_CONFIG_KEY_0":
        "http.https://github.com/.extraheader",
    "GIT_CONFIG_VALUE_0":
        f"AUTHORIZATION: basic {AUTH13}"
})

def git13(*args, cwd=None):

    result = subprocess.run(
        ["git", *args],
        cwd=cwd,
        env=GITENV13,
        capture_output=True,
        text=True
    )

    if result.returncode != 0:

        message = (
            result.stdout + result.stderr
        ).replace(
            TOKEN13, "[REDACTED]"
        ).replace(
            AUTH13, "[REDACTED]"
        )

        raise RuntimeError(message[:2000])

    return result.stdout.strip()

if not REPO13.exists():

    git13(
        "clone",
        "--branch", BRANCH13,
        "--single-branch",
        f"https://github.com/{OWNER13}/"
        f"{PUBLIC13}.git",
        str(REPO13)
    )

else:

    assert git13(
        "branch", "--show-current",
        cwd=REPO13
    ) == BRANCH13

    git13(
        "pull", "--ff-only",
        cwd=REPO13
    )

git13(
    "merge-base", "--is-ancestor",
    PREVIOUS13, "HEAD",
    cwd=REPO13
)

git13(
    "config", "user.name",
    "Research Backup",
    cwd=REPO13
)

git13(
    "config", "user.email",
    "research-backup@users.noreply.github.com",
    cwd=REPO13
)

BACKUP13 = REPO13 / "research_stage13"

BACKUP13.mkdir(exist_ok=True)

def push13(message):

    for folder in [
        TABLE13, AUDIT13, FIG13
    ]:

        shutil.copytree(
            folder,
            BACKUP13 / folder.name,
            dirs_exist_ok=True
        )

    for name in [
        "stage13_complete.py",
        "stage13_config.json"
    ]:

        source = ROOT13 / name

        if source.exists():

            shutil.copy2(
                source,
                BACKUP13 / name
            )

    git13(
        "add",
        "research_stage13",
        cwd=REPO13
    )

    if git13(
        "status", "--porcelain",
        "--", "research_stage13",
        cwd=REPO13
    ):

        git13(
            "commit", "-m", message,
            cwd=REPO13
        )

    git13(
        "push", "origin",
        f"HEAD:{BRANCH13}",
        cwd=REPO13
    )

    local = git13(
        "rev-parse", "HEAD",
        cwd=REPO13
    )

    remote = git13(
        "ls-remote", "origin",
        f"refs/heads/{BRANCH13}",
        cwd=REPO13
    ).split()[0]

    assert local == remote

    print("GitHub synchronized:", local)

    return local

# ================================================================
# STEP 269 — EXACT TRAINING DATA RECOVERY
# ================================================================

section13("STEP 269 — LOCKED TRAINING DATA RECOVERY")

RAWPATH13 = None

for path in INPUT13.rglob("*.csv"):

    if "becs" not in str(path).lower():
        continue

    if sha13(path) == RAW_SHA13:

        RAWPATH13 = path
        break

assert RAWPATH13 is not None, (
    "Original BECS dataset not attached."
)

RAW13 = pd.read_csv(RAWPATH13)

assert len(RAW13) == 15584

def normalize13(text):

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

RAW13["text_norm"] = RAW13.Bangla.map(
    normalize13
)

RAW13["sample_id"] = RAW13.text_norm.map(
    lambda s: hashlib.sha256(
        s.encode("utf-8")
    ).hexdigest()
)

RAW13["Label"] = (
    RAW13.Label.astype(str)
    .str.strip().str.title()
)

PACKAGE13 = download13(
    find13(
        "stage6b-locked-baselines-v1",
        "stage6b_reproducibility_package",
        ".zip"
    )
)

def zipmember13(path, suffix):

    with zipfile.ZipFile(path) as z:

        matches = [
            n for n in z.namelist()
            if n.endswith(suffix)
        ]

        assert len(matches) == 1, matches

        return z.read(matches[0])

if importlib.util.find_spec(
    "normalizer"
) is None:

    subprocess.check_call([
        "python", "-m", "pip", "install", "-q",
        "git+https://github.com/csebuetnlp/normalizer"
    ])

from normalizer import normalize as bn_normalize13

def recover13(split):

    membership = pd.read_csv(
        io.BytesIO(
            zipmember13(
                PACKAGE13,
                f"seed42_{split}.csv"
            )
        ),
        dtype={
            "sample_id": str,
            "group_id": str
        }
    ).sort_values(
        "partition_order"
    ).reset_index(drop=True)

    frame = RAW13.iloc[
        membership.raw_row_id.astype(int)
    ].copy().reset_index(drop=True)

    assert (
        frame.sample_id.tolist()
        == membership.sample_id.tolist()
    )

    assert (
        frame.Label.tolist()
        == membership.Label.tolist()
    )

    frame["group_id"] = membership.group_id

    frame["label_id"] = frame.Label.map(
        LABEL_MAP13
    )

    frame["model_text"] = frame.text_norm.map(
        bn_normalize13
    )

    frame["word_count"] = (
        frame.text_norm.str.split().str.len()
    )

    return frame

TRAIN13 = recover13("train")
VAL13 = recover13("val")

assert len(TRAIN13) == 9204
assert len(VAL13) == 1840

for key in [
    "sample_id", "group_id", "model_text"
]:

    assert not (
        set(TRAIN13[key])
        & set(VAL13[key])
    ), f"Partition overlap: {key}"

YTR13 = TRAIN13.label_id.to_numpy(
    dtype=np.int64
)

YVA13 = VAL13.label_id.to_numpy(
    dtype=np.int64
)

IDS13 = VAL13.sample_id.to_numpy(dtype=str)

GROUP13 = VAL13.group_id.to_numpy(dtype=str)

PRIOR13 = (
    np.bincount(YTR13, minlength=3)
    / len(YTR13)
)

print("Training samples:", len(TRAIN13))
print("Validation samples:", len(VAL13))
print("Training prior:", PRIOR13)
print("Partition integrity: PASS")

# No test or external data loaded.

TOKENIZER13 = AutoTokenizer.from_pretrained(
    BACKBONE13
)

# Pin the downloaded Hugging Face revision
# when the tokenizer exposes its commit hash.

HF_REV13 = TOKENIZER13.init_kwargs.get(
    "_commit_hash"
)

if not HF_REV13:

    from huggingface_hub import HfApi

    HF_REV13 = HfApi().model_info(
        BACKBONE13
    ).sha

assert HF_REV13

TOKENIZER13 = AutoTokenizer.from_pretrained(
    BACKBONE13,
    revision=HF_REV13
)

CONFIG13["hf_revision"] = HF_REV13

CONFIG13["training_prior"] = (
    PRIOR13.tolist()
)

class Dataset13(Dataset):

    def __init__(self, frame):

        encoded = TOKENIZER13(
            frame.model_text.tolist(),
            max_length=MAXLEN13,
            padding="max_length",
            truncation=True,
            return_special_tokens_mask=True,
            return_tensors="pt"
        )

        self.ids = encoded["input_ids"]

        self.mask = encoded["attention_mask"]

        self.valid = (
            self.mask.bool()
            & ~encoded[
                "special_tokens_mask"
            ].bool()
        )

        self.labels = torch.tensor(
            frame.label_id.to_numpy(),
            dtype=torch.long
        )

        # Fallback for empty token sequences.

        empty = ~self.valid.any(dim=1)

        self.valid[empty, 0] = True

    def __len__(self):

        return len(self.labels)

    def __getitem__(self, i):

        return {
            "input_ids": self.ids[i],
            "attention_mask": self.mask[i],
            "valid": self.valid[i],
            "labels": self.labels[i]
        }

TRAINSET13 = Dataset13(TRAIN13)
VALSET13 = Dataset13(VAL13)

TOKEN_AUDIT13 = []

for name, frame in [
    ("train", TRAIN13),
    ("validation", VAL13)
]:

    lengths = TOKENIZER13(
        frame.model_text.tolist(),
        truncation=False,
        padding=False,
        return_length=True
    )["length"]

    lengths = np.asarray(lengths)

    TOKEN_AUDIT13.append({
        "partition": name,
        "samples": len(frame),
        "mean_tokens": lengths.mean(),
        "p95_tokens": np.quantile(
            lengths, .95
        ),
        "truncation_fraction":
            (lengths > MAXLEN13).mean()
    })

table13(
    "13_01_tokenization_audit",
    TOKEN_AUDIT13
)

# ================================================================
# STEP 270 — ARCHITECTURE IMPLEMENTATION
# ================================================================

section13("STEP 270 — CSE-NET ARCHITECTURE")

class CSENet13(nn.Module):

    def __init__(self, mode):

        super().__init__()

        assert mode in {
            "standard",
            "matched_control",
            "evidence_only",
            "full"
        }

        self.mode = mode

        self.encoder = AutoModel.from_pretrained(
            BACKBONE13,
            revision=HF_REV13
        )

        h = self.encoder.config.hidden_size
        d = DIM13

        self.global_projection = nn.Sequential(
            nn.Linear(2 * h, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Dropout(DROP13)
        )

        self.global_classifier = nn.Linear(
            d, 3
        )

        if mode != "standard":

            # Shared token-level contextual projection.

            self.token_projection = nn.Sequential(
                nn.Linear(h, d),
                nn.LayerNorm(d),
                nn.GELU()
            )

            # Two independent token evidence channels.

            self.evidence_attention = nn.Linear(
                d, 2
            )

            # Contextual composition across neighboring
            # token representations.

            self.context_conv = nn.Conv1d(
                d, d,
                kernel_size=3,
                padding=1
            )

            self.context_norm = nn.LayerNorm(d)

            self.evidence_head = nn.Sequential(
                nn.Linear(2 * d, d),
                nn.LayerNorm(d),
                nn.GELU(),
                nn.Dropout(DROP13),
                nn.Linear(d, 2)
            )

            self.neutral_head = nn.Sequential(
                nn.Linear(4 * d, d),
                nn.LayerNorm(d),
                nn.GELU(),
                nn.Dropout(DROP13),
                nn.Linear(d, 1)
            )

            self.fusion = nn.Sequential(
                nn.Linear(3 * d, d),
                nn.LayerNorm(d),
                nn.GELU(),
                nn.Dropout(DROP13),
                nn.Linear(d, 3)
            )

            self.generic_aux = nn.Linear(
                d, 3
            )

            # A small initial residual prevents
            # untrained evidence heads from dominating.

            nn.init.normal_(
                self.fusion[-1].weight,
                mean=0,
                std=.001
            )

            nn.init.zeros_(
                self.fusion[-1].bias
            )

    @staticmethod
    def masked_mean(x, mask):

        m = mask.unsqueeze(-1).to(
            x.dtype
        )

        return (
            (x * m).sum(dim=1)
            / m.sum(dim=1).clamp_min(1)
        )

    def forward(
        self,
        input_ids,
        attention_mask,
        valid
    ):

        hidden = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask
        ).last_hidden_state

        cls = hidden[:, 0]

        mean = self.masked_mean(
            hidden, valid
        )

        global_feature = (
            self.global_projection(
                torch.cat([cls, mean], dim=-1)
            )
        )

        global_logits = (
            self.global_classifier(
                global_feature
            )
        )

        if self.mode == "standard":

            return {
                "logits": global_logits,
                "global_logits": global_logits
            }

        token_features = (
            self.token_projection(hidden)
        )

        token_features = (
            token_features
            * valid.unsqueeze(-1).to(
                token_features.dtype
            )
        )

        contextual = self.context_conv(
            token_features.transpose(1, 2)
        ).transpose(1, 2)

        contextual = self.context_norm(
            token_features + F.gelu(contextual)
        )

        attention_scores = (
            self.evidence_attention(
                contextual
            )
        )

        attention_scores = (
            attention_scores.float()
            .masked_fill(
                ~valid.unsqueeze(-1),
                -1e4
            )
        )

        attention = torch.softmax(
            attention_scores,
            dim=1
        ).to(contextual.dtype)

        evidence = torch.einsum(
            "btk,btd->bkd",
            attention,
            contextual
        )

        e0 = evidence[:, 0]
        e1 = evidence[:, 1]

        evidence_logits = (
            self.evidence_head(
                torch.cat([e0, e1], dim=-1)
            )
        )

        neutral_input = torch.cat([
            global_feature,
            e0,
            e1,
            torch.abs(e0 - e1)
        ], dim=-1)

        neutral_logit = (
            self.neutral_head(
                neutral_input
            ).squeeze(-1)
        )

        residual = self.fusion(
            torch.cat([
                global_feature,
                e0,
                e1
            ], dim=-1)
        )

        generic_logits = self.generic_aux(
            global_feature
        )

        if self.mode == "matched_control":

            # Identical parameter inventory.
            # The evidence and neutral channels
            # are generic class-logit residuals,
            # not explicitly supervised semantic
            # evidence probabilities.

            generic_residual = torch.stack([
                evidence_logits[:, 0],
                neutral_logit,
                evidence_logits[:, 1]
            ], dim=-1)

            logits = (
                global_logits
                + residual
                + .25 * generic_residual
                + .10 * generic_logits
            )

        else:

            # Semantic polarity evidence:
            # two independent binary scores.

            negative_evidence = (
                evidence_logits[:, 0]
            )

            positive_evidence = (
                evidence_logits[:, 1]
            )

            # Convert polarity evidence to
            # conditional negative/positive scores.

            polarity_logprob = F.log_softmax(
                evidence_logits.float(),
                dim=-1
            )

            # Neutrality and polarity are composed
            # into a coherent 3-class distribution.

            log_neutral = F.logsigmoid(
                neutral_logit.float()
            )

            log_polar = F.logsigmoid(
                -neutral_logit.float()
            )

            structured_logits = torch.stack([
                log_polar + polarity_logprob[:, 0],
                log_neutral,
                log_polar + polarity_logprob[:, 1]
            ], dim=-1)

            logits = (
                global_logits
                + residual
                + .50 * structured_logits
                + .10 * generic_logits
            )

        return {
            "logits": logits,
            "global_logits": global_logits,
            "evidence_logits": evidence_logits,
            "neutral_logit": neutral_logit,
            "generic_logits": generic_logits,
            "attention": attention
        }

# ================================================================
# STEP 271 — TRAINING OBJECTIVE
# ================================================================

section13("STEP 271 — TRAINING OBJECTIVE")

def objective13(output, labels, mode):

    logits = output["logits"].float()

    main_loss = F.cross_entropy(
        logits, labels
    )

    if mode == "standard":

        return main_loss

    aux_weight = CONFIG13[
        "auxiliary_weight"
    ]

    global_loss = F.cross_entropy(
        output["global_logits"].float(),
        labels
    )

    generic_loss = F.cross_entropy(
        output["generic_logits"].float(),
        labels
    )

    if mode == "matched_control":

        # Capacity-matched generic auxiliary loss.

        generic_evidence = torch.stack([
            output["evidence_logits"][:, 0],
            output["neutral_logit"],
            output["evidence_logits"][:, 1]
        ], dim=-1).float()

        evidence_loss = F.cross_entropy(
            generic_evidence,
            labels
        )

        return (
            main_loss
            + aux_weight * (
                global_loss
                + generic_loss
                + evidence_loss
            ) / 3
        )

    evidence_targets = torch.stack([
        (labels == 0).float(),
        (labels == 2).float()
    ], dim=-1)

    evidence_loss = (
        F.binary_cross_entropy_with_logits(
            output["evidence_logits"].float(),
            evidence_targets
        )
    )

    neutral_loss = (
        F.binary_cross_entropy_with_logits(
            output["neutral_logit"].float(),
            (labels == 1).float()
        )
    )

    auxiliary_loss = (
        global_loss
        + generic_loss
        + evidence_loss
        + neutral_loss
    ) / 4

    total = (
        main_loss
        + aux_weight * auxiliary_loss
    )

    if mode == "full":

        # Training-only prior adjustment.
        # Uses BECS training prevalence.
        # No external labels or target priors.

        prior = torch.as_tensor(
            PRIOR13,
            dtype=torch.float32,
            device=labels.device
        )

        adjusted_logits = (
            logits
            + CONFIG13["prior_tau"]
            * prior.clamp_min(1e-8).log()
        )

        prior_loss = F.cross_entropy(
            adjusted_logits,
            labels
        )

        weight = CONFIG13[
            "prior_weight"
        ]

        total = (
            (1 - weight) * main_loss
            + weight * prior_loss
            + aux_weight * auxiliary_loss
        )

    return total

# ================================================================
# STEP 272 — LOCK EXPERIMENTAL PROTOCOL
# ================================================================

section13("STEP 272 — LOCK EXPERIMENTAL PROTOCOL")

# This architecture is a research candidate.
# Naming does not establish methodological novelty.
#
# Related established concepts include:
# contextual attention, hierarchical sentiment,
# multi-task evidence supervision and
# logit adjustment for class imbalance.
#
# A dedicated prior-art comparison remains
# necessary before a novelty claim.

PROTOCOL13 = {
    "working_model_name":
        "Contextual Sentiment Evidence Network",
    "abbreviation": "CSE-Net",
    "primary_development_endpoint":
        "validation_macro_f1",
    "primary_comparison":
        "full versus matched_control",
    "secondary_comparison":
        "full versus standard",
    "ablation":
        "full versus evidence_only",
    "fixed_seeds": [42, 123, 2026],
    "fixed_training_plan": PLAN13,
    "ensemble_rule":
        "uniform arithmetic mean of probabilities",
    "external_label_tuning": False,
    "internal_test_access": False,
    "human_relabeling": False,
    "architectural_novelty_verified": False,
    "independent_confirmation_pending": True
}

json13(
    AUDIT13 / "stage13_locked_protocol.json",
    PROTOCOL13
)

json13(
    ROOT13 / "stage13_config.json",
    CONFIG13
)

# Save exact source before GPU training.

history13 = get_ipython().user_ns.get(
    "In", []
)

sources13 = [
    cell for cell in history13
    if (
        cell.lstrip().startswith(
            "# ================================================================"
        )
        and "STAGE 13 — CONTEXTUAL SENTIMENT EVIDENCE NETWORK"
        in cell
        and "STEP 280" in cell
        and "class CSENet13(nn.Module)" in cell
        and len(cell) > 15000
    )
]

assert sources13, (
    "Could not recover complete source "
    "from Kaggle notebook history."
)

SOURCE13 = sources13[-1]

assert TOKEN13 not in SOURCE13

SOURCE_PATH13 = (
    ROOT13 / "stage13_complete.py"
)

SOURCE_PATH13.write_text(
    SOURCE13,
    encoding="utf-8"
)

SOURCE_HASH13 = sha13(SOURCE_PATH13)

CONFIG_HASH13 = config_hash13({
    "config": CONFIG13,
    "source_sha256": SOURCE_HASH13
})

json13(
    AUDIT13 / "source_provenance.json",
    {
        "source_sha256": SOURCE_HASH13,
        "configuration_sha256": CONFIG_HASH13,
        "raw_dataset_sha256": RAW_SHA13,
        "huggingface_revision": HF_REV13
    }
)

upload13(SOURCE_PATH13)

push13(
    "Stage 13: lock CSE-Net architecture and protocol"
)

# ================================================================
# STEP 273 — TRAINING AND EVALUATION UTILITIES
# ================================================================

section13("STEP 273 — TRAINING UTILITIES")

def metrics13(y, probabilities):

    prediction = probabilities.argmax(1)

    confidence = probabilities.max(1)

    correct = prediction == y

    ece = 0.0

    for low, high in zip(
        np.linspace(0, 1, 16)[:-1],
        np.linspace(0, 1, 16)[1:]
    ):

        mask = (
            (confidence >= low)
            & (
                confidence <= high
                if high == 1
                else confidence < high
            )
        )

        if mask.any():

            ece += (
                mask.mean()
                * abs(
                    correct[mask].mean()
                    - confidence[mask].mean()
                )
            )

    target = np.eye(3)[y]

    return {
        "accuracy": float(
            accuracy_score(y, prediction)
        ),
        "macro_f1": float(
            f1_score(
                y, prediction,
                labels=[0, 1, 2],
                average="macro",
                zero_division=0
            )
        ),
        "macro_precision": float(
            precision_score(
                y, prediction,
                labels=[0, 1, 2],
                average="macro",
                zero_division=0
            )
        ),
        "macro_recall": float(
            recall_score(
                y, prediction,
                labels=[0, 1, 2],
                average="macro",
                zero_division=0
            )
        ),
        "nll": float(
            log_loss(
                y,
                probabilities,
                labels=[0, 1, 2]
            )
        ),
        "brier": float(
            np.mean(
                np.sum(
                    (probabilities - target)**2,
                    axis=1
                )
            )
        ),
        "ece": float(ece)
    }

@torch.inference_mode()
def evaluate13(model):

    model.eval()

    loader = DataLoader(
        VALSET13,
        batch_size=CONFIG13[
            "evaluation_batch_size"
        ],
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )

    logits = []
    evidence = []
    neutral = []

    for batch in loader:

        batch = {
            k: v.to(
                DEVICE13,
                non_blocking=True
            )
            for k, v in batch.items()
        }

        batch.pop("labels")

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16
        ):

            output = model(**batch)

        logits.append(
            output["logits"]
            .float().cpu().numpy()
        )

        if "evidence_logits" in output:

            evidence.append(
                torch.sigmoid(
                    output["evidence_logits"]
                    .float()
                ).cpu().numpy()
            )

            neutral.append(
                torch.sigmoid(
                    output["neutral_logit"]
                    .float()
                ).cpu().numpy()
            )

    logits = np.concatenate(logits)

    probabilities = softmax(
        logits.astype(np.float64),
        axis=1
    )

    assert probabilities.shape == (
        len(VAL13), 3
    )

    assert np.isfinite(probabilities).all()

    result = {
        "logits": logits,
        "probabilities": probabilities,
        "metrics": metrics13(
            YVA13, probabilities
        )
    }

    if evidence:

        result["evidence"] = (
            np.concatenate(evidence)
        )

        result["neutral"] = (
            np.concatenate(neutral)
        )

    return result

def save_checkpoint13(model, path):

    state = {}

    for key, value in model.state_dict().items():

        value = value.detach().cpu()

        if value.is_floating_point():

            value = value.half()

        state[key] = value

    temporary = path.with_suffix(".tmp")

    torch.save(state, temporary)

    temporary.replace(path)

    del state

def run_paths13(mode, seed):

    name = f"{mode}_seed{seed}"

    return {
        "name": name,
        "checkpoint":
            MODEL13 / f"{name}_model.pt",
        "predictions":
            PRED13 / f"{name}_val.npz",
        "completed":
            AUDIT13 / f"{name}_completed.json"
    }

def recover_run13(mode, seed):

    paths = run_paths13(mode, seed)

    name = paths["name"]

    assets = release_assets13(TAG13)

    completed_assets = [
        a for a in assets
        if a["name"].startswith(
            f"{name}_completed_"
        )
        and a["name"].endswith(".json")
    ]

    for asset in completed_assets:

        metadata_path = download13(asset)

        metadata = json.loads(
            metadata_path.read_text()
        )

        if metadata.get(
            "configuration_sha256"
        ) != CONFIG_HASH13:

            continue

        if metadata.get("mode") != mode:

            continue

        if metadata.get("seed") != seed:

            continue

        for kind, digest_key in [
            ("checkpoint", "checkpoint_sha256"),
            ("predictions", "prediction_sha256")
        ]:

            expected = metadata[digest_key]

            matches = [
                a for a in assets
                if a.get("digest")
                == f"sha256:{expected}"
                and a["name"].startswith(name)
            ]

            assert len(matches) == 1

            # Restore validation predictions.
            # Verified checkpoints can remain
            # in the remote artifact vault.

            if kind == "predictions":

                download13(
                    matches[0],
                    paths[kind]
                )

            REMOTE13[matches[0]["name"]] = {
                "name": matches[0]["name"],
                "asset_id": matches[0]["id"],
                "sha256": expected,
                "size_bytes": matches[0]["size"],
                "verified": True
            }

        with np.load(
            paths["predictions"],
            allow_pickle=False
        ) as z:

            assert np.array_equal(
                z["sample_id"], IDS13
            )

            assert np.array_equal(
                z["labels"], YVA13
            )

            recovered_metrics = metrics13(
                YVA13,
                z["probabilities"]
            )

        assert abs(
            recovered_metrics["macro_f1"]
            - metadata["metrics"]["macro_f1"]
        ) < 1e-10

        json13(
            paths["completed"],
            metadata
        )

        print(
            "Completed run recovered:",
            name
        )

        return metadata

    return None

# ================================================================
# STEPS 274–278 — END-TO-END GPU TRAINING
# ================================================================

def train13(mode, seed):

    paths = run_paths13(mode, seed)
    name = paths["name"]

    recovered = recover_run13(
        mode, seed
    )

    if recovered is not None:

        return recovered

    section13(f"TRAINING — {name}")

    clean_gpu13()
    seed13(seed)

    start = time.time()

    model = CSENet13(mode).to(DEVICE13)

    total_params = sum(
        p.numel()
        for p in model.parameters()
    )

    encoder_params = sum(
        p.numel()
        for p in model.encoder.parameters()
    )

    head_params = (
        total_params - encoder_params
    )

    print("Total parameters:", total_params)
    print("Additional head parameters:", head_params)

    generator = torch.Generator()

    generator.manual_seed(seed)

    loader = DataLoader(
        TRAINSET13,
        batch_size=CONFIG13[
            "micro_batch_size"
        ],
        shuffle=True,
        generator=generator,
        num_workers=0,
        pin_memory=True
    )

    accumulation = CONFIG13[
        "gradient_accumulation"
    ]

    parameter_groups = []

    for is_encoder, lr in [
        (True, CONFIG13["encoder_lr"]),
        (False, CONFIG13["head_lr"])
    ]:

        for decay in [True, False]:

            params = []

            for param_name, param in (
                model.named_parameters()
            ):

                if not param.requires_grad:
                    continue

                if (
                    param_name.startswith(
                        "encoder."
                    )
                    != is_encoder
                ):

                    continue

                use_decay = (
                    param.ndim > 1
                    and not param_name.endswith(
                        ".bias"
                    )
                )

                if use_decay == decay:

                    params.append(param)

            if params:

                parameter_groups.append({
                    "params": params,
                    "lr": lr,
                    "weight_decay":
                        CONFIG13["weight_decay"]
                        if decay else 0.0
                })

    optimizer = torch.optim.AdamW(
        parameter_groups
    )

    updates_per_epoch = math.ceil(
        len(loader) / accumulation
    )

    total_updates = (
        updates_per_epoch
        * CONFIG13["epochs"]
    )

    scheduler = (
        get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=int(
                CONFIG13["warmup_fraction"]
                * total_updates
            ),
            num_training_steps=total_updates
        )
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=True
    )

    best_f1 = -1.0
    best_epoch = None
    patience = 0
    history = []

    for epoch in range(
        1, CONFIG13["epochs"] + 1
    ):

        model.train()

        optimizer.zero_grad(
            set_to_none=True
        )

        running_loss = 0.0
        seen = 0

        epoch_start = time.time()

        for step, batch in enumerate(
            loader, 1
        ):

            batch = {
                k: v.to(
                    DEVICE13,
                    non_blocking=True
                )
                for k, v in batch.items()
            }

            labels = batch.pop("labels")

            group_start = (
                (step - 1) // accumulation
            ) * accumulation

            actual_accumulation = min(
                accumulation,
                len(loader) - group_start
            )

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16
            ):

                output = model(**batch)

                loss = objective13(
                    output,
                    labels,
                    mode
                )

            assert torch.isfinite(loss), (
                name, epoch, step
            )

            scaler.scale(
                loss / actual_accumulation
            ).backward()

            running_loss += (
                loss.detach().item()
                * len(labels)
            )

            seen += len(labels)

            if (
                step % accumulation == 0
                or step == len(loader)
            ):

                scaler.unscale_(optimizer)

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    CONFIG13["gradient_clip"]
                )

                old_scale = scaler.get_scale()

                scaler.step(optimizer)
                scaler.update()

                if (
                    scaler.get_scale()
                    >= old_scale
                ):

                    scheduler.step()

                optimizer.zero_grad(
                    set_to_none=True
                )

            if step % 100 == 0:

                print(
                    f"{name} | "
                    f"epoch {epoch} | "
                    f"{step}/{len(loader)} | "
                    f"loss={running_loss/seen:.4f}",
                    flush=True
                )

        evaluation = evaluate13(model)

        score = evaluation[
            "metrics"
        ]["macro_f1"]

        epoch_record = {
            "mode": mode,
            "seed": seed,
            "epoch": epoch,
            "training_loss":
                running_loss / seen,
            "validation_macro_f1": score,
            "validation_accuracy":
                evaluation["metrics"]["accuracy"],
            "epoch_minutes":
                (time.time() - epoch_start) / 60
        }

        history.append(epoch_record)

        print(json.dumps(
            epoch_record,
            indent=2
        ))

        if score > best_f1:

            best_f1 = score
            best_epoch = epoch
            patience = 0

            save_checkpoint13(
                model,
                paths["checkpoint"]
            )

            print(
                "New best validation F1:",
                best_f1
            )

        else:

            patience += 1

        if patience >= CONFIG13["patience"]:

            print("Early stopping.")
            break

    # Reload the actual stored FP16 checkpoint
    # and evaluate it. Archived predictions
    # therefore correspond to archived weights.

    state = torch.load(
        paths["checkpoint"],
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(
        state,
        strict=True
    )

    del state

    final = evaluate13(model)

    assert abs(
        final["metrics"]["macro_f1"]
        - best_f1
    ) <= .003, (
        "Unexpected FP16 checkpoint drift",
        name
    )

    payload = {
        "sample_id": IDS13,
        "labels": YVA13,
        "group_id": GROUP13,
        "logits": final["logits"],
        "probabilities":
            final["probabilities"]
    }

    if "evidence" in final:

        payload["evidence"] = final[
            "evidence"
        ]

        payload["neutral"] = final[
            "neutral"
        ]

    np.savez_compressed(
        paths["predictions"],
        **payload
    )

    metadata = {
        "mode": mode,
        "seed": seed,
        "name": name,
        "configuration_sha256":
            CONFIG_HASH13,
        "source_sha256":
            SOURCE_HASH13,
        "backbone": BACKBONE13,
        "hf_revision": HF_REV13,
        "best_epoch": best_epoch,
        "best_training_validation_f1":
            best_f1,
        "metrics": final["metrics"],
        "total_parameters": total_params,
        "encoder_parameters": encoder_params,
        "head_parameters": head_params,
        "checkpoint_dtype": "FP16",
        "checkpoint_sha256":
            sha13(paths["checkpoint"]),
        "prediction_sha256":
            sha13(paths["predictions"]),
        "checkpoint_size_bytes":
            paths["checkpoint"].stat().st_size,
        "runtime_minutes":
            (time.time() - start) / 60,
        "history": history
    }

    # Release GPU memory before network uploads.

    del model
    del optimizer
    del scheduler
    del scaler

    clean_gpu13()

    # Upload checkpoint and predictions first.
    # Completion marker is uploaded last.

    upload13(paths["checkpoint"])
    upload13(paths["predictions"])

    json13(
        paths["completed"],
        metadata
    )

    upload13(paths["completed"])

    table13(
        f"13_history_{name}",
        history
    )

    table13(
        f"13_result_{name}",
        [{
            "mode": mode,
            "seed": seed,
            "best_epoch": best_epoch,
            "parameters": total_params,
            **metadata["metrics"]
        }]
    )

    push13(
        f"Stage 13: verified {name} checkpoint and results"
    )

    # Delete local checkpoint only after
    # verified permanent remote backup.
    # This prevents disk usage accumulation.

    paths["checkpoint"].unlink()

    print(
        "Completed and permanently backed up:",
        name
    )

    print(
        "Final validation macro-F1:",
        metadata["metrics"]["macro_f1"]
    )

    return metadata

section13("STEP 274 — STANDARD BASELINE")

RESULTS13 = []

for mode, seed in PLAN13:

    if mode == "matched_control" and seed == 42:

        section13(
            "STEP 275 — CAPACITY-MATCHED CONTROL"
        )

    elif mode == "evidence_only":

        section13(
            "STEP 276 — CONTEXTUAL EVIDENCE ABLATION"
        )

    elif mode == "full" and seed == 42:

        section13(
            "STEP 277 — COMPLETE CSE-NET"
        )

    elif seed != 42:

        section13(
            f"STEP 278 — MULTI-SEED {mode} {seed}"
        )

    result = train13(mode, seed)

    RESULTS13.append(result)

    progress = table13(
        "13_02_training_progress",
        [{
            "mode": r["mode"],
            "seed": r["seed"],
            "best_epoch": r["best_epoch"],
            "parameters":
                r["total_parameters"],
            **r["metrics"]
        } for r in RESULTS13]
    )

    print(
        progress.sort_values(
            "macro_f1",
            ascending=False
        ).to_string(index=False)
    )

    json13(
        AUDIT13 / "training_progress.json",
        {
            "completed_runs":
                len(RESULTS13),
            "planned_runs":
                len(PLAN13),
            "results": RESULTS13
        }
    )

    push13(
        f"Stage 13: training progress "
        f"{len(RESULTS13)}/{len(PLAN13)}"
    )

assert len(RESULTS13) == len(PLAN13)

PARAM13 = pd.DataFrame([
    {
        "mode": r["mode"],
        "seed": r["seed"],
        "total_parameters":
            r["total_parameters"],
        "head_parameters":
            r["head_parameters"]
    }
    for r in RESULTS13
])

control_params = PARAM13.loc[
    PARAM13["mode"] == "matched_control",
    "total_parameters"
].unique()

full_params = PARAM13.loc[
    PARAM13["mode"] == "full",
    "total_parameters"
].unique()

assert len(control_params) == 1
assert len(full_params) == 1

assert control_params[0] == full_params[0]

print("Exact parameter matching: PASS")

table13(
    "13_03_parameter_matching",
    PARAM13
)

# ================================================================
# STEP 279 — VALIDATION COMPARISON AND STATISTICS
# ================================================================

section13("STEP 279 — VALIDATION COMPARISON")

PROBS13 = {}

for mode, seed in PLAN13:

    paths = run_paths13(mode, seed)

    with np.load(
        paths["predictions"],
        allow_pickle=False
    ) as z:

        assert np.array_equal(
            z["sample_id"], IDS13
        )

        assert np.array_equal(
            z["labels"], YVA13
        )

        p = z["probabilities"]

        assert p.shape == (
            len(YVA13), 3
        )

        assert np.isfinite(p).all()

        assert np.allclose(
            p.sum(1), 1,
            atol=1e-6
        )

        PROBS13[
            f"{mode}_seed{seed}"
        ] = p

for mode in [
    "matched_control", "full"
]:

    PROBS13[f"{mode}_ensemble"] = np.mean(
        [
            PROBS13[f"{mode}_seed{seed}"]
            for seed in [42, 123, 2026]
        ],
        axis=0
    )

# Recover historical validation references
# without using them for model selection.

HISTORICAL13 = download13(
    find13(
        "stage9b-final-model-recovery-v1",
        "stage9b_aligned_predictions",
        ".npz"
    )
)

with np.load(
    HISTORICAL13,
    allow_pickle=False
) as z:

    print(
        "Historical reference archive keys:",
        z.files
    )

# Historical metrics are explicitly marked
# as archived development references.
# No guessed array-name mappings.

HISTORICAL_ROWS13 = [
    {
        "system":
            "historical_locked_banglabert",
        "macro_f1":
            .8159419852657895,
        "source":
            "Stage 6B archived validation"
    },
    {
        "system":
            "historical_prototype_family",
        "macro_f1":
            .8287035909704495,
        "source":
            "Stage 9B archived validation"
    },
    {
        "system":
            "historical_three_member_standard",
        "macro_f1":
            .8270719072506142,
        "source":
            "Stage 9C archived validation"
    }
]

HISTDF13 = table13(
    "13_04_historical_references",
    HISTORICAL_ROWS13
)

METRICS13 = table13(
    "13_05_all_validation_metrics",
    [
        {
            "system": name,
            **metrics13(YVA13, p)
        }
        for name, p in PROBS13.items()
    ]
).sort_values(
    "macro_f1",
    ascending=False
)

print(METRICS13.to_string(index=False))

SEEDDF13 = pd.DataFrame([
    {
        "mode": r["mode"],
        "seed": r["seed"],
        **r["metrics"]
    }
    for r in RESULTS13
])

SEEDSUMMARY13 = table13(
    "13_06_multiseed_summary",
    SEEDDF13.groupby(
        "mode"
    ).agg(
        seeds=("seed", "size"),
        mean_macro_f1=(
            "macro_f1", "mean"
        ),
        sd_macro_f1=(
            "macro_f1", "std"
        ),
        mean_accuracy=(
            "accuracy", "mean"
        )
    ).reset_index()
)

# Group bootstrap using the locked
# near-duplicate groups.

UNIQUE_GROUPS13, GIDX13 = np.unique(
    GROUP13,
    return_inverse=True
)

NG13 = len(UNIQUE_GROUPS13)

def group_confusions13(p):

    predicted = p.argmax(1)

    result = np.zeros(
        (NG13, 9),
        dtype=np.int64
    )

    np.add.at(
        result,
        (
            GIDX13,
            3 * YVA13 + predicted
        ),
        1
    )

    return result

def f1_from_cm13(cm):

    cm = np.asarray(cm).reshape(
        -1, 3, 3
    )

    tp = np.diagonal(
        cm,
        axis1=1,
        axis2=2
    )

    denominator = (
        cm.sum(axis=1)
        + cm.sum(axis=2)
    )

    scores = np.divide(
        2 * tp,
        denominator,
        out=np.zeros_like(
            tp, dtype=float
        ),
        where=denominator > 0
    )

    return scores.mean(axis=1)

COMPARISONS13 = [
    (
        "full_ensemble",
        "matched_control_ensemble"
    ),
    (
        "full_seed42",
        "matched_control_seed42"
    ),
    (
        "full_seed42",
        "standard_seed42"
    ),
    (
        "full_seed42",
        "evidence_only_seed42"
    ),
    (
        "evidence_only_seed42",
        "matched_control_seed42"
    )
]

GCM13 = {
    name: group_confusions13(p)
    for name, p in PROBS13.items()
}

B13 = CONFIG13[
    "bootstrap_replicates"
]

RNG13 = np.random.default_rng(42)

BOOT13 = {
    f"{a}__vs__{b}": []
    for a, b in COMPARISONS13
}

for start in range(0, B13, 128):

    n = min(128, B13 - start)

    weights = RNG13.multinomial(
        NG13,
        np.full(
            NG13,
            1 / NG13
        ),
        size=n
    )

    scores = {
        name: f1_from_cm13(
            weights @ matrix
        )
        for name, matrix in GCM13.items()
    }

    for a, b in COMPARISONS13:

        BOOT13[
            f"{a}__vs__{b}"
        ].append(
            scores[a] - scores[b]
        )

STAT_ROWS13 = []

for a, b in COMPARISONS13:

    key = f"{a}__vs__{b}"

    distribution = np.concatenate(
        BOOT13[key]
    )

    BOOT13[key] = distribution

    pa = PROBS13[a].argmax(1)
    pb = PROBS13[b].argmax(1)

    gained = int(
        (
            (pa == YVA13)
            & (pb != YVA13)
        ).sum()
    )

    lost = int(
        (
            (pa != YVA13)
            & (pb == YVA13)
        ).sum()
    )

    pvalue = (
        binomtest(
            gained,
            gained + lost,
            p=.5
        ).pvalue
        if gained + lost else 1.0
    )

    delta = (
        metrics13(
            YVA13, PROBS13[a]
        )["macro_f1"]
        - metrics13(
            YVA13, PROBS13[b]
        )["macro_f1"]
    )

    STAT_ROWS13.append({
        "candidate": a,
        "reference": b,
        "delta_macro_f1": delta,
        "ci_low": float(
            np.quantile(
                distribution, .025
            )
        ),
        "ci_high": float(
            np.quantile(
                distribution, .975
            )
        ),
        "gained": gained,
        "lost": lost,
        "mcnemar_p": pvalue
    })

STAT13 = pd.DataFrame(
    STAT_ROWS13
)

# Holm adjustment across planned
# McNemar comparisons.

pvalues = STAT13.mcnemar_p.to_numpy()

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

STAT13["mcnemar_holm_p"] = adjusted

table13(
    "13_07_paired_statistical_comparisons",
    STAT13
)

print(STAT13.to_string(index=False))

np.savez_compressed(
    PRED13 / "stage13_bootstrap.npz",
    **BOOT13
)

# Classwise and neutral-boundary evaluation.

CLASS_ROWS13 = []
BOUNDARY_ROWS13 = []

for name, p in PROBS13.items():

    prediction = p.argmax(1)

    cm = confusion_matrix(
        YVA13, prediction,
        labels=[0, 1, 2]
    )

    class_f1 = f1_score(
        YVA13, prediction,
        labels=[0, 1, 2],
        average=None,
        zero_division=0
    )

    for i, label in enumerate(LABELS13):

        CLASS_ROWS13.append({
            "system": name,
            "class": label,
            "f1": class_f1[i],
            "recall":
                cm[i, i]
                / max(cm[i].sum(), 1),
            "support":
                int(cm[i].sum())
        })

    true_neutral = YVA13 == 1

    pred_neutral = prediction == 1

    polar = ~true_neutral

    forced_polarity = np.where(
        p[:, 0] >= p[:, 2],
        0, 2
    )

    BOUNDARY_ROWS13.append({
        "system": name,
        "false_neutral": int(
            (
                polar & pred_neutral
            ).sum()
        ),
        "false_neutral_rate": float(
            pred_neutral[polar].mean()
        ),
        "missed_neutral": int(
            (
                true_neutral
                & ~pred_neutral
            ).sum()
        ),
        "missed_neutral_rate": float(
            (
                ~pred_neutral[true_neutral]
            ).mean()
        ),
        "neutral_boundary_accuracy":
            float(
                (
                    true_neutral
                    == pred_neutral
                ).mean()
            ),
        "forced_polarity_accuracy":
            float(
                (
                    forced_polarity[polar]
                    == YVA13[polar]
                ).mean()
            ),
        "predicted_neutral_fraction":
            float(pred_neutral.mean())
    })

CLASSDF13 = table13(
    "13_08_classwise_metrics",
    CLASS_ROWS13
)

BOUNDARY13 = table13(
    "13_09_neutral_boundary_metrics",
    BOUNDARY_ROWS13
)

print(
    BOUNDARY13.to_string(index=False)
)

# ================================================================
# VALIDATION SUBGROUPS
# ================================================================

NEG13 = {
    "না", "নয়", "নয়", "নেই",
    "নাই", "কখনোই", "নাহ", "নাকো"
}

CON13 = {
    "কিন্তু", "তবে", "যদিও",
    "অথচ", "তবুও", "বরং"
}

def cue13(text, lexicon):

    tokens = re.findall(
        r"[^\W\d_]+(?:[\u0980-\u09ff]*)",
        text,
        flags=re.UNICODE
    )

    return bool(set(tokens) & lexicon)

negation13 = VAL13.text_norm.map(
    lambda x: cue13(x, NEG13)
).to_numpy()

contrast13 = VAL13.text_norm.map(
    lambda x: cue13(x, CON13)
).to_numpy()

long_threshold13 = TRAIN13.word_count.quantile(
    .75
)

long13 = (
    VAL13.word_count.to_numpy()
    > long_threshold13
)

SUBGROUPS13 = {
    "all": np.ones(
        len(VAL13), dtype=bool
    ),
    "negation": negation13,
    "no_negation": ~negation13,
    "contrast": contrast13,
    "no_contrast": ~contrast13,
    "long": long13,
    "shorter": ~long13,
    "any_operator":
        negation13 | contrast13
}

SUB_ROWS13 = []

for name, p in PROBS13.items():

    for group, mask in SUBGROUPS13.items():

        if not mask.any():
            continue

        SUB_ROWS13.append({
            "system": name,
            "subgroup": group,
            "samples": int(mask.sum()),
            "macro_f1": f1_score(
                YVA13[mask],
                p[mask].argmax(1),
                labels=[0, 1, 2],
                average="macro",
                zero_division=0
            ),
            "accuracy": accuracy_score(
                YVA13[mask],
                p[mask].argmax(1)
            )
        })

SUBDF13 = table13(
    "13_10_linguistic_subgroups",
    SUB_ROWS13
)

np.savez_compressed(
    PRED13 / "stage13_all_validation.npz",
    sample_id=IDS13,
    labels=YVA13,
    group_id=GROUP13,
    model_names=np.asarray(
        list(PROBS13), dtype=str
    ),
    probabilities=np.stack(
        list(PROBS13.values())
    )
)

# ================================================================
# STEP 280 — PUBLICATION FIGURES AND PERMANENT BACKUP
# ================================================================

section13("STEP 280 — PUBLICATION FIGURES")

FIGMAN13 = []

def figure13(fig, name, caption):

    fig.tight_layout()

    for fmt in [
        "png", "pdf", "svg"
    ]:

        path = (
            FIG13 / fmt
            / f"{name}.{fmt}"
        )

        fig.savefig(
            path,
            dpi=600 if fmt == "png" else None,
            bbox_inches="tight",
            facecolor="white"
        )

        FIGMAN13.append({
            "figure": name,
            "format": fmt,
            "path": str(
                path.relative_to(ROOT13)
            ),
            "sha256": sha13(path),
            "caption": caption
        })

    plt.show()
    plt.close(fig)

    table13(
        "13_11_figure_manifest",
        FIGMAN13
    )

    # Immediate permanent backup
    # after every completed figure.

    push13(
        f"Stage 13: publication figure {name}"
    )

# Figure 1 — Single-seed architecture comparison

fig, ax = plt.subplots(
    figsize=(8, 4.8)
)

single_modes = [
    "standard",
    "matched_control",
    "evidence_only",
    "full"
]

values = [
    metrics13(
        YVA13,
        PROBS13[f"{mode}_seed42"]
    )["macro_f1"]
    for mode in single_modes
]

ax.bar(
    [
        "Standard",
        "Matched\ncontrol",
        "Evidence\nonly",
        "CSE-Net"
    ],
    values,
    color=[
        "#8495AD",
        "#6488B5",
        "#D69A45",
        "#469A78"
    ]
)

for i, value in enumerate(values):

    ax.text(
        i, value + .002,
        f"{value:.4f}",
        ha="center"
    )

ax.set_ylim(
    max(0, min(values) - .05),
    min(1, max(values) + .03)
)

ax.set_ylabel("Validation macro-F1")

figure13(
    fig,
    "13_01_architecture_comparison",
    "Single-seed architecture and objective "
    "comparison under matched training conditions."
)

# Figure 2 — Multi-seed results

fig, ax = plt.subplots(
    figsize=(7.5, 4.8)
)

seeds = [42, 123, 2026]

for mode, color, label in [
    (
        "matched_control",
        "#6488B5",
        "Matched control"
    ),
    (
        "full",
        "#469A78",
        "CSE-Net"
    )
]:

    scores = [
        metrics13(
            YVA13,
            PROBS13[f"{mode}_seed{s}"]
        )["macro_f1"]
        for s in seeds
    ]

    ax.plot(
        range(3),
        scores,
        marker="o",
        label=label,
        color=color
    )

ax.set_xticks(
    range(3),
    [str(s) for s in seeds]
)

ax.set_xlabel("Training seed")
ax.set_ylabel("Validation macro-F1")
ax.legend(frameon=False)

figure13(
    fig,
    "13_02_multiseed_comparison",
    "Seed-specific validation performance "
    "for CSE-Net and its capacity-matched control."
)

# Figure 3 — Training convergence

fig, ax = plt.subplots(
    figsize=(8, 4.8)
)

for result in RESULTS13:

    if result["seed"] != 42:
        continue

    h = pd.DataFrame(
        result["history"]
    )

    ax.plot(
        h.epoch,
        h.validation_macro_f1,
        marker="o",
        label=result["mode"]
    )

ax.set_xlabel("Epoch")
ax.set_ylabel("Validation macro-F1")
ax.legend(frameon=False)

figure13(
    fig,
    "13_03_validation_convergence",
    "Validation convergence of the four "
    "seed-42 configurations."
)

# Figure 4 — Training loss

fig, ax = plt.subplots(
    figsize=(8, 4.8)
)

for result in RESULTS13:

    if result["seed"] != 42:
        continue

    h = pd.DataFrame(
        result["history"]
    )

    ax.plot(
        h.epoch,
        h.training_loss,
        marker="o",
        label=result["mode"]
    )

ax.set_xlabel("Epoch")
ax.set_ylabel("Training objective")
ax.legend(frameon=False)

figure13(
    fig,
    "13_04_training_convergence",
    "Training objective trajectories. Absolute "
    "loss magnitudes are not directly comparable "
    "across different objective formulations."
)

# Figure 5 — Classwise F1

fig, ax = plt.subplots(
    figsize=(8, 4.8)
)

x = np.arange(3)

for offset, name, color, label in [
    (
        -.18,
        "matched_control_ensemble",
        "#6488B5",
        "Matched control"
    ),
    (
        .18,
        "full_ensemble",
        "#469A78",
        "CSE-Net"
    )
]:

    values = (
        CLASSDF13[
            CLASSDF13.system == name
        ]
        .set_index("class")
        .loc[LABELS13, "f1"]
    )

    ax.bar(
        x + offset,
        values,
        width=.36,
        color=color,
        label=label
    )

ax.set_xticks(x, LABELS13)
ax.set_ylabel("Class F1")
ax.set_ylim(0, 1)
ax.legend(frameon=False)

figure13(
    fig,
    "13_05_classwise_f1",
    "Classwise validation F1 of the "
    "three-seed ensembles."
)

# Figure 6 — Neutral error decomposition

fig, ax = plt.subplots(
    figsize=(8, 4.8)
)

names = [
    "standard_seed42",
    "matched_control_ensemble",
    "full_ensemble"
]

sub = BOUNDARY13.set_index(
    "system"
).loc[names]

x = np.arange(len(names))

ax.bar(
    x - .18,
    sub.false_neutral_rate,
    .36,
    color="#D69A45",
    label="False neutral"
)

ax.bar(
    x + .18,
    sub.missed_neutral_rate,
    .36,
    color="#6488B5",
    label="Missed neutral"
)

ax.set_xticks(
    x,
    [
        "Standard",
        "Matched control",
        "CSE-Net"
    ]
)

ax.set_ylabel("Conditional error rate")
ax.legend(frameon=False)

figure13(
    fig,
    "13_06_neutral_boundary_errors",
    "False-neutral and missed-neutral "
    "conditional error rates."
)

# Figure 7 — Neutral boundary vs polarity

fig, ax = plt.subplots(
    figsize=(8, 4.8)
)

ax.bar(
    x - .18,
    sub.neutral_boundary_accuracy,
    .36,
    label="Neutral vs polar",
    color="#D69A45"
)

ax.bar(
    x + .18,
    sub.forced_polarity_accuracy,
    .36,
    label="Forced polarity",
    color="#469A78"
)

ax.set_xticks(
    x,
    [
        "Standard",
        "Matched control",
        "CSE-Net"
    ]
)

ax.set_ylim(0, 1)
ax.set_ylabel("Diagnostic accuracy")
ax.legend(frameon=False)

figure13(
    fig,
    "13_07_boundary_polarity_accuracy",
    "Neutral-boundary and forced-polarity "
    "diagnostic accuracies."
)

# Figures 8–9 — Confusion matrices

for name, figure_name in [
    (
        "matched_control_ensemble",
        "13_08_control_confusion"
    ),
    (
        "full_ensemble",
        "13_09_csenet_confusion"
    )
]:

    cm = confusion_matrix(
        YVA13,
        PROBS13[name].argmax(1),
        labels=[0, 1, 2]
    )

    cm = cm / cm.sum(
        axis=1, keepdims=True
    )

    fig, ax = plt.subplots(
        figsize=(5.5, 4.8)
    )

    image = ax.imshow(
        cm,
        cmap="Blues",
        vmin=0,
        vmax=1
    )

    for i in range(3):

        for j in range(3):

            ax.text(
                j, i,
                f"{cm[i,j]:.1%}",
                ha="center",
                va="center",
                color=(
                    "white"
                    if cm[i,j] > .55
                    else "black"
                )
            )

    ax.set_xticks(
        range(3), LABELS13
    )

    ax.set_yticks(
        range(3), LABELS13
    )

    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")

    fig.colorbar(image, ax=ax)

    figure13(
        fig,
        figure_name,
        f"Row-normalized validation confusion "
        f"matrix for {name}."
    )

# Figure 10 — Paired bootstrap confidence intervals

fig, ax = plt.subplots(
    figsize=(9, 5)
)

ypos = np.arange(len(STAT13))

delta = STAT13.delta_macro_f1.to_numpy()

lower = STAT13.ci_low.to_numpy()

upper = STAT13.ci_high.to_numpy()

for i in range(len(STAT13)):

    ax.plot(
        [lower[i], upper[i]],
        [i, i],
        color="#6488B5",
        linewidth=2
    )

    ax.scatter(
        delta[i],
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
    ypos,
    [
        "Full ensemble vs control ensemble",
        "Full vs matched control",
        "Full vs standard",
        "Full vs evidence only",
        "Evidence only vs matched control"
    ]
)

ax.invert_yaxis()

ax.set_xlabel(
    "Macro-F1 difference (95% bootstrap CI)"
)

figure13(
    fig,
    "13_10_paired_effect_sizes",
    "Paired group-bootstrap validation "
    "macro-F1 differences."
)

# Figure 11 — Linguistic subgroup performance

fig, ax = plt.subplots(
    figsize=(9, 5)
)

groups = [
    "all",
    "negation",
    "contrast",
    "long",
    "shorter"
]

x = np.arange(len(groups))

for offset, name, color, label in [
    (
        -.18,
        "matched_control_ensemble",
        "#6488B5",
        "Matched control"
    ),
    (
        .18,
        "full_ensemble",
        "#469A78",
        "CSE-Net"
    )
]:

    values = (
        SUBDF13[
            SUBDF13.system == name
        ]
        .set_index("subgroup")
        .loc[groups, "macro_f1"]
    )

    ax.bar(
        x + offset,
        values,
        .36,
        color=color,
        label=label
    )

ax.set_xticks(
    x,
    [
        "All",
        "Negation",
        "Contrast",
        "Long",
        "Shorter"
    ]
)

ax.set_ylim(0, 1)
ax.set_ylabel("Macro-F1")
ax.legend(frameon=False)

figure13(
    fig,
    "13_11_linguistic_subgroups",
    "Validation performance across exploratory "
    "linguistic subgroups."
)

# Figure 12 — Calibration

fig, ax = plt.subplots(
    figsize=(6, 5)
)

ax.plot(
    [0, 1],
    [0, 1],
    "--",
    color="gray"
)

for name, color, label in [
    (
        "matched_control_ensemble",
        "#6488B5",
        "Matched control"
    ),
    (
        "full_ensemble",
        "#469A78",
        "CSE-Net"
    )
]:

    p = PROBS13[name]

    conf = p.max(1)

    correct = p.argmax(1) == YVA13

    points = []

    edges = np.linspace(
        0, 1, 11
    )

    for low, high in zip(
        edges[:-1], edges[1:]
    ):

        mask = (
            (conf >= low)
            & (
                conf <= high
                if high == 1
                else conf < high
            )
        )

        if mask.any():

            points.append((
                conf[mask].mean(),
                correct[mask].mean()
            ))

    points = np.asarray(points)

    ax.plot(
        points[:, 0],
        points[:, 1],
        marker="o",
        color=color,
        label=label
    )

ax.set_xlim(0, 1)
ax.set_ylim(0, 1)

ax.set_xlabel("Mean confidence")
ax.set_ylabel("Observed accuracy")
ax.legend(frameon=False)

figure13(
    fig,
    "13_12_calibration",
    "Validation reliability diagrams for "
    "the matched three-seed ensembles."
)

# Figure 13 — Historical development references

fig, ax = plt.subplots(
    figsize=(9, 5)
)

comparison_names = [
    "Historical BanglaBERT",
    "Historical prototype family",
    "Historical standard ensemble",
    "New matched control",
    "New CSE-Net"
]

comparison_values = [
    .8159419852657895,
    .8287035909704495,
    .8270719072506142,
    metrics13(
        YVA13,
        PROBS13[
            "matched_control_ensemble"
        ]
    )["macro_f1"],
    metrics13(
        YVA13,
        PROBS13[
            "full_ensemble"
        ]
    )["macro_f1"]
]

ax.barh(
    comparison_names,
    comparison_values,
    color=[
        "#8495AD",
        "#8495AD",
        "#8495AD",
        "#6488B5",
        "#469A78"
    ]
)

ax.invert_yaxis()

ax.set_xlim(
    max(
        0,
        min(comparison_values) - .04
    ),
    min(
        1,
        max(comparison_values) + .04
    )
)

for i, value in enumerate(
    comparison_values
):

    ax.text(
        value + .001,
        i,
        f"{value:.4f}",
        va="center"
    )

ax.set_xlabel("Validation macro-F1")

figure13(
    fig,
    "13_13_historical_comparison",
    "Descriptive comparison against archived "
    "development references. Historical training "
    "recipes are not fully matched."
)

# ================================================================
# FINAL SCIENTIFIC DECISION
# ================================================================

section13("FINAL STAGE 13 SCIENTIFIC DECISION")

PRIMARY13 = STAT13.iloc[0].to_dict()

FULL_F113 = metrics13(
    YVA13,
    PROBS13["full_ensemble"]
)["macro_f1"]

CONTROL_F113 = metrics13(
    YVA13,
    PROBS13["matched_control_ensemble"]
)["macro_f1"]

HIST_BEST13 = .8287035909704495

seed_deltas13 = []

for seed in [42, 123, 2026]:

    delta = (
        metrics13(
            YVA13,
            PROBS13[f"full_seed{seed}"]
        )["macro_f1"]
        - metrics13(
            YVA13,
            PROBS13[
                f"matched_control_seed{seed}"
            ]
        )["macro_f1"]
    )

    seed_deltas13.append({
        "seed": seed,
        "delta_macro_f1": delta
    })

table13(
    "13_12_seedwise_paired_differences",
    seed_deltas13
)

if (
    PRIMARY13["ci_low"] > 0
    and FULL_F113 > HIST_BEST13
    and all(
        r["delta_macro_f1"] > 0
        for r in seed_deltas13
    )
):

    DECISION13 = (
        "PROMISING DEVELOPMENT RESULT — "
        "INDEPENDENT CONFIRMATION REQUIRED"
    )

elif FULL_F113 > CONTROL_F113:

    DECISION13 = (
        "POSITIVE DEVELOPMENT TREND — "
        "SUPERIORITY NOT ESTABLISHED"
    )

else:

    DECISION13 = (
        "NO ADVANTAGE OVER MATCHED CONTROL"
    )

SUMMARY13 = {
    "stage": 13,
    "model": "CSE-Net",
    "training_runs_completed":
        len(RESULTS13),
    "training_samples": len(TRAIN13),
    "validation_samples": len(VAL13),
    "full_ensemble_macro_f1":
        FULL_F113,
    "matched_control_ensemble_macro_f1":
        CONTROL_F113,
    "historical_best_validation_macro_f1":
        HIST_BEST13,
    "delta_vs_matched_control":
        FULL_F113 - CONTROL_F113,
    "delta_vs_historical_best":
        FULL_F113 - HIST_BEST13,
    "primary_bootstrap_ci": [
        PRIMARY13["ci_low"],
        PRIMARY13["ci_high"]
    ],
    "seedwise_differences":
        seed_deltas13,
    "exact_parameter_matching": True,
    "new_figures": len({
        r["figure"] for r in FIGMAN13
    }),
    "new_figure_files": len(FIGMAN13),
    "external_data_used": False,
    "internal_test_used": False,
    "human_relabeling_used": False,
    "architectural_novelty_verified": False,
    "independent_superiority_established":
        False,
    "decision": DECISION13,
    "limitations": [
        "Repeatedly examined validation cohort.",
        "Evidence channels have sentence-level "
        "supervision, not verified token-level "
        "sentiment annotations.",
        "The full-versus-evidence-only comparison "
        "isolates the additional prior objective "
        "only at seed 42.",
        "The evidence-only versus matched-control "
        "comparison changes structured composition "
        "and auxiliary supervision jointly.",
        "Class-prior robustness is a hypothesis "
        "until independently evaluated.",
        "Prior-art and annotation-documentation "
        "verification remain pending."
    ]
}

json13(
    AUDIT13 / "stage13_summary.json",
    SUMMARY13
)

# ================================================================
# PERMANENT PRIVATE ARTIFACT BACKUP
# ================================================================

section13("PERMANENT PRIVATE ARTIFACT BACKUP")

for path in [
    PRED13 / "stage13_all_validation.npz",
    PRED13 / "stage13_bootstrap.npz",
    ROOT13 / "stage13_config.json"
]:

    upload13(path)

COMPACT13 = (
    WORK13 / "sentiment_stage13_compact.zip"
)

with zipfile.ZipFile(
    COMPACT13,
    "w",
    compression=zipfile.ZIP_DEFLATED
) as z:

    for folder in [
        TABLE13,
        AUDIT13,
        FIG13,
        PRED13
    ]:

        for path in folder.rglob("*"):

            if path.is_file():

                z.write(
                    path,
                    path.relative_to(ROOT13)
                )

    for path in [
        SOURCE_PATH13,
        ROOT13 / "stage13_config.json"
    ]:

        z.write(path, path.name)

with zipfile.ZipFile(
    COMPACT13
) as z:

    assert z.testzip() is None

upload13(COMPACT13)

# Verify every planned model checkpoint,
# prediction archive and completion marker.

FINAL_ASSETS13 = release_assets13(
    TAG13
)

for result in RESULTS13:

    for digest in [
        result["checkpoint_sha256"],
        result["prediction_sha256"]
    ]:

        assert any(
            a.get("digest")
            == f"sha256:{digest}"
            for a in FINAL_ASSETS13
        )

    completed = [
        a for a in FINAL_ASSETS13
        if a["name"].startswith(
            result["name"] + "_completed_"
        )
    ]

    assert completed

REMOTE_MANIFEST13 = [
    {
        "name": a["name"],
        "asset_id": a["id"],
        "size_bytes": a["size"],
        "digest": a.get("digest"),
        "verified_digest_present":
            str(a.get("digest", "")).startswith(
                "sha256:"
            )
    }
    for a in FINAL_ASSETS13
]

assert all(
    a["verified_digest_present"]
    for a in REMOTE_MANIFEST13
)

json13(
    AUDIT13 / "stage13_remote_manifest.json",
    REMOTE_MANIFEST13
)

upload13(
    AUDIT13 / "stage13_remote_manifest.json"
)

# ================================================================
# FINAL PUBLICATION SYNCHRONIZATION
# ================================================================

section13("FINAL PUBLICATION SYNCHRONIZATION")

FINAL_COMMIT13 = push13(
    "Stage 13: complete CSE-Net training, "
    "statistics and publication figures"
)

for record in FIGMAN13:

    target = BACKUP13 / record["path"]

    assert target.exists()

    assert (
        sha13(target)
        == record["sha256"]
    )

tracked13 = git13(
    "ls-files",
    cwd=REPO13
).splitlines()

INVENTORY13 = {
    fmt: sum(
        path.lower().endswith(
            f".{fmt}"
        )
        for path in tracked13
    )
    for fmt in [
        "png", "pdf", "svg"
    ]
}

SUMMARY13.update({
    "github_synchronized": True,
    "final_public_commit":
        FINAL_COMMIT13,
    "private_release":
        RELEASE13["html_url"],
    "private_assets":
        len(release_assets13(TAG13)),
    "github_image_inventory":
        INVENTORY13,
    "manual_saving_required": False,
    "google_drive_used": False,
    "runtime_minutes":
        (time.time() - START13) / 60
})

# ================================================================
# FINAL REPORT
# ================================================================

section13("FINAL STAGE 13 RESEARCH REPORT")

print("\nALL VALIDATION RESULTS")

print(
    METRICS13.to_string(index=False)
)

print("\nMULTI-SEED SUMMARY")

print(
    SEEDSUMMARY13.to_string(index=False)
)

print("\nPAIRED STATISTICAL COMPARISONS")

print(
    STAT13.to_string(index=False)
)

print("\nCLASSWISE PERFORMANCE")

print(
    CLASSDF13.to_string(index=False)
)

print("\nNEUTRAL BOUNDARY PERFORMANCE")

print(
    BOUNDARY13.to_string(index=False)
)

print("\nLINGUISTIC SUBGROUPS")

print(
    SUBDF13.to_string(index=False)
)

print("\nHISTORICAL DEVELOPMENT REFERENCES")

print(
    HISTDF13.to_string(index=False)
)

print("\nFINAL SUMMARY")

print(
    json.dumps(
        SUMMARY13,
        indent=2,
        ensure_ascii=False
    )
)

print("\nDecision:", DECISION13)

print(
    "GitHub image inventory:",
    INVENTORY13
)

print(
    "Final commit:",
    FINAL_COMMIT13
)

print(
    "Private release:",
    RELEASE13["html_url"]
)

print("GitHub synchronized: True")
print("Manual saving required: NO")
print("All planned checkpoints preserved: YES")

clean_gpu13()

section13("STAGE 13 COMPLETE")