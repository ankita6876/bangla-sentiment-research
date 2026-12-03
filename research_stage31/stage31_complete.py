# ================================================================
# STAGE 30C–31 — SED-NET CONTROLLED END-TO-END PILOT
# STEPS 429–440
#
# ONE COMPLETE CELL
# AUTOMATIC RECOVERY
# SIX CONTROLLED EXPERIMENTS
# RESUMABLE PRIVATE CHECKPOINT BACKUP
# STATISTICAL COMPARISONS
# PUBLICATION FIGURES AND TABLES
# NO GOOGLE DRIVE
# ================================================================

import os
import re
import gc
import ast
import sys
import json
import time
import math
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
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix
)

from scipy.stats import binomtest

from transformers import (
    AutoModel,
    AutoTokenizer,
    AutoConfig,
    get_linear_schedule_with_warmup
)

from huggingface_hub import HfApi

from torch.utils.data import (
    Dataset,
    DataLoader
)

START = time.time()

WORK = Path("/kaggle/working")
ROOT = WORK / "sentiment_research_stage31"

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

TAG = "stage31-sednet-controlled-pilot-v1"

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
    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()

def save_json(path, data):
    Path(path).write_text(
        json.dumps(
            data,
            indent=2,
            ensure_ascii=False,
            default=str
        ),
        encoding="utf-8"
    )

def save_table(df, name):
    df.to_csv(TABLE / f"{name}.csv", index=False)

    (TABLE / f"{name}.tex").write_text(
        df.to_latex(
            index=False,
            float_format="%.6f"
        ),
        encoding="utf-8"
    )

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

# ================================================================
# STEP 429 — ENVIRONMENT AND AUTHENTICATION
# ================================================================

section("STEP 429 — ENVIRONMENT AND AUTHENTICATION")

require(
    torch.cuda.is_available(),
    "Enable GPU acceleration in Kaggle."
)

DEVICE = torch.device("cuda:0")

print("GPU:", torch.cuda.get_device_name(0))
print("PyTorch:", torch.__version__)

print(
    "Free disk GiB:",
    round(shutil.disk_usage(WORK).free / 2**30, 2)
)

try:
    from normalizer import normalize as bn_normalize
except ImportError:
    subprocess.check_call([
        sys.executable, "-m", "pip", "install", "-q",
        "git+https://github.com/csebuetnlp/normalizer"
    ])

    from normalizer import normalize as bn_normalize

TOKEN31 = globals().get("TOKEN30")

if not isinstance(TOKEN31, str) or not TOKEN31:
    TOKEN31 = getpass.getpass(
        "Enter working GitHub token: "
    ).strip()

SESSION31 = requests.Session()

SESSION31.headers.update({
    "Authorization": f"Bearer {TOKEN31}",
    "Accept": "application/vnd.github+json",
    "X-GitHub-Api-Version": "2022-11-28"
})

def api(method, url, **kwargs):
    response = SESSION31.request(
        method, url, timeout=120, **kwargs
    )

    if not response.ok:
        raise RuntimeError(
            f"GitHub HTTP {response.status_code}: "
            + response.text[:300].replace(
                TOKEN31, "[REDACTED]"
            )
        )

    return response

api("GET", "https://api.github.com/user")

require(
    api("GET", API).json()["private"],
    "Artifact repository must be private."
)

print("Authentication: PASS")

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

def get_release(tag):
    return api(
        "GET", f"{API}/releases/tags/{tag}"
    ).json()

def get_assets(tag):
    rel = get_release(tag)

    return paginate(
        f"{API}/releases/{rel['id']}/assets"
    )

def recover(tag, prefix, suffix):
    matches = [
        a for a in get_assets(tag)
        if a["name"].startswith(prefix)
        and a["name"].endswith(suffix)
    ]

    require(
        len(matches) == 1,
        f"Asset lookup not unique: {tag}/{prefix}"
    )

    asset = matches[0]

    digest = asset.get("digest") or ""

    require(
        digest.startswith("sha256:"),
        "Remote SHA256 unavailable."
    )

    expected = digest.split(":", 1)[1]

    directory = REC / tag
    directory.mkdir(exist_ok=True)

    path = directory / asset["name"]

    if path.exists() and sha(path) == expected:
        print("Verified local:", path.name)
        return path

    tmp = path.with_suffix(path.suffix + ".partial")

    with SESSION31.get(
        asset["url"],
        headers={"Accept": "application/octet-stream"},
        stream=True,
        timeout=(30, 900)
    ) as response:

        response.raise_for_status()

        with open(tmp, "wb") as f:
            for chunk in response.iter_content(1048576):
                if chunk:
                    f.write(chunk)

    require(
        tmp.stat().st_size == asset["size"],
        "Downloaded size mismatch."
    )

    require(
        sha(tmp) == expected,
        "Downloaded SHA256 mismatch."
    )

    tmp.replace(path)

    print("Recovered:", path.name)

    return path

# ================================================================
# STEP 430 — PERMANENT BACKUP INITIALIZATION
# ================================================================

section("STEP 430 — PERMANENT BACKUP INITIALIZATION")

existing = SESSION31.get(
    f"{API}/releases/tags/{TAG}",
    timeout=60
)

if existing.status_code == 404:

    RELEASE = api(
        "POST", f"{API}/releases",
        json={
            "tag_name": TAG,
            "name": "Stage 31 SED-Net controlled pilot",
            "draft": False,
            "prerelease": True,
            "body": (
                "Exploratory controlled architecture pilot. "
                "No test or external evaluation."
            )
        }
    ).json()

else:
    existing.raise_for_status()
    RELEASE = existing.json()

REMOTE = {
    a["name"]: a
    for a in paginate(
        f"{API}/releases/{RELEASE['id']}/assets"
    )
}

def upload(path):

    path = Path(path)

    digest = sha(path)

    name = (
        f"{path.stem}_{digest[:12]}"
        f"{path.suffix}"
    )

    if name not in REMOTE:

        with open(path, "rb") as f:

            response = SESSION31.post(
                RELEASE["upload_url"].split("{")[0],
                params={"name": name},
                headers={
                    "Content-Type":
                        "application/octet-stream"
                },
                data=f,
                timeout=(30, 1800)
            )

        response.raise_for_status()

        REMOTE[name] = response.json()

    verified = api(
        "GET", REMOTE[name]["url"]
    ).json()

    require(
        verified["digest"] == f"sha256:{digest}",
        f"Remote hash mismatch: {name}"
    )

    require(
        verified["size"] == path.stat().st_size,
        f"Remote size mismatch: {name}"
    )

    REMOTE[name] = verified

    print("Remote verified:", name)

    return name

source_candidates = [
    s for s in get_ipython().user_ns.get("In", [])
    if isinstance(s, str)
    and "STEP 429 — ENVIRONMENT AND AUTHENTICATION" in s
    and "STEP 440 — FINAL BACKUP" in s
    and len(s) > 12000
]

require(
    bool(source_candidates),
    "Complete execution source unavailable."
)

SOURCE = ROOT / "stage31_complete.py"

SOURCE.write_text(
    source_candidates[-1],
    encoding="utf-8"
)

ast.parse(SOURCE.read_text())

upload(SOURCE)

# ================================================================
# STEP 431 — PREVIOUS IMPLEMENTATION INSPECTION
# ================================================================

section("STEP 431 — PREVIOUS IMPLEMENTATION INSPECTION")

PREVIOUS = recover(
    "stage30ab-architecture-supervision-audit-v1",
    "stage30ab_private_archive_",
    ".zip"
)

PRIOR_DIR = REC / "prior_implementations"
PRIOR_DIR.mkdir(exist_ok=True)

with zipfile.ZipFile(PREVIOUS) as z:

    for member in z.infolist():

        if not member.filename.endswith(".py"):
            continue

        target = PRIOR_DIR / Path(member.filename).name

        target.write_bytes(z.read(member))

prior_rows = []
prior_excerpts = []

patterns = {
    "hierarchical": r"hierarch|subjectivity|polar_head",
    "evidence": r"evidence|rationale",
    "counterfactual": r"counterfactual|intervention",
    "separation": r"orthogonal|disentangl|decorrel",
    "complementary": r"complement|residual",
    "consistency": r"consistency|kl_div",
    "token_gate": r"token_gate|token_mask|token_weight"
}

for path in sorted(PRIOR_DIR.glob("*.py")):

    code = path.read_text(
        encoding="utf-8",
        errors="replace"
    )

    try:
        parsed = ast.parse(code)
    except SyntaxError:
        continue

    for node in ast.walk(parsed):

        if not isinstance(
            node,
            (ast.ClassDef, ast.FunctionDef)
        ):
            continue

        if isinstance(node, ast.ClassDef):
            relevant = any(
                isinstance(x, ast.FunctionDef)
                and x.name == "forward"
                for x in node.body
            )
        else:
            relevant = bool(
                re.search(
                    r"loss|train|objective",
                    node.name,
                    re.I
                )
            )

        if not relevant:
            continue

        segment = ast.get_source_segment(
            code, node
        ) or ""

        detected = [
            name for name, pattern in patterns.items()
            if re.search(pattern, segment, re.I)
        ]

        prior_rows.append({
            "source": path.name,
            "symbol": node.name,
            "line_start": node.lineno,
            "line_end": getattr(
                node, "end_lineno", node.lineno
            ),
            "mechanisms": ", ".join(detected)
        })

        if re.search(
            r"stage8a|stage13|stage25",
            path.name,
            re.I
        ):

            prior_excerpts.append(
                f"\n{'='*80}\n"
                f"{path.name} | {node.name}\n"
                f"{'='*80}\n"
                + segment
            )

PRIOR_DF = pd.DataFrame(prior_rows)

save_table(
    PRIOR_DF,
    "stage31_previous_implementation_inventory"
)

EXCERPTS = AUDIT / "stage31_prior_source_excerpts.txt"

EXCERPTS.write_text(
    "\n".join(prior_excerpts),
    encoding="utf-8"
)

upload(EXCERPTS)

print("Previous symbols inspected:", len(PRIOR_DF))

print(
    "Novelty status: UNVERIFIED — "
    "source inventory is not a semantic novelty review."
)

# ================================================================
# STEP 432 — LOCKED DATA RECOVERY
# ================================================================

section("STEP 432 — LOCKED DATA RECOVERY")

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

        if filename in {
            "seed42_train.csv",
            "seed42_val.csv"
        }:

            (PART / filename).write_bytes(
                z.read(member)
            )

RAW_SHA = (
    "4580950af06bbfbe5bd79e20957b63a2ed"
    "122af2a6a3e685b10576d3f70241c5"
)

raw_candidates = [
    p for p in Path("/kaggle/input").rglob("*.csv")
    if "becs" in p.name.lower()
]

raw_matches = [
    p for p in raw_candidates
    if sha(p) == RAW_SHA
]

require(
    bool(raw_matches),
    "Original BECS dataset unavailable."
)

RAW = pd.read_csv(raw_matches[0])

require(len(RAW) == 15584, "Raw count mismatch.")

LABEL_MAP = {
    "negative": 0,
    "neutral": 1,
    "positive": 2
}

def normalize(text):

    text = unicodedata.normalize("NFC", str(text))

    text = re.sub(
        r"[\u200b\u200c\u200d\u2060\ufeff]",
        "",
        text
    )

    return re.sub(
        r"\s+", " ", text
    ).strip().casefold()

def recover_partition(name):

    df = pd.read_csv(
        PART / f"seed42_{name}.csv"
    ).sort_values(
        "partition_order"
    ).reset_index(drop=True)

    rows = RAW.iloc[
        df.raw_row_id.to_numpy(dtype=int)
    ].reset_index(drop=True)

    df["text_norm"] = rows.Bangla.map(normalize)

    df["model_text"] = df.text_norm.map(
        bn_normalize
    )

    df["label_id"] = (
        rows.Label.astype(str)
        .str.strip()
        .str.lower()
        .map(LABEL_MAP)
    )

    require(
        df.label_id.notna().all(),
        "Unknown label."
    )

    require(
        np.array_equal(
            df.text_norm.map(text_hash).to_numpy(str),
            df.sample_id.to_numpy(str)
        ),
        "Sample hash mismatch."
    )

    archived_labels = (
        df.Label.astype(str)
        .str.strip()
        .str.lower()
    )

    if set(archived_labels).issubset(LABEL_MAP):

        archived_labels = archived_labels.map(
            LABEL_MAP
        ).to_numpy(int)

    else:
        archived_labels = pd.to_numeric(
            archived_labels
        ).to_numpy(int)

    require(
        np.array_equal(
            archived_labels,
            df.label_id.to_numpy(int)
        ),
        "Archived label mismatch."
    )

    return df

TRAIN = recover_partition("train")
VAL = recover_partition("val")

require(len(TRAIN) == 9204, "Train count mismatch.")
require(len(VAL) == 1840, "Val count mismatch.")

require(
    not set(TRAIN.sample_id) & set(VAL.sample_id),
    "Sample leakage detected."
)

require(
    not set(TRAIN.group_id) & set(VAL.group_id),
    "Group leakage detected."
)

require(
    not set(TRAIN.model_text) & set(VAL.model_text),
    "Official normalization overlap."
)

YTR = TRAIN.label_id.to_numpy(dtype=np.int64)
YVA = VAL.label_id.to_numpy(dtype=np.int64)

print("Training samples:", len(TRAIN))
print("Validation samples:", len(VAL))
print("Group leakage: ZERO")
print("Test loaded: NO")

# ================================================================
# STEP 433 — TRAINING-ONLY SUPERVISION AND PROTOCOL
# ================================================================

section("STEP 433 — SUPERVISION AND PROTOCOL")

# Auxiliary labels are derived from the existing
# sentiment classes, not independently annotated
# subjectivity or token-level rationale labels.
#
# Neutral = class 1
# Polar = classes 0 and 2
# Polarity is defined only for polar sentences.

TRAIN["polar_target"] = (
    TRAIN.label_id != 1
).astype(int)

TRAIN["polarity_target"] = (
    TRAIN.label_id == 2
).astype(int)

# Recover reviewed pairs for provenance inspection.
# They are NOT added to this controlled pilot.
# This avoids confounding architecture and new data.

PAIR_PATH = recover(
    "stage24-bicl-locked-supervision-v1",
    "bicl_locked_training_pairs_",
    ".csv"
)

PAIRS = pd.read_csv(PAIR_PATH)

require(
    len(PAIRS) == 177,
    "Locked pair count mismatch."
)

print("Reviewed pairs available:", len(PAIRS))
print("Counterfactual augmentation used: NO")
print("Additional external training data used: NO")

MODEL_ID = "csebuetnlp/banglabert"

REVISION = "9ce791f330578f50da6bc52b54205166fb5d1c8c"

SEED = 42
MAXLEN = 96
MICRO = 16
ACCUM = 2
EPOCHS = 4
LR = 2e-5
HEAD_LR = 1e-4
WD = 0.01
DIM = 128
DROPOUT = 0.15

AUX_WEIGHT = 0.20
SEP_WEIGHT = 0.05
BALANCE_WEIGHT = 0.02
CONSISTENCY_WEIGHT = 0.10

EXPERIMENTS = [
    ("E1_standard", "standard"),
    ("E2_generic", "generic"),
    ("E3_hierarchical", "hierarchical"),
    ("E4_separation_only", "separation_only"),
    ("E5_sednet_full", "full"),
    ("E6_no_separation", "no_separation")
]

PROTOCOL = {
    "stage": 31,
    "model": MODEL_ID,
    "revision": REVISION,
    "seed": SEED,
    "max_length": MAXLEN,
    "microbatch": MICRO,
    "accumulation": ACCUM,
    "effective_batch": MICRO * ACCUM,
    "epochs": EPOCHS,
    "encoder_lr": LR,
    "head_lr": HEAD_LR,
    "weight_decay": WD,
    "hidden_dimension": DIM,
    "dropout": DROPOUT,
    "auxiliary_weight": AUX_WEIGHT,
    "separation_weight": SEP_WEIGHT,
    "balance_weight": BALANCE_WEIGHT,
    "consistency_weight": CONSISTENCY_WEIGHT,
    "experiments": EXPERIMENTS,
    "train_membership_sha256":
        sha(PART / "seed42_train.csv"),
    "validation_membership_sha256":
        sha(PART / "seed42_val.csv"),
    "source_sha256": sha(SOURCE),
    "checkpoint_selection": "fixed_final_epoch",
    "additional_training_data": False,
    "counterfactual_training": False,
    "test_access": False,
    "external_access": False,
    "development_only": True
}

CONFIG_HASH = text_hash(
    json.dumps(PROTOCOL, sort_keys=True)
)

PROTOCOL["config_hash"] = CONFIG_HASH

PROTOCOL_PATH = AUDIT / "stage31_protocol.json"

save_json(PROTOCOL_PATH, PROTOCOL)

upload(PROTOCOL_PATH)

print("Protocol hash:", CONFIG_HASH)

# ================================================================
# STEP 434 — TOKENIZATION AND LEAKAGE AUDIT
# ================================================================

section("STEP 434 — TOKENIZATION")

TOKENIZER = AutoTokenizer.from_pretrained(
    MODEL_ID,
    revision=REVISION
)

def tokenize(texts):

    result = TOKENIZER(
        texts.tolist(),
        truncation=True,
        max_length=MAXLEN,
        padding="max_length",
        return_tensors="pt"
    )

    special_ids = set(
        TOKENIZER.all_special_ids
    )

    ids = result["input_ids"]

    content_mask = result[
        "attention_mask"
    ].bool()

    for token_id in special_ids:

        content_mask &= ids.ne(token_id)

    # Ensure pooling remains defined for
    # unusual special-token-only inputs.

    empty = ~content_mask.any(dim=1)

    if empty.any():

        content_mask[empty] = result[
            "attention_mask"
        ][empty].bool()

    result["content_mask"] = content_mask

    return result

TRTOK = tokenize(TRAIN.model_text)
VATOK = tokenize(VAL.model_text)

def token_hashes(tokens):

    return {
        hashlib.sha256(
            row.numpy().tobytes()
        ).hexdigest()
        for row in tokens["input_ids"]
    }

overlap = (
    token_hashes(TRTOK)
    & token_hashes(VATOK)
)

require(
    not overlap,
    f"Token-level train/val overlap: {len(overlap)}"
)

print("Token-level overlap: ZERO")

class SentimentDataset(Dataset):

    def __init__(self, tokens, labels):

        self.tokens = tokens

        self.labels = torch.tensor(
            labels,
            dtype=torch.long
        )

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):

        row = {
            key: value[index]
            for key, value in self.tokens.items()
        }

        row["labels"] = self.labels[index]

        return row

TRDATA = SentimentDataset(TRTOK, YTR)
VADATA = SentimentDataset(VATOK, YVA)

VAL_LOADER = DataLoader(
    VADATA,
    batch_size=32,
    shuffle=False,
    num_workers=0,
    pin_memory=True
)

# Same sample order across all experiments.

ORDERS = [
    np.random.default_rng(SEED + epoch)
    .permutation(len(TRAIN)).tolist()
    for epoch in range(EPOCHS)
]

# ================================================================
# STEP 435 — SED-NET ARCHITECTURE
# ================================================================

section("STEP 435 — SED-NET ARCHITECTURE")

class SEDNet(nn.Module):

    def __init__(self, mode):

        super().__init__()

        self.mode = mode

        self.encoder = AutoModel.from_pretrained(
            MODEL_ID,
            revision=REVISION
        ).float()

        h = self.encoder.config.hidden_size

        if mode == "standard":

            self.standard_head = nn.Sequential(
                nn.Dropout(DROPOUT),
                nn.Linear(h, 3)
            )

            return

        # Identical main feature dimensions for
        # generic and structured models.

        self.token_project = nn.Sequential(
            nn.Linear(h, DIM),
            nn.LayerNorm(DIM),
            nn.GELU()
        )

        self.global_project = nn.Sequential(
            nn.Linear(h, DIM),
            nn.LayerNorm(DIM),
            nn.GELU()
        )

        self.branch_a = nn.Sequential(
            nn.Linear(DIM, DIM),
            nn.LayerNorm(DIM),
            nn.GELU()
        )

        self.branch_b = nn.Sequential(
            nn.Linear(DIM, DIM),
            nn.LayerNorm(DIM),
            nn.GELU()
        )

        self.token_gate = nn.Sequential(
            nn.Linear(DIM, DIM // 2),
            nn.GELU(),
            nn.Linear(DIM // 2, 1)
        )

        # Shared parameterization; generic models
        # use two unconstrained learned branches.

        self.context_interaction = nn.Sequential(
            nn.Linear(DIM * 2, DIM),
            nn.LayerNorm(DIM),
            nn.GELU()
        )

        self.fusion = nn.Sequential(
            nn.Linear(DIM * 4, DIM),
            nn.LayerNorm(DIM),
            nn.GELU(),
            nn.Dropout(DROPOUT)
        )

        self.sentiment_head = nn.Linear(DIM, 3)

        self.polar_head = nn.Linear(DIM, 2)

        self.polarity_head = nn.Linear(DIM, 2)

    @staticmethod
    def masked_mean(features, weights):

        weights = weights.unsqueeze(-1).float()

        return (
            (features * weights).sum(dim=1)
            / weights.sum(dim=1).clamp_min(1e-6)
        )

    def forward(
        self,
        input_ids,
        attention_mask,
        content_mask,
        token_type_ids=None
    ):

        inputs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask
        }

        if token_type_ids is not None:

            inputs["token_type_ids"] = token_type_ids

        hidden = self.encoder(
            **inputs
        ).last_hidden_state

        cls = hidden[:, 0]

        if self.mode == "standard":

            return {
                "logits": self.standard_head(cls)
            }

        tokens = self.token_project(hidden)

        global_feature = self.global_project(cls)

        mask = content_mask.float()

        gate = torch.sigmoid(
            self.token_gate(tokens).squeeze(-1)
        )

        separated = self.mode in {
            "full",
            "separation_only"
        }

        if separated:

            # Complementary token weighting.
            # These are latent features, not
            # verified human sentiment rationales.

            a = self.masked_mean(
                tokens,
                gate * mask
            )

            b = self.masked_mean(
                tokens,
                (1 - gate) * mask
            )

        else:

            # Unconstrained generic alternative.

            a = self.masked_mean(
                tokens,
                gate * mask
            )

            b = self.masked_mean(
                tokens,
                mask
            )

        a = self.branch_a(a)
        b = self.branch_b(b)

        interaction = self.context_interaction(
            torch.cat([a, b], dim=-1)
        )

        fused = self.fusion(
            torch.cat([
                global_feature,
                a,
                b,
                interaction
            ], dim=-1)
        )

        logits = self.sentiment_head(fused)

        polar_logits = self.polar_head(
            a if separated else fused
        )

        polarity_logits = self.polarity_head(
            interaction if separated else fused
        )

        # Hierarchical probability factorization:
        #
        # P(negative) = P(polar) * P(negative|polar)
        # P(neutral)  = P(neutral)
        # P(positive) = P(polar) * P(positive|polar)

        q = F.softmax(
            polar_logits.float(),
            dim=-1
        )

        r = F.softmax(
            polarity_logits.float(),
            dim=-1
        )

        hierarchical_probs = torch.stack([
            q[:, 1] * r[:, 0],
            q[:, 0],
            q[:, 1] * r[:, 1]
        ], dim=-1)

        return {
            "logits": logits,
            "polar_logits": polar_logits,
            "polarity_logits": polarity_logits,
            "hierarchical_probs": hierarchical_probs,
            "evidence": a,
            "context": b,
            "gate": gate,
            "mask": mask
        }

def compute_loss(output, labels, mode):

    logits = output["logits"].float()

    ce = F.cross_entropy(logits, labels)

    zero = ce.new_zeros(())

    aux = zero
    separation = zero
    balance = zero
    consistency = zero

    if mode in {
        "hierarchical",
        "full",
        "no_separation"
    }:

        polar_target = (labels != 1).long()

        aux = F.cross_entropy(
            output["polar_logits"].float(),
            polar_target
        )

        polar = labels != 1

        if polar.any():

            polarity_target = (
                labels[polar] == 2
            ).long()

            aux = aux + F.cross_entropy(
                output["polarity_logits"][polar].float(),
                polarity_target
            )

        p = F.softmax(logits, dim=-1)

        q = output[
            "hierarchical_probs"
        ].clamp_min(1e-8)

        midpoint = (
            0.5 * (p + q)
        ).clamp_min(1e-8)

        consistency = 0.5 * (
            F.kl_div(
                midpoint.log(),
                p,
                reduction="batchmean"
            )
            + F.kl_div(
                midpoint.log(),
                q,
                reduction="batchmean"
            )
        )

    if mode in {
        "full",
        "separation_only"
    }:

        # Discourage redundant branch features.
        # Orthogonality is not proof of semantic
        # disentanglement.

        separation = (
            F.cosine_similarity(
                output["evidence"].float(),
                output["context"].float(),
                dim=-1
            ).square().mean()
        )

        gate_mean = (
            (
                output["gate"] * output["mask"]
            ).sum(dim=1)
            / output["mask"].sum(
                dim=1
            ).clamp_min(1)
        )

        # Prevent one branch from receiving
        # almost all token weight.

        balance = (
            gate_mean - 0.5
        ).square().mean()

    total = (
        ce
        + AUX_WEIGHT * aux
        + SEP_WEIGHT * separation
        + BALANCE_WEIGHT * balance
        + CONSISTENCY_WEIGHT * consistency
    )

    return total, {
        "ce": float(ce.detach()),
        "auxiliary": float(aux.detach()),
        "separation": float(separation.detach()),
        "balance": float(balance.detach()),
        "consistency": float(consistency.detach())
    }

print("Architecture implementation: READY")
print("Novelty verification: PENDING")

# ================================================================
# STEP 436 — METRICS AND TRAINING ENGINE
# ================================================================

section("STEP 436 — TRAINING ENGINE")

def metrics(labels, probabilities):

    p = np.asarray(
        probabilities,
        dtype=np.float64
    )

    p = np.clip(p, 1e-12, 1)

    p /= p.sum(axis=1, keepdims=True)

    pred = p.argmax(axis=1)

    f1_classes = f1_score(
        labels,
        pred,
        labels=[0, 1, 2],
        average=None,
        zero_division=0
    )

    confidence = p.max(axis=1)

    correct = pred == labels

    ece = 0.0

    for i in range(15):

        lower = i / 15
        upper = (i + 1) / 15

        if i == 14:
            mask = (
                (confidence >= lower)
                & (confidence <= upper)
            )
        else:
            mask = (
                (confidence >= lower)
                & (confidence < upper)
            )

        if mask.any():

            ece += mask.mean() * abs(
                correct[mask].mean()
                - confidence[mask].mean()
            )

    onehot = np.eye(3)[labels]

    return {
        "accuracy": float(
            accuracy_score(labels, pred)
        ),
        "macro_f1": float(
            f1_score(
                labels, pred,
                labels=[0, 1, 2],
                average="macro",
                zero_division=0
            )
        ),
        "macro_precision": float(
            precision_score(
                labels, pred,
                labels=[0, 1, 2],
                average="macro",
                zero_division=0
            )
        ),
        "macro_recall": float(
            recall_score(
                labels, pred,
                labels=[0, 1, 2],
                average="macro",
                zero_division=0
            )
        ),
        "negative_f1": float(f1_classes[0]),
        "neutral_f1": float(f1_classes[1]),
        "positive_f1": float(f1_classes[2]),
        "nll": float(
            -np.log(
                p[np.arange(len(labels)), labels]
            ).mean()
        ),
        "brier": float(
            ((p - onehot)**2).sum(axis=1).mean()
        ),
        "ece": float(ece)
    }

def move_batch(batch):

    return {
        k: v.to(DEVICE, non_blocking=True)
        for k, v in batch.items()
    }

@torch.no_grad()
def evaluate(model):

    model.eval()

    logits = []
    gates = []

    for batch in VAL_LOADER:

        batch = move_batch(batch)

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

        if "gate" in output:

            gates.append(
                output["gate"]
                .float().cpu().numpy()
            )

    logits = np.concatenate(logits)

    probabilities = torch.softmax(
        torch.tensor(logits),
        dim=-1
    ).numpy()

    gate_array = (
        np.concatenate(gates)
        if gates
        else np.empty((len(VAL), 0))
    )

    return (
        logits,
        probabilities,
        gate_array
    )

def verified_remote_asset(name, expected_hash):

    require(
        name in REMOTE,
        f"Remote asset missing: {name}"
    )

    metadata = api(
        "GET", REMOTE[name]["url"]
    ).json()

    require(
        metadata["digest"]
        == f"sha256:{expected_hash}",
        f"Remote digest mismatch: {name}"
    )

def recover_completed(name):

    candidates = [
        asset_name for asset_name in REMOTE
        if asset_name.startswith(
            f"{name}_completed_"
        )
        and asset_name.endswith(".json")
    ]

    valid = []

    for asset_name in candidates:

        meta_path = recover(
            TAG,
            asset_name,
            ".json"
        )

        meta = json.loads(
            meta_path.read_text()
        )

        if meta.get("config_hash") == CONFIG_HASH:

            valid.append(meta)

    if not valid:
        return None

    require(
        len(valid) == 1,
        f"Multiple completed runs: {name}"
    )

    meta = valid[0]

    verified_remote_asset(
        meta["checkpoint_asset"],
        meta["checkpoint_sha256"]
    )

    verified_remote_asset(
        meta["prediction_asset"],
        meta["prediction_sha256"]
    )

    prediction_path = recover(
        TAG,
        meta["prediction_asset"],
        ".npz"
    )

    with np.load(
        prediction_path,
        allow_pickle=False
    ) as z:

        require(
            np.array_equal(
                z["sample_id"].astype(str),
                VAL.sample_id.to_numpy(str)
            ),
            "Recovered prediction IDs mismatch."
        )

        require(
            np.array_equal(z["labels"], YVA),
            "Recovered prediction labels mismatch."
        )

        probs = z["probabilities"].copy()

    result = metrics(YVA, probs)

    require(
        abs(
            result["macro_f1"]
            - meta["result"]["macro_f1"]
        ) < 1e-8,
        "Recovered metric mismatch."
    )

    print("RESUMED:", name)

    return meta, probs

def train_experiment(name, mode):

    recovered = recover_completed(name)

    if recovered is not None:
        return recovered

    set_seed(SEED)

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    run_start = time.time()

    model = SEDNet(mode).to(DEVICE)

    require(
        all(
            p.dtype == torch.float32
            for p in model.parameters()
            if p.requires_grad
        ),
        "Trainable parameters must be FP32."
    )

    encoder_params = list(
        model.encoder.parameters()
    )

    head_params = [
        p for n, p in model.named_parameters()
        if not n.startswith("encoder.")
    ]

    parameter_count = sum(
        p.numel() for p in model.parameters()
    )

    optimizer = torch.optim.AdamW(
        [
            {
                "params": encoder_params,
                "lr": LR
            },
            {
                "params": head_params,
                "lr": HEAD_LR
            }
        ],
        weight_decay=WD
    )

    batches = math.ceil(len(TRAIN) / MICRO)

    total_updates = (
        math.ceil(batches / ACCUM) * EPOCHS
    )

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(
            0.1 * total_updates
        ),
        num_training_steps=total_updates
    )

    scaler = torch.amp.GradScaler("cuda")

    history = []
    successful_updates = 0
    attempted_updates = 0

    for epoch in range(EPOCHS):

        model.train()

        loader = DataLoader(
            TRDATA,
            batch_size=MICRO,
            sampler=ORDERS[epoch],
            num_workers=0,
            pin_memory=True
        )

        optimizer.zero_grad(set_to_none=True)

        losses = []

        for step, batch in enumerate(loader):

            batch = move_batch(batch)

            labels = batch.pop("labels")

            # Correct normalization for the
            # final partial accumulation window.

            window_start = (
                step // ACCUM
            ) * ACCUM

            window_end = min(
                window_start + ACCUM,
                len(loader)
            )

            window_samples = min(
                len(TRAIN) - window_start * MICRO,
                (window_end - window_start) * MICRO
            )

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16
            ):

                output = model(**batch)

                loss, parts = compute_loss(
                    output, labels, mode
                )

            require(
                torch.isfinite(loss).item(),
                f"Nonfinite loss: {name}"
            )

            scaled_loss = (
                loss * len(labels)
                / window_samples
            )

            scaler.scale(
                scaled_loss
            ).backward()

            losses.append({
                "loss": float(loss.detach()),
                **parts
            })

            if (
                (step + 1) % ACCUM == 0
                or step + 1 == len(loader)
            ):

                scaler.unscale_(optimizer)

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0
                )

                old_scale = scaler.get_scale()

                scaler.step(optimizer)
                scaler.update()

                attempted_updates += 1

                if scaler.get_scale() >= old_scale:

                    scheduler.step()
                    successful_updates += 1

                optimizer.zero_grad(
                    set_to_none=True
                )

        logits, probs, gates = evaluate(model)

        result = metrics(YVA, probs)

        epoch_row = {
            "experiment": name,
            "epoch": epoch + 1,
            **pd.DataFrame(losses).mean().to_dict(),
            **result
        }

        history.append(epoch_row)

        print(
            f"{name:24s} | "
            f"epoch {epoch+1}/{EPOCHS} | "
            f"loss={epoch_row['loss']:.4f} | "
            f"F1={result['macro_f1']:.6f} | "
            f"neutral={result['neutral_f1']:.6f}"
        )

    # Fixed final epoch for every model.
    # Validation does not select checkpoints.

    checkpoint_path = CKPT / f"{name}_model.pt"

    state = {
        k: (
            v.detach().cpu().half()
            if v.is_floating_point()
            else v.detach().cpu()
        )
        for k, v in model.state_dict().items()
    }

    torch.save(state, checkpoint_path)

    del state

    # Re-evaluate actual archived weights.

    restored = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(
        restored,
        strict=True
    )

    del restored

    logits, probs, gates = evaluate(model)

    archived_result = metrics(YVA, probs)

    prediction_path = PRED / f"{name}_val.npz"

    np.savez_compressed(
        prediction_path,
        sample_id=VAL.sample_id.to_numpy(str),
        labels=YVA,
        logits=logits,
        probabilities=probs,
        gates=gates
    )

    checkpoint_hash = sha(checkpoint_path)

    prediction_hash = sha(prediction_path)

    checkpoint_asset = upload(checkpoint_path)

    prediction_asset = upload(prediction_path)

    metadata = {
        "experiment": name,
        "mode": mode,
        "config_hash": CONFIG_HASH,
        "seed": SEED,
        "parameters": parameter_count,
        "checkpoint_dtype": "float16",
        "selected_epoch": EPOCHS,
        "attempted_updates": attempted_updates,
        "successful_updates": successful_updates,
        "result": archived_result,
        "history": history,
        "checkpoint_asset": checkpoint_asset,
        "checkpoint_sha256": checkpoint_hash,
        "prediction_asset": prediction_asset,
        "prediction_sha256": prediction_hash,
        "peak_gpu_memory_gib": (
            torch.cuda.max_memory_allocated()
            / 2**30
        ),
        "runtime_minutes": (
            time.time() - run_start
        ) / 60
    }

    meta_path = AUDIT / f"{name}_completed.json"

    save_json(meta_path, metadata)

    upload(meta_path)

    # Remove local large checkpoint only after
    # permanent remote verification.

    checkpoint_path.unlink()

    del model, optimizer, scheduler, scaler

    gc.collect()
    torch.cuda.empty_cache()

    print("COMPLETED AND BACKED UP:", name)

    return metadata, probs

# ================================================================
# STEP 437 — RUN ALL SIX EXPERIMENTS
# ================================================================

section("STEP 437 — SIX CONTROLLED EXPERIMENTS")

RESULTS = []
HISTORY = []
PROBABILITIES = {}
FAILURES = []

for name, mode in EXPERIMENTS:

    section(f"TRAINING — {name}")

    try:

        meta, probs = train_experiment(
            name, mode
        )

        RESULTS.append({
            "experiment": name,
            "mode": mode,
            "parameters": meta["parameters"],
            "runtime_minutes": meta["runtime_minutes"],
            "successful_updates":
                meta["successful_updates"],
            **meta["result"]
        })

        HISTORY.extend(meta["history"])

        PROBABILITIES[name] = probs

    except Exception as exc:

        failure = {
            "experiment": name,
            "error_type": type(exc).__name__,
            "error": str(exc).replace(
                TOKEN31, "[REDACTED]"
            )
        }

        FAILURES.append(failure)

        print("EXPERIMENT FAILED:", failure)

        gc.collect()
        torch.cuda.empty_cache()

    finally:

        failure_path = AUDIT / "stage31_failures.json"

        save_json(failure_path, FAILURES)

        upload(failure_path)

require(
    bool(RESULTS),
    "No experiment completed."
)

RESULT_DF = pd.DataFrame(
    RESULTS
).sort_values(
    "macro_f1",
    ascending=False
)

HISTORY_DF = pd.DataFrame(HISTORY)

save_table(
    RESULT_DF,
    "stage31_model_comparison"
)

save_table(
    HISTORY_DF,
    "stage31_training_history"
)

print(
    RESULT_DF.to_string(index=False)
)

ALIGNED = PRED / "stage31_aligned_validation.npz"

np.savez_compressed(
    ALIGNED,
    sample_id=VAL.sample_id.to_numpy(str),
    labels=YVA,
    group_id=VAL.group_id.to_numpy(),
    model_names=np.array(
        list(PROBABILITIES)
    ),
    probabilities=np.stack(
        list(PROBABILITIES.values()),
        axis=1
    )
)

upload(ALIGNED)

# ================================================================
# STEP 438 — STATISTICAL AND ERROR ANALYSIS
# ================================================================

section("STEP 438 — STATISTICAL COMPARISONS")

# Historical development references are used
# for screening, not independent confirmation.

HISTORICAL_BEST_F1 = 0.8358872128074695

HISTORICAL_BEST = {
    "accuracy": 0.8347826086956522,
    "macro_f1": HISTORICAL_BEST_F1,
    "macro_precision": 0.839377,
    "macro_recall": 0.833086,
    "negative_f1": 0.825593,
    "neutral_f1": 0.813582,
    "positive_f1": 0.868486,
    "nll": 0.433929,
    "brier": 0.245917,
    "ece": 0.027315
}

def macro_f1_fast(y, pred):

    cm = np.bincount(
        3 * y + pred,
        minlength=9
    ).reshape(3, 3)

    denominator = (
        cm.sum(axis=0) + cm.sum(axis=1)
    )

    return float(
        np.divide(
            2 * np.diag(cm),
            denominator,
            out=np.zeros(3, dtype=float),
            where=denominator > 0
        ).mean()
    )

groups = VAL.group_id.to_numpy()

unique_groups = np.unique(groups)

group_members = [
    np.flatnonzero(groups == group)
    for group in unique_groups
]

BOOTSTRAPS = 5000

comparisons = []
bootstrap_arrays = {}

candidate = "E5_sednet_full"

if candidate in PROBABILITIES:

    candidate_pred = PROBABILITIES[
        candidate
    ].argmax(axis=1)

    for reference, ref_probs in PROBABILITIES.items():

        if reference == candidate:
            continue

        reference_pred = ref_probs.argmax(axis=1)

        observed = (
            macro_f1_fast(YVA, candidate_pred)
            - macro_f1_fast(YVA, reference_pred)
        )

        rng = np.random.default_rng(2026)

        distribution = np.empty(
            BOOTSTRAPS,
            dtype=np.float64
        )

        for i in range(BOOTSTRAPS):

            sampled = rng.integers(
                0,
                len(unique_groups),
                len(unique_groups)
            )

            indices = np.concatenate([
                group_members[j]
                for j in sampled
            ])

            distribution[i] = (
                macro_f1_fast(
                    YVA[indices],
                    candidate_pred[indices]
                )
                - macro_f1_fast(
                    YVA[indices],
                    reference_pred[indices]
                )
            )

        lower, upper = np.quantile(
            distribution,
            [0.025, 0.975]
        )

        gained = int((
            (candidate_pred == YVA)
            & (reference_pred != YVA)
        ).sum())

        lost = int((
            (candidate_pred != YVA)
            & (reference_pred == YVA)
        ).sum())

        p_value = (
            binomtest(
                min(gained, lost),
                gained + lost,
                0.5
            ).pvalue
            if gained + lost
            else 1.0
        )

        comparisons.append({
            "candidate": candidate,
            "reference": reference,
            "macro_f1_delta": observed,
            "ci_lower": float(lower),
            "ci_upper": float(upper),
            "gained": gained,
            "lost": lost,
            "mcnemar_p": p_value
        })

        bootstrap_arrays[reference] = distribution

COMPARE_DF = pd.DataFrame(comparisons)

if len(COMPARE_DF):

    p = COMPARE_DF.mcnemar_p.to_numpy()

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

    COMPARE_DF["holm_mcnemar_p"] = adjusted

    save_table(
        COMPARE_DF,
        "stage31_paired_comparisons"
    )

    bootstrap_path = (
        PRED / "stage31_bootstrap.npz"
    )

    np.savez_compressed(
        bootstrap_path,
        **bootstrap_arrays
    )

    upload(bootstrap_path)

    print(COMPARE_DF.to_string(index=False))

error_rows = []
class_rows = []

for name, probs in PROBABILITIES.items():

    pred = probs.argmax(axis=1)

    false_neutral = (
        (YVA != 1) & (pred == 1)
    )

    missed_neutral = (
        (YVA == 1) & (pred != 1)
    )

    reversal = (
        ((YVA == 0) & (pred == 2))
        | ((YVA == 2) & (pred == 0))
    )

    errors = int((pred != YVA).sum())

    error_rows.append({
        "experiment": name,
        "total_errors": errors,
        "false_neutral": int(false_neutral.sum()),
        "missed_neutral": int(missed_neutral.sum()),
        "polarity_reversal": int(reversal.sum()),
        "neutral_related_error_fraction": (
            float(
                (
                    false_neutral.sum()
                    + missed_neutral.sum()
                ) / errors
            )
            if errors else 0.0
        )
    })

    for label, label_name in enumerate(
        ["negative", "neutral", "positive"]
    ):

        mask = YVA == label

        class_rows.append({
            "experiment": name,
            "class": label_name,
            "samples": int(mask.sum()),
            "errors": int(
                (pred[mask] != YVA[mask]).sum()
            ),
            "recall": float(
                (pred[mask] == YVA[mask]).mean()
            )
        })

ERROR_DF = pd.DataFrame(error_rows)

CLASS_DF = pd.DataFrame(class_rows)

save_table(
    ERROR_DF,
    "stage31_error_decomposition"
)

save_table(
    CLASS_DF,
    "stage31_class_error_analysis"
)

all_predictions = np.stack([
    p.argmax(axis=1)
    for p in PROBABILITIES.values()
])

correct_matrix = (
    all_predictions == YVA[None, :]
)

oracle_accuracy = float(
    correct_matrix.any(axis=0).mean()
)

all_wrong = int(
    (~correct_matrix.any(axis=0)).sum()
)

print("Oracle accuracy:", oracle_accuracy)
print("All completed models wrong:", all_wrong)

# ================================================================
# STEP 439 — PUBLICATION FIGURES AND SCIENTIFIC GATE
# ================================================================

section("STEP 439 — FIGURES AND DECISION")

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

# Figure 1 — Main macro-F1 comparison.

fig, ax = plt.subplots(figsize=(9, 5))

ordered = RESULT_DF.sort_values("macro_f1")

colors = [
    "#438A78"
    if name == candidate
    else "#6685A3"
    for name in ordered.experiment
]

bars = ax.barh(
    ordered.experiment,
    ordered.macro_f1 * 100,
    color=colors
)

ax.bar_label(
    bars,
    fmt="%.2f",
    padding=3
)

ax.axvline(
    HISTORICAL_BEST_F1 * 100,
    linestyle="--",
    color="#555555",
    label="Historical best development F1"
)

ax.set_xlim(0, 100)
ax.set_xlabel("Macro-F1 (%)")
ax.legend(frameon=False, loc="lower right")

save_figure(
    fig,
    "stage31_01_macro_f1",
    "Controlled development macro-F1 comparison."
)

# Figure 2 — Class-specific F1.

fig, ax = plt.subplots(figsize=(11, 5))

RESULT_DF.set_index("experiment")[
    [
        "negative_f1",
        "neutral_f1",
        "positive_f1"
    ]
].mul(100).plot.bar(
    ax=ax,
    color=["#B85C5C", "#8C969F", "#438A78"]
)

ax.set_ylabel("F1 (%)")
ax.set_xlabel("")
ax.legend(frameon=False)

plt.setp(
    ax.get_xticklabels(),
    rotation=30,
    ha="right"
)

save_figure(
    fig,
    "stage31_02_class_f1",
    "Class-specific development F1 scores."
)

# Figure 3 — Learning curves.

fig, ax = plt.subplots(figsize=(8, 5))

for name, subset in HISTORY_DF.groupby(
    "experiment"
):

    ax.plot(
        subset.epoch,
        subset.macro_f1 * 100,
        marker="o",
        label=name
    )

ax.set_xticks(range(1, EPOCHS + 1))
ax.set_xlabel("Epoch")
ax.set_ylabel("Development macro-F1 (%)")
ax.legend(frameon=False, fontsize=8)

save_figure(
    fig,
    "stage31_03_learning_curves",
    "Development learning curves; fixed final epoch."
)

# Figure 4 — Calibration.

fig, ax = plt.subplots(figsize=(8, 4))

bars = ax.barh(
    RESULT_DF.experiment,
    RESULT_DF.ece * 100,
    color="#6685A3"
)

ax.bar_label(
    bars,
    fmt="%.2f",
    padding=3
)

ax.set_xlabel("Expected calibration error (%)")

save_figure(
    fig,
    "stage31_04_calibration",
    "Expected calibration error; lower is better."
)

# Figure 5 — Error decomposition.

fig, ax = plt.subplots(figsize=(9, 5))

ERROR_DF.set_index("experiment")[
    [
        "false_neutral",
        "missed_neutral",
        "polarity_reversal"
    ]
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
    "stage31_05_error_decomposition",
    "Neutral-related and polarity-reversal errors."
)

# Figure 6 — Parameter comparison.

fig, ax = plt.subplots(figsize=(8, 4))

bars = ax.barh(
    RESULT_DF.experiment,
    RESULT_DF.parameters / 1e6,
    color="#6685A3"
)

ax.bar_label(
    bars,
    fmt="%.2f",
    padding=3
)

ax.set_xlabel("Parameters (millions)")

save_figure(
    fig,
    "stage31_06_parameters",
    "Total model parameter counts."
)

# Figure 7 — Paired bootstrap confidence intervals.

if len(COMPARE_DF):

    fig, ax = plt.subplots(figsize=(8, 4))

    values = COMPARE_DF.macro_f1_delta.to_numpy()

    lower = COMPARE_DF.ci_lower.to_numpy()
    upper = COMPARE_DF.ci_upper.to_numpy()

    positions = np.arange(len(values))

    ax.errorbar(
        values * 100,
        positions,
        xerr=np.vstack([
            np.maximum(0, values - lower),
            np.maximum(0, upper - values)
        ]) * 100,
        fmt="o",
        color="#438A78",
        capsize=4
    )

    ax.axvline(
        0,
        color="#555555",
        linestyle="--"
    )

    ax.set_yticks(
        positions,
        COMPARE_DF.reference
    )

    ax.set_xlabel(
        "SED-Net macro-F1 difference (percentage points)"
    )

    save_figure(
        fig,
        "stage31_07_bootstrap",
        "Paired group-bootstrap 95% confidence intervals."
    )

# Figure 8 — Proposed architecture confusion matrix.

if candidate in PROBABILITIES:

    cm = confusion_matrix(
        YVA,
        PROBABILITIES[candidate].argmax(axis=1),
        labels=[0, 1, 2]
    )

    fig, ax = plt.subplots(figsize=(5, 4.5))

    image = ax.imshow(
        cm,
        cmap="Blues"
    )

    labels = [
        "Negative",
        "Neutral",
        "Positive"
    ]

    ax.set_xticks(range(3), labels)
    ax.set_yticks(range(3), labels)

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
                    if cm[i, j] > cm.max() / 2
                    else "black"
                )
            )

    fig.colorbar(image, ax=ax)

    save_figure(
        fig,
        "stage31_08_confusion_matrix",
        "Full SED-Net development confusion matrix."
    )

save_json(
    FIG / "figure_captions.json",
    CAPTIONS
)

# Strict development screening.
# This is not a confirmatory hypothesis test.

all_completed = len(RESULTS) == len(EXPERIMENTS)

candidate_result = None
gain_historical = None
gain_controls = None
metric_improvements = {}
gate_pass = False

if candidate in PROBABILITIES:

    candidate_result = metrics(
        YVA,
        PROBABILITIES[candidate]
    )

    control_f1 = max([
        metrics(YVA, p)["macro_f1"]
        for name, p in PROBABILITIES.items()
        if name != candidate
    ], default=1.0)

    gain_controls = (
        candidate_result["macro_f1"]
        - control_f1
    )

    gain_historical = (
        candidate_result["macro_f1"]
        - HISTORICAL_BEST_F1
    )

    lower_better = {"nll", "brier", "ece"}

    for metric, previous in HISTORICAL_BEST.items():

        if metric in lower_better:

            metric_improvements[metric] = (
                candidate_result[metric] < previous
            )

        else:

            metric_improvements[metric] = (
                candidate_result[metric] > previous
            )

    gate_pass = bool(
        all_completed
        and candidate_result["macro_f1"] >= 0.87
        and gain_controls >= 0.02
        and gain_historical >= 0.02
        and all(metric_improvements.values())
        and len(COMPARE_DF) == 5
        and (COMPARE_DF.ci_lower > 0).all()
    )

SUMMARY = {
    "stage": 31,
    "protocol_hash": CONFIG_HASH,
    "experiments_completed": len(RESULTS),
    "experiments_planned": len(EXPERIMENTS),
    "failed_experiments": FAILURES,
    "best_development_model":
        RESULT_DF.iloc[0].experiment,
    "best_development_macro_f1":
        float(RESULT_DF.iloc[0].macro_f1),
    "historical_best_macro_f1":
        HISTORICAL_BEST_F1,
    "proposed_result": candidate_result,
    "proposed_gain_over_historical":
        gain_historical,
    "proposed_gain_over_controls":
        gain_controls,
    "historical_metric_improvements":
        metric_improvements,
    "strict_development_gate": gate_pass,
    "oracle_accuracy": oracle_accuracy,
    "all_models_wrong": all_wrong,
    "new_figures": len(CAPTIONS),
    "novelty_verified": False,
    "independent_confirmation": False,
    "external_training_data_used": False,
    "counterfactual_training_used": False,
    "test_used": False,
    "external_evaluation": False,
    "limitations": [
        "Single training seed.",
        "Repeatedly used development cohort.",
        "Auxiliary labels derived from sentiment classes.",
        "Latent gates are not gold evidence annotations.",
        "Orthogonality does not establish semantic disentanglement.",
        "Generic control has inactive auxiliary heads.",
        "Hierarchical and no-separation controls are equivalent objectives.",
        "Historical metric thresholds include rounded values.",
        "Additional sentiment-specific data acquisition remains pending.",
        "Architectural novelty requires semantic and literature review."
    ],
    "decision": (
        "PROMISING DEVELOPMENT PILOT — CONFIRMATION REQUIRED"
        if gate_pass
        else "STRICT DEVELOPMENT TARGET NOT MET"
    )
}

SUMMARY_PATH = AUDIT / "stage31_final_summary.json"

save_json(SUMMARY_PATH, SUMMARY)

# ================================================================
# STEP 440 — FINAL BACKUP
# ================================================================

section("STEP 440 — FINAL BACKUP")

# Save tokenizer and pinned encoder configuration
# for exact future checkpoint recovery.

TOKEN_DIR = ROOT / "tokenizer_config"

TOKEN_DIR.mkdir(exist_ok=True)

TOKENIZER.save_pretrained(TOKEN_DIR)

AutoConfig.from_pretrained(
    MODEL_ID,
    revision=REVISION
).save_pretrained(TOKEN_DIR)

ARCHIVE = ROOT / "stage31_private_archive.zip"

with zipfile.ZipFile(
    ARCHIVE,
    "w",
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

# Public backup contains aggregate results only.
# No raw sentences, sample-level predictions,
# private annotations, or model weights.

LOCAL = WORK / "sentiment_stage31_github"

ASKPASS = ROOT / "git_askpass.sh"

ASKPASS.write_text(
    '#!/bin/sh\n'
    'case "$1" in\n'
    '*Username*) echo "x-access-token" ;;\n'
    '*) echo "$GITHUB_STAGE31_TOKEN" ;;\n'
    'esac\n'
)

ASKPASS.chmod(0o700)

env = os.environ.copy()

env.update({
    "GIT_ASKPASS": str(ASKPASS),
    "GIT_TERMINAL_PROMPT": "0",
    "GITHUB_STAGE31_TOKEN": TOKEN31
})

def git(args, cwd=None):

    result = subprocess.run(
        ["git"] + args,
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True
    )

    if result.returncode != 0:

        raise RuntimeError(
            result.stderr.replace(
                TOKEN31, "[REDACTED]"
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
            "pull", "--ff-only",
            "origin", BRANCH
        ], cwd=LOCAL)

    DEST = LOCAL / "research_stage31"

    DEST.mkdir(
        parents=True,
        exist_ok=True
    )

    for folder in [TABLE, FIG]:

        shutil.copytree(
            folder,
            DEST / folder.name,
            dirs_exist_ok=True
        )

    shutil.copy2(
        SOURCE,
        DEST / SOURCE.name
    )

    shutil.copy2(
        PROTOCOL_PATH,
        DEST / PROTOCOL_PATH.name
    )

    save_json(
        DEST / "stage31_final_summary.json",
        SUMMARY
    )

    git([
        "config", "user.name", "Research"
    ], cwd=LOCAL)

    git([
        "config", "user.email",
        "research@users.noreply.github.com"
    ], cwd=LOCAL)

    git([
        "add", "research_stage31"
    ], cwd=LOCAL)

    if git(
        ["status", "--porcelain"],
        cwd=LOCAL
    ):

        git([
            "commit", "-m",
            "research: stage31 controlled SED-Net pilot"
        ], cwd=LOCAL)

        git([
            "push", "origin", BRANCH
        ], cwd=LOCAL)

    local_commit = git(
        ["rev-parse", "HEAD"],
        cwd=LOCAL
    )

    remote_commit = git([
        "ls-remote",
        "origin",
        f"refs/heads/{BRANCH}"
    ], cwd=LOCAL).split()[0]

    require(
        local_commit == remote_commit,
        "Remote commit mismatch."
    )

    SUMMARY["github_synchronized"] = True

    SUMMARY["public_commit"] = local_commit

    SUMMARY["figure_inventory"] = {
        ext: len(
            list(LOCAL.rglob(f"*.{ext}"))
        )
        for ext in ["png", "pdf", "svg"]
    }

except Exception as exc:

    SUMMARY["github_synchronized"] = False

    SUMMARY["public_backup_error"] = (
        str(exc).replace(
            TOKEN31, "[REDACTED]"
        )
    )

    print(
        "Public backup warning:",
        SUMMARY["public_backup_error"]
    )

finally:

    ASKPASS.unlink(missing_ok=True)

    env.pop(
        "GITHUB_STAGE31_TOKEN",
        None
    )

SUMMARY["private_release"] = RELEASE["html_url"]

SUMMARY["runtime_minutes"] = (
    time.time() - START
) / 60

SUMMARY["google_drive_used"] = False
SUMMARY["manual_saving_required"] = False

save_json(SUMMARY_PATH, SUMMARY)

upload(SUMMARY_PATH)

manifest = paginate(
    f"{API}/releases/{RELEASE['id']}/assets"
)

MANIFEST_PATH = (
    AUDIT / "stage31_remote_manifest.json"
)

save_json(
    MANIFEST_PATH,
    [
        {
            "name": a["name"],
            "size": a["size"],
            "digest": a.get("digest")
        }
        for a in manifest
    ]
)

upload(MANIFEST_PATH)

section("FINAL STAGE 31 REPORT")

print("\nMODEL COMPARISON")
print(RESULT_DF.to_string(index=False))

print("\nSTATISTICAL COMPARISONS")
print(COMPARE_DF.to_string(index=False))

print("\nERROR DECOMPOSITION")
print(ERROR_DF.to_string(index=False))

print("\nFINAL SUMMARY")
print(
    json.dumps(
        SUMMARY,
        indent=2,
        default=str
    )
)

print(
    "\nVerified private assets:",
    len(paginate(
        f"{API}/releases/{RELEASE['id']}/assets"
    ))
)

print("Private release:", RELEASE["html_url"])

print("Google Drive: NO")
print("Manual saving: NO")

if all_completed:

    section("STAGE 31 COMPLETE")

else:

    section(
        "STAGE 31 PARTIALLY COMPLETE — "
        "RERUN IDENTICAL CELL TO RESUME"
    )