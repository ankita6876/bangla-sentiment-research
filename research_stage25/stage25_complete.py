# ================================================================
# STAGE 25 — BICL-NET CONTROLLED GPU PILOT
# STEPS 355–365
# ================================================================

import os
import sys
import io
import re
import gc
import json
import time
import math
import random
import hashlib
import zipfile
import getpass
import shutil
import subprocess
import unicodedata
import base64

from pathlib import Path

import requests
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_recall_fscore_support,
    confusion_matrix,
    log_loss
)

from scipy.special import softmax
from scipy.stats import binomtest

import matplotlib.pyplot as plt

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup
)

START = time.time()

WORK = Path("/kaggle/working")
INPUT = Path("/kaggle/input")

ROOT = WORK / "sentiment_research_stage25"

REC = ROOT / "recovered"
MODELS = ROOT / "checkpoints"
PRED = ROOT / "private_predictions"
TABLES = ROOT / "tables"
AUDIT = ROOT / "audit"
FIGURES = ROOT / "figures"

for folder in [
    REC, MODELS, PRED,
    TABLES, AUDIT, FIGURES
]:
    folder.mkdir(parents=True, exist_ok=True)

for fmt in ["png", "pdf", "svg"]:
    (FIGURES / fmt).mkdir(exist_ok=True)

OWNER = "ankita6876"
PUBLIC_REPO = "bangla-sentiment-research"
PRIVATE_REPO = "bangla-sentiment-research-artifacts"

BRANCH = "research/reconstruction-20261127-080232"

PREVIOUS_COMMIT = (
    "e97d86a3a7fe7a11971b1d030e0a7a7fbc10cfcb"
)

OLD_TAG = "stage24-bicl-locked-supervision-v1"
NEW_TAG = "stage25-bicl-controlled-pilot-v1"

RAW_SHA = (
    "4580950af06bbfbe5bd79e20957b63a2e"
    "d122af2a6a3e685b10576d3f70241c5"
)

LABELS = ["Negative", "Neutral", "Positive"]

LABEL_MAP = {
    label: i for i, label in enumerate(LABELS)
}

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
        for chunk in iter(
            lambda: f.read(1048576), b""
        ):
            h.update(chunk)

    return h.hexdigest()

def text_hash(text):
    return hashlib.sha256(
        str(text).encode("utf-8")
    ).hexdigest()

def normalize(text):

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

def save_json(path, data):

    path.write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            indent=2,
            default=str
        ),
        encoding="utf-8"
    )

def table(name, data):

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

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# ================================================================
# STEP 355 — GPU AND SOFTWARE AUDIT
# ================================================================

section("STEP 355 — GPU AND SOFTWARE AUDIT")

require(
    torch.cuda.is_available(),
    "Enable a Kaggle GPU accelerator."
)

DEVICE = torch.device("cuda:0")

print("PyTorch:", torch.__version__)
print("GPU count:", torch.cuda.device_count())

for i in range(torch.cuda.device_count()):

    print(
        i,
        torch.cuda.get_device_name(i),
        round(
            torch.cuda.get_device_properties(i)
            .total_memory / 1024**3,
            2
        ),
        "GiB"
    )

try:
    from normalizer import normalize as bn_normalize

except ImportError:

    subprocess.check_call([
        sys.executable,
        "-m", "pip", "install", "-q",
        "git+https://github.com/csebuetnlp/normalizer"
    ])

    from normalizer import normalize as bn_normalize

# ================================================================
# STEP 356 — VERIFIED GITHUB RECOVERY
# ================================================================

section("STEP 356 — VERIFIED GITHUB RECOVERY")

TOKEN = getpass.getpass(
    "Enter your GitHub token: "
).strip()

require(bool(TOKEN), "Empty GitHub token.")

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
        method, url, timeout=120, **kwargs
    )

    if not response.ok:

        raise RuntimeError(
            f"GitHub HTTP {response.status_code}: "
            + response.text[:400].replace(
                TOKEN, "[REDACTED]"
            )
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

def paginate(url):

    result = []
    page = 1

    while True:

        batch = api(
            "GET", url,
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

def release_assets(tag):

    release = api(
        "GET",
        f"{PRIVAPI}/releases/tags/{tag}"
    ).json()

    return paginate(
        f"{PRIVAPI}/releases/"
        f"{release['id']}/assets"
    )

def download_asset(asset):

    path = REC / asset["name"]

    digest = asset.get("digest", "")

    require(
        digest.startswith("sha256:"),
        "Remote SHA256 unavailable."
    )

    expected = digest.split(":", 1)[1]

    if not (
        path.exists()
        and sha(path) == expected
        and path.stat().st_size == asset["size"]
    ):

        response = SESSION.get(
            asset["url"],
            headers={
                "Accept": "application/octet-stream"
            },
            stream=True,
            timeout=1200
        )

        response.raise_for_status()

        with open(path, "wb") as f:

            for chunk in response.iter_content(
                1048576
            ):
                if chunk:
                    f.write(chunk)

    require(
        sha(path) == expected,
        f"SHA256 mismatch: {path.name}"
    )

    require(
        path.stat().st_size == asset["size"],
        "Remote asset size mismatch."
    )

    print("Recovered:", path.name)

    return path

def recover(tag, prefix, suffix):

    matches = [
        a for a in release_assets(tag)
        if a["name"].startswith(prefix)
        and a["name"].endswith(suffix)
    ]

    require(
        len(matches) == 1,
        f"Missing or ambiguous asset: {prefix}"
    )

    return download_asset(matches[0])

PAIR_PATH = recover(
    OLD_TAG,
    "bicl_locked_training_pairs_",
    ".csv"
)

SUPERVISION_PATH = recover(
    OLD_TAG,
    "bicl_locked_supervision_",
    ".npz"
)

PROTOCOL_PATH = recover(
    OLD_TAG,
    "bicl_locked_protocol_",
    ".json"
)

BASE_PACKAGE = recover(
    "stage6b-locked-baselines-v1",
    "stage6b_reproducibility_package",
    ".zip"
)

PROTOCOL = json.loads(
    PROTOCOL_PATH.read_text()
)

require(
    PROTOCOL["pilot_quantity_gate_pass"],
    "Stage 24 quantity gate not passed."
)

require(
    sha(PAIR_PATH)
    == PROTOCOL["locked_pairs_sha256"],
    "Locked pair hash mismatch."
)

require(
    sha(SUPERVISION_PATH)
    == PROTOCOL["locked_supervision_sha256"],
    "Locked supervision hash mismatch."
)

PAIRS = pd.read_csv(PAIR_PATH)

require(len(PAIRS) == 177, "Pair count mismatch.")

require(
    PAIRS.pair_id.is_unique,
    "Duplicate pair IDs."
)

require(
    PAIRS.candidate_text_hash.is_unique,
    "Duplicate generated targets."
)

with np.load(
    SUPERVISION_PATH,
    allow_pickle=False
) as locked:

    for key, column in [
        ("pair_id", "pair_id"),
        ("source_id", "source_id"),
        ("candidate_hash", "candidate_text_hash"),
        ("source_label", "human_source_label"),
        ("target_label", "human_target_label"),
        ("boundary_mask", "boundary_mask"),
        ("consistency_mask", "consistency_mask")
    ]:

        require(
            np.array_equal(
                locked[key].astype(str),
                PAIRS[column].to_numpy().astype(str)
            ),
            f"Supervision mismatch: {key}"
        )

    require(
        np.allclose(
            locked["weight"],
            PAIRS.combined_weight
        ),
        "Pair weights mismatch."
    )

print("Locked supervision integrity: PASS")

# ================================================================
# STEP 357 — EXACT TRAINING AND VALIDATION RECOVERY
# ================================================================

section("STEP 357 — LOCKED PARTITIONS")

def zip_member(path, suffix):

    with zipfile.ZipFile(path) as z:

        matches = [
            name for name in z.namelist()
            if name.endswith(suffix)
        ]

        require(
            len(matches) == 1,
            f"Missing partition: {suffix}"
        )

        return z.read(matches[0])

raw_paths = [
    p for p in INPUT.rglob("BECS Dataset.csv")
    if sha(p) == RAW_SHA
]

require(
    bool(raw_paths),
    "Original verified BECS dataset not found."
)

RAW = pd.read_csv(raw_paths[0])

def label_id(value):

    value = str(value).strip()

    if value in ["0", "1", "2"]:
        return int(value)

    if value in ["0.0", "1.0", "2.0"]:
        return int(float(value))

    return LABEL_MAP.get(value.title(), -1)

DATA = {}

# Do not recover or evaluate the test labels.

for split in ["train", "val"]:

    membership = pd.read_csv(
        io.BytesIO(
            zip_member(
                BASE_PACKAGE,
                f"partitions/seed42_{split}.csv"
            )
        ),
        dtype={"sample_id": str}
    )

    frame = membership.copy()

    frame["text_norm"] = RAW.iloc[
        frame.raw_row_id.to_numpy(dtype=int)
    ].Bangla.map(normalize).to_numpy()

    require(
        np.array_equal(
            frame.text_norm.map(text_hash),
            frame.sample_id
        ),
        f"Membership mismatch: {split}"
    )

    frame["label_id"] = frame.Label.map(label_id)

    require(
        frame.label_id.isin([0, 1, 2]).all(),
        "Invalid sentiment labels."
    )

    frame["model_text"] = (
        frame.text_norm.map(bn_normalize)
    )

    DATA[split] = frame.reset_index(drop=True)

TRAIN = DATA["train"]
VAL = DATA["val"]

require(len(TRAIN) == 9204, "Train count mismatch.")
require(len(VAL) == 1840, "Val count mismatch.")

require(
    not set(TRAIN.sample_id)
    .intersection(VAL.sample_id),
    "Train-validation overlap."
)

require(
    not set(TRAIN.group_id)
    .intersection(VAL.group_id),
    "Train-validation group overlap."
)

require(
    set(PAIRS.source_id).issubset(
        set(TRAIN.sample_id)
    ),
    "Counterfactual source outside training."
)

require(
    np.array_equal(
        PAIRS.source_text.map(normalize).map(text_hash),
        PAIRS.source_id
    ),
    "Source text integrity failed."
)

require(
    np.array_equal(
        PAIRS.candidate_text.map(normalize).map(text_hash),
        PAIRS.candidate_text_hash
    ),
    "Candidate text integrity failed."
)

PAIRS["source_model_text"] = (
    PAIRS.source_text.map(normalize).map(bn_normalize)
)

PAIRS["candidate_model_text"] = (
    PAIRS.candidate_text.map(normalize).map(bn_normalize)
)

train_label_lookup = dict(
    zip(TRAIN.sample_id, TRAIN.label_id)
)

require(
    np.array_equal(
        PAIRS.source_id.map(train_label_lookup),
        PAIRS.human_source_label
    ),
    "Counterfactual source label mismatch."
)

require(
    not set(PAIRS.candidate_model_text)
    .intersection(VAL.model_text),
    "Official-normalizer validation overlap."
)

print("Training:", len(TRAIN))
print("Validation:", len(VAL))
print("Counterfactual pairs:", len(PAIRS))
print("Test evaluation: NOT PERFORMED")

del RAW
gc.collect()

# ================================================================
# STEP 358 — LOCKED CONFIGURATION AND TOKENIZATION
# ================================================================

section("STEP 358 — LOCKED CONFIGURATION")

C = PROTOCOL["training_config"]

SEED = int(C["screening_seed"])
MAX_LEN = int(C["max_length"])
EPOCHS = int(C["epochs"])
MICRO = int(C["microbatch"])
ACCUM = int(C["gradient_accumulation"])
PAIR_BATCH = int(C["auxiliary_pairs_per_microbatch"])
LR = float(C["encoder_lr"])
WD = float(C["weight_decay"])
WARMUP = float(C["warmup_ratio"])
CLIP = float(C["gradient_clip"])

MODEL_NAME = PROTOCOL["backbone"]

ALPHA = float(PROTOCOL["loss"]["alpha"])
LAMBDA_B = float(PROTOCOL["loss"]["lambda_boundary"])
LAMBDA_C = float(PROTOCOL["loss"]["lambda_consistency"])
MARGIN = float(PROTOCOL["loss"]["margin"])

EXPERIMENTS = {
    "E1": "standard",
    "E2": "source_replay",
    "E3": "counterfactual_ce",
    "E4": "boundary",
    "E5": "consistency",
    "E6": "bicl_full"
}

TOKENIZER = AutoTokenizer.from_pretrained(
    MODEL_NAME
)

def encode(texts):

    return TOKENIZER(
        list(texts),
        max_length=MAX_LEN,
        padding="max_length",
        truncation=True,
        return_tensors="pt"
    )

TRAIN_ENC = encode(TRAIN.model_text)
VAL_ENC = encode(VAL.model_text)

SRC_ENC = encode(PAIRS.source_model_text)
CF_ENC = encode(PAIRS.candidate_model_text)

YTR = torch.tensor(
    TRAIN.label_id.to_numpy(),
    dtype=torch.long
)

YVA = torch.tensor(
    VAL.label_id.to_numpy(),
    dtype=torch.long
)

YS = torch.tensor(
    PAIRS.human_source_label.to_numpy(),
    dtype=torch.long
)

YC = torch.tensor(
    PAIRS.human_target_label.to_numpy(),
    dtype=torch.long
)

WEIGHTS = torch.tensor(
    PAIRS.combined_weight.to_numpy(),
    dtype=torch.float32
)

def token_key(enc, i):

    return tuple(
        enc["input_ids"][i].tolist()
    )

val_token_keys = {
    token_key(VAL_ENC, i)
    for i in range(len(VAL))
}

require(
    not any(
        token_key(CF_ENC, i) in val_token_keys
        for i in range(len(PAIRS))
    ),
    "Counterfactual token-level validation overlap."
)

collapsed = [
    i for i in range(len(PAIRS))
    if YS[i] != YC[i]
    and token_key(SRC_ENC, i)
    == token_key(CF_ENC, i)
]

require(
    not collapsed,
    "Label-changing pair collapsed after tokenization."
)

require(
    torch.isfinite(WEIGHTS).all().item(),
    "Nonfinite pair weights."
)

require(
    (WEIGHTS > 0).all().item(),
    "Nonpositive pair weights."
)

# Fixed schedules shared across all experiments.

rng = np.random.default_rng(SEED)

SCHEDULE = []

for epoch in range(EPOCHS):

    original_order = rng.permutation(len(TRAIN))

    batches = [
        original_order[i:i+MICRO]
        for i in range(
            0, len(original_order), MICRO
        )
    ]

    pair_order = []

    while len(pair_order) < len(batches)*PAIR_BATCH:

        pair_order.extend(
            rng.permutation(len(PAIRS)).tolist()
        )

    pair_order = np.asarray(
        pair_order[:len(batches)*PAIR_BATCH]
    ).reshape(-1, PAIR_BATCH)

    SCHEDULE.append(
        (batches, pair_order)
    )

CONFIG = {
    "protocol_sha256": sha(PROTOCOL_PATH),
    "pair_sha256": sha(PAIR_PATH),
    "seed": SEED,
    "backbone": MODEL_NAME,
    "epochs": EPOCHS,
    "max_length": MAX_LEN,
    "microbatch": MICRO,
    "gradient_accumulation": ACCUM,
    "pair_batch": PAIR_BATCH,
    "lr": LR,
    "weight_decay": WD,
    "warmup": WARMUP,
    "gradient_clip": CLIP,
    "alpha": ALPHA,
    "lambda_boundary": LAMBDA_B,
    "lambda_consistency": LAMBDA_C,
    "margin": MARGIN,
    "experiments": EXPERIMENTS,
    "checkpoint_dtype": "float32",
    "torch_version": torch.__version__,
    "transformers_version": __import__(
        "transformers"
    ).__version__,
    "gpu": torch.cuda.get_device_name(0)
}

CONFIG_HASH = text_hash(
    json.dumps(CONFIG, sort_keys=True)
)

save_json(
    AUDIT / "stage25_config.json",
    CONFIG
)

print(json.dumps(CONFIG, indent=2))

# ================================================================
# STEP 359 — PRIVATE CHECKPOINT VAULT
# ================================================================

section("STEP 359 — PRIVATE CHECKPOINT VAULT")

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
            "name": "Stage 25 BICL Controlled Pilot",
            "draft": False,
            "prerelease": False
        }
    ).json()

else:

    response.raise_for_status()
    RELEASE = response.json()

REMOTE_RECORDS = {}

def current_assets():

    return paginate(
        f"{PRIVAPI}/releases/"
        f"{RELEASE['id']}/assets"
    )

def upload(path):

    digest = sha(path)

    name = (
        f"{path.stem}_{digest[:12]}"
        f"{path.suffix}"
    )

    existing = [
        a for a in current_assets()
        if a["name"] == name
    ]

    if existing:

        asset = existing[0]

    else:

        with open(path, "rb") as f:

            response = SESSION.post(
                RELEASE["upload_url"].split("{")[0],
                params={"name": name},
                headers={
                    "Content-Type":
                        "application/octet-stream"
                },
                data=f,
                timeout=1800
            )

        response.raise_for_status()
        asset = response.json()

    remote = api(
        "GET",
        f"{PRIVAPI}/releases/assets/{asset['id']}"
    ).json()

    require(
        remote.get("digest") == "sha256:" + digest,
        "Remote checkpoint SHA256 mismatch."
    )

    require(
        remote["size"] == path.stat().st_size,
        "Remote checkpoint size mismatch."
    )

    REMOTE_RECORDS[name] = {
        "name": name,
        "asset_id": remote["id"],
        "sha256": digest,
        "size_bytes": remote["size"]
    }

    print("Remote verified:", name)

    return name

# Preserve source before expensive training.

history = get_ipython().user_ns.get("In", [])

source_candidates = [
    cell for cell in history
    if "STAGE 25 — BICL-NET CONTROLLED GPU PILOT" in cell
    and "STEP 365" in cell
    and len(cell) > 10000
]

require(
    bool(source_candidates),
    "Executed source recovery failed."
)

SOURCE = ROOT / "stage25_complete.py"

SOURCE.write_text(
    source_candidates[-1],
    encoding="utf-8"
)

require(
    TOKEN not in SOURCE.read_text(),
    "Credential detected in source."
)

upload(SOURCE)
upload(AUDIT / "stage25_config.json")

# ================================================================
# STEP 360 — PROPOSED BICL LOSS IMPLEMENTATION
# ================================================================

section("STEP 360 — BICL OBJECTIVES")

def batch_inputs(enc, idx):

    return {
        k: v[idx].to(DEVICE)
        for k, v in enc.items()
    }

def weighted_mean(values, weights):

    return (
        (values * weights).sum()
        / weights.sum().clamp_min(1e-8)
    )

def masked_weighted_mean(values, weights, mask):

    if not mask.any():

        return values.sum() * 0.0

    return weighted_mean(
        values[mask],
        weights[mask]
    )

def bicl_auxiliary(zs, zc, ys, yc, weights):

    zs = zs.float()
    zc = zc.float()

    cf_ce = weighted_mean(
        F.cross_entropy(
            zc, yc, reduction="none"
        ),
        weights
    )

    changed = ys != yc
    preserved = ys == yc

    rows = torch.arange(
        len(ys), device=ys.device
    )

    original_gap = (
        zs[rows, ys] - zs[rows, yc]
    )

    counterfactual_gap = (
        zc[rows, ys] - zc[rows, yc]
    )

    boundary_per_pair = (
        F.relu(MARGIN-original_gap)
        + F.relu(MARGIN+counterfactual_gap)
    )

    boundary = masked_weighted_mean(
        boundary_per_pair,
        weights,
        changed
    )

    ps = F.softmax(zs, dim=-1)
    pc = F.softmax(zc, dim=-1)

    mixture = .5 * (ps + pc)

    log_mix = mixture.clamp_min(1e-8).log()

    jsd = .5 * (
        (
            ps * (
                ps.clamp_min(1e-8).log()
                - log_mix
            )
        ).sum(dim=-1)
        +
        (
            pc * (
                pc.clamp_min(1e-8).log()
                - log_mix
            )
        ).sum(dim=-1)
    )

    consistency = masked_weighted_mean(
        jsd,
        weights,
        preserved
    )

    return cf_ce, boundary, consistency

# Numerical smoke tests.

zs = torch.tensor(
    [[3., 0., -1.], [0., 1., 3.]],
    requires_grad=True
)

zc = torch.tensor(
    [[0., 3., -1.], [0., 1., 3.]],
    requires_grad=True
)

ys = torch.tensor([0, 2])
yc = torch.tensor([1, 2])

ce, b, c = bicl_auxiliary(
    zs, zc, ys, yc, torch.ones(2)
)

require(
    abs(b.item()) < 1e-7,
    "Boundary smoke test failed."
)

require(
    abs(c.item()) < 1e-7,
    "Consistency smoke test failed."
)

(ce + b + c).backward()

require(
    torch.isfinite(zc.grad).all().item(),
    "Loss gradient smoke test failed."
)

print("Boundary objective: PASS")
print("Consistency objective: PASS")
print("Gradient smoke test: PASS")

# ================================================================
# STEP 361 — MODEL TRAINING AND EVALUATION ENGINE
# ================================================================

section("STEP 361 — TRAINING ENGINE")

def metrics(labels, probabilities):

    probabilities = np.asarray(
        probabilities, dtype=np.float64
    )

    probabilities /= probabilities.sum(
        axis=1, keepdims=True
    )

    pred = probabilities.argmax(axis=1)

    precision, recall, f1, support = (
        precision_recall_fscore_support(
            labels,
            pred,
            labels=[0, 1, 2],
            zero_division=0
        )
    )

    confidence = probabilities.max(axis=1)

    correct = pred == labels

    ece = 0.0

    for lo, hi in zip(
        np.linspace(0, 1, 16)[:-1],
        np.linspace(0, 1, 16)[1:]
    ):

        mask = (
            (confidence > lo)
            & (confidence <= hi)
        )

        if mask.any():

            ece += mask.mean() * abs(
                correct[mask].mean()
                - confidence[mask].mean()
            )

    return {
        "accuracy": float(
            accuracy_score(labels, pred)
        ),
        "macro_f1": float(
            f1_score(
                labels,
                pred,
                labels=[0, 1, 2],
                average="macro",
                zero_division=0
            )
        ),
        "negative_f1": float(f1[0]),
        "neutral_f1": float(f1[1]),
        "positive_f1": float(f1[2]),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "nll": float(
            log_loss(
                labels,
                probabilities,
                labels=[0, 1, 2]
            )
        ),
        "brier": float(
            np.mean(
                np.sum(
                    (
                        probabilities
                        - np.eye(3)[labels]
                    )**2,
                    axis=1
                )
            )
        ),
        "ece": float(ece)
    }

@torch.no_grad()
def evaluate(model):

    model.eval()

    outputs = []

    for start in range(0, len(VAL), 64):

        idx = np.arange(
            start,
            min(start+64, len(VAL))
        )

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16
        ):

            logits = model(
                **batch_inputs(VAL_ENC, idx)
            ).logits

        outputs.append(
            logits.float().cpu().numpy()
        )

    logits = np.concatenate(outputs)

    require(
        np.isfinite(logits).all(),
        "Nonfinite validation logits."
    )

    probabilities = softmax(
        logits.astype(np.float64),
        axis=1
    )

    return (
        logits,
        probabilities,
        metrics(YVA.numpy(), probabilities)
    )

def recover_completed(exp):

    candidates = [
        a for a in current_assets()
        if a["name"].startswith(
            f"{exp}_seed{SEED}_completed_"
        )
        and a["name"].endswith(".json")
    ]

    for asset in candidates:

        meta_path = download_asset(asset)

        meta = json.loads(
            meta_path.read_text()
        )

        if meta.get("config_hash") != CONFIG_HASH:
            continue

        assets = {
            a["name"]: a
            for a in current_assets()
        }

        for key in [
            "checkpoint_asset",
            "prediction_asset"
        ]:

            require(
                meta[key] in assets,
                f"Missing completed asset: {key}"
            )

        checkpoint_asset = assets[
            meta["checkpoint_asset"]
        ]

        require(
            checkpoint_asset.get("digest")
            == "sha256:" + meta["checkpoint_sha256"],
            "Recovered checkpoint digest mismatch."
        )

        pred_path = download_asset(
            assets[meta["prediction_asset"]]
        )

        require(
            sha(pred_path)
            == meta["prediction_sha256"],
            "Recovered prediction hash mismatch."
        )

        local_pred = PRED / (
            f"{exp}_seed{SEED}_val.npz"
        )

        shutil.copy2(pred_path, local_pred)

        with np.load(
            local_pred, allow_pickle=False
        ) as p:

            require(
                np.array_equal(
                    p["sample_id"],
                    VAL.sample_id.to_numpy(dtype=str)
                ),
                "Recovered prediction alignment failed."
            )

            require(
                np.array_equal(
                    p["labels"],
                    YVA.numpy()
                ),
                "Recovered label alignment failed."
            )

        for remote in [
            asset,
            checkpoint_asset,
            assets[meta["prediction_asset"]]
        ]:

            REMOTE_RECORDS[remote["name"]] = {
                "name": remote["name"],
                "asset_id": remote["id"],
                "sha256": remote["digest"].split(":")[1],
                "size_bytes": remote["size"]
            }

        print("Completed experiment recovered:", exp)

        return meta

    return None

def train_experiment(exp):

    recovered = recover_completed(exp)

    if recovered is not None:
        return recovered

    section(
        f"TRAINING {exp} — {EXPERIMENTS[exp]}"
    )

    set_seed(SEED)

    model = (
        AutoModelForSequenceClassification
        .from_pretrained(
            MODEL_NAME,
            num_labels=3,
            id2label={
                i: label
                for i, label in enumerate(LABELS)
            },
            label2id=LABEL_MAP
        )
        .to(DEVICE)
    )

    parameter_count = sum(
        p.numel() for p in model.parameters()
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=WD
    )

    total_updates = sum(
        math.ceil(len(batches)/ACCUM)
        for batches, _ in SCHEDULE
    )

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(
            total_updates * WARMUP
        ),
        num_training_steps=total_updates
    )

    scaler = torch.amp.GradScaler("cuda")

    best_f1 = -1.0
    best_epoch = None

    best_path = MODELS / (
        f"{exp}_seed{SEED}_model.pt"
    )

    pred_path = PRED / (
        f"{exp}_seed{SEED}_val.npz"
    )

    logs = []
    run_start = time.time()
    update_attempts = 0
    successful_updates = 0

    for epoch, (
        original_batches,
        pair_batches
    ) in enumerate(SCHEDULE, start=1):

        model.train()

        optimizer.zero_grad(set_to_none=True)

        sums = {
            "total": 0.0,
            "original": 0.0,
            "auxiliary": 0.0,
            "boundary": 0.0,
            "consistency": 0.0
        }

        for step, original_idx in enumerate(
            original_batches
        ):

            pair_idx = pair_batches[step]

            y = YTR[original_idx].to(DEVICE)

            ys = YS[pair_idx].to(DEVICE)
            yc = YC[pair_idx].to(DEVICE)

            weights = WEIGHTS[pair_idx].to(DEVICE)

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16
            ):

                zo = model(
                    **batch_inputs(
                        TRAIN_ENC,
                        original_idx
                    )
                ).logits

                original_loss = F.cross_entropy(
                    zo.float(), y
                )

                aux = original_loss.new_zeros(())
                boundary = original_loss.new_zeros(())
                consistency = original_loss.new_zeros(())

                if exp == "E2":

                    zs = model(
                        **batch_inputs(
                            SRC_ENC, pair_idx
                        )
                    ).logits

                    aux = weighted_mean(
                        F.cross_entropy(
                            zs.float(),
                            ys,
                            reduction="none"
                        ),
                        weights
                    )

                elif exp in [
                    "E3", "E4", "E5", "E6"
                ]:

                    zc = model(
                        **batch_inputs(
                            CF_ENC, pair_idx
                        )
                    ).logits

                    if exp == "E3":

                        aux = weighted_mean(
                            F.cross_entropy(
                                zc.float(),
                                yc,
                                reduction="none"
                            ),
                            weights
                        )

                    else:

                        zs = model(
                            **batch_inputs(
                                SRC_ENC, pair_idx
                            )
                        ).logits

                        aux, raw_b, raw_c = (
                            bicl_auxiliary(
                                zs, zc,
                                ys, yc,
                                weights
                            )
                        )

                        if exp in ["E4", "E6"]:
                            boundary = raw_b

                        if exp in ["E5", "E6"]:
                            consistency = raw_c

                total = (
                    original_loss
                    + ALPHA * aux
                    + LAMBDA_B * boundary
                    + LAMBDA_C * consistency
                )

            require(
                torch.isfinite(total).item(),
                f"Nonfinite loss in {exp}."
            )

            # Correct scaling for the final
            # incomplete accumulation window.

            window_start = (
                step // ACCUM
            ) * ACCUM

            window_size = min(
                ACCUM,
                len(original_batches)-window_start
            )

            scaler.scale(
                total / window_size
            ).backward()

            for key, value in [
                ("total", total),
                ("original", original_loss),
                ("auxiliary", aux),
                ("boundary", boundary),
                ("consistency", consistency)
            ]:

                sums[key] += float(
                    value.detach().item()
                )

            update_now = (
                (step+1) % ACCUM == 0
                or step+1 == len(original_batches)
            )

            if update_now:

                scaler.unscale_(optimizer)

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    CLIP
                )

                old_scale = scaler.get_scale()

                scaler.step(optimizer)
                scaler.update()

                update_attempts += 1

                if scaler.get_scale() >= old_scale:

                    scheduler.step()
                    successful_updates += 1

                optimizer.zero_grad(
                    set_to_none=True
                )

            if (
                (step+1) % 150 == 0
                or step+1 == len(original_batches)
            ):

                print(
                    f"{exp} epoch {epoch}/{EPOCHS} "
                    f"batch {step+1}/{len(original_batches)} "
                    f"loss={sums['total']/(step+1):.4f}",
                    flush=True
                )

        logits, probs, result = evaluate(model)

        record = {
            "experiment": exp,
            "epoch": epoch,
            **{
                f"train_{k}_loss":
                    v/len(original_batches)
                for k, v in sums.items()
            },
            **result,
            "optimizer_update_attempts": update_attempts,
            "successful_optimizer_updates": successful_updates
        }

        logs.append(record)

        print(
            f"{exp} epoch {epoch}: "
            f"macro-F1={result['macro_f1']:.6f} "
            f"neutral-F1={result['neutral_f1']:.6f}"
        )

        if result["macro_f1"] > best_f1:

            best_f1 = result["macro_f1"]
            best_epoch = epoch

            state = {
                k: v.detach().cpu().float()
                for k, v in model.state_dict().items()
            }

            torch.save(state, best_path)

            del state

            np.savez_compressed(
                pred_path,
                sample_id=VAL.sample_id.to_numpy(
                    dtype=str
                ),
                labels=YVA.numpy(),
                logits=logits,
                probabilities=probs
            )

            best_result = result.copy()

    require(
        update_attempts == total_updates,
        "Optimizer update budget mismatch."
    )

    # Verify that the saved best checkpoint
    # reproduces the archived predictions.

    state = torch.load(
        best_path,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(state, strict=True)

    del state

    logits_check, probs_check, result_check = (
        evaluate(model)
    )

    with np.load(
        pred_path, allow_pickle=False
    ) as p:

        require(
            np.allclose(
                p["probabilities"],
                probs_check,
                atol=1e-5,
                rtol=1e-4
            ),
            "Best checkpoint prediction replay failed."
        )

    checkpoint_asset = upload(best_path)
    prediction_asset = upload(pred_path)

    meta = {
        "experiment": exp,
        "name": EXPERIMENTS[exp],
        "seed": SEED,
        "config_hash": CONFIG_HASH,
        "best_epoch": best_epoch,
        "result": best_result,
        "history": logs,
        "parameter_count": parameter_count,
        "checkpoint_asset": checkpoint_asset,
        "prediction_asset": prediction_asset,
        "checkpoint_sha256": sha(best_path),
        "prediction_sha256": sha(pred_path),
        "checkpoint_replay_pass": True,
        "optimizer_update_attempts": update_attempts,
        "successful_optimizer_updates": successful_updates,
        "runtime_minutes": (
            time.time()-run_start
        )/60
    }

    meta_path = MODELS / (
        f"{exp}_seed{SEED}_completed.json"
    )

    save_json(meta_path, meta)

    upload(meta_path)

    print(
        "EXPERIMENT COMPLETED:",
        exp,
        "Best macro-F1:",
        best_f1
    )

    del model, optimizer, scheduler, scaler

    gc.collect()
    torch.cuda.empty_cache()

    # Remote model has been SHA256 verified.
    # Keep only compact predictions and metadata locally.

    best_path.unlink()

    return meta

# ================================================================
# STEP 362 — SIX CONTROLLED EXPERIMENTS
# ================================================================

section("STEP 362 — CONTROLLED BICL TRAINING")

RESULTS = {}

for exp in EXPERIMENTS:

    RESULTS[exp] = train_experiment(exp)

    partial = []

    for key, meta in RESULTS.items():

        partial.append({
            "experiment": key,
            "method": meta["name"],
            "best_epoch": meta["best_epoch"],
            **meta["result"]
        })

    print(
        pd.DataFrame(partial)
        .sort_values(
            "macro_f1", ascending=False
        )
        .to_string(index=False)
    )

RESULT_TABLE = table(
    "25_01_validation_results",
    [
        {
            "experiment": exp,
            "method": meta["name"],
            "best_epoch": meta["best_epoch"],
            "parameters": meta["parameter_count"],
            "successful_updates":
                meta["successful_optimizer_updates"],
            **meta["result"]
        }
        for exp, meta in RESULTS.items()
    ]
)

HISTORY = table(
    "25_02_training_history",
    [
        row
        for meta in RESULTS.values()
        for row in meta["history"]
    ]
)

print("\nFINAL VALIDATION RESULTS")

print(
    RESULT_TABLE.sort_values(
        "macro_f1",
        ascending=False
    ).to_string(index=False)
)

# ================================================================
# STEP 363 — STATISTICAL EVALUATION
# ================================================================

section("STEP 363 — STATISTICAL EVALUATION")

PROBS = {}

for exp in EXPERIMENTS:

    path = PRED / (
        f"{exp}_seed{SEED}_val.npz"
    )

    with np.load(
        path, allow_pickle=False
    ) as p:

        require(
            np.array_equal(
                p["sample_id"],
                VAL.sample_id.to_numpy(dtype=str)
            ),
            "Prediction membership mismatch."
        )

        require(
            np.array_equal(
                p["labels"],
                YVA.numpy()
            ),
            "Prediction label mismatch."
        )

        PROBS[exp] = p["probabilities"].copy()

Y = YVA.numpy()

PREDS = {
    exp: p.argmax(axis=1)
    for exp, p in PROBS.items()
}

GROUPS = VAL.group_id.to_numpy()

unique_groups, inverse = np.unique(
    GROUPS, return_inverse=True
)

N_GROUPS = len(unique_groups)

B = 5000

def f1_from_cm(cm):

    cm = np.asarray(cm).reshape(3, 3)

    tp = np.diag(cm)

    denominator = (
        cm.sum(axis=0)
        + cm.sum(axis=1)
    )

    return float(
        np.divide(
            2*tp,
            denominator,
            out=np.zeros(3, dtype=float),
            where=denominator > 0
        ).mean()
    )

GROUP_CM = {}

for exp, pred in PREDS.items():

    counts = np.zeros(
        (N_GROUPS, 9),
        dtype=np.int64
    )

    np.add.at(
        counts,
        (inverse, Y*3+pred),
        1
    )

    GROUP_CM[exp] = counts

rng = np.random.default_rng(SEED)

BOOT = {
    exp: np.empty(B, dtype=float)
    for exp in EXPERIMENTS
}

for b in range(B):

    selected = rng.integers(
        0, N_GROUPS, size=N_GROUPS
    )

    weights = np.bincount(
        selected,
        minlength=N_GROUPS
    )

    for exp in EXPERIMENTS:

        cm = weights @ GROUP_CM[exp]

        BOOT[exp][b] = f1_from_cm(cm)

comparisons = []

for control in [
    "E1", "E2", "E3", "E4", "E5"
]:

    delta = BOOT["E6"] - BOOT[control]

    correct_full = PREDS["E6"] == Y
    correct_control = PREDS[control] == Y

    gained = int(
        (correct_full & ~correct_control).sum()
    )

    lost = int(
        (~correct_full & correct_control).sum()
    )

    p = (
        binomtest(
            gained,
            gained+lost,
            p=.5
        ).pvalue
        if gained+lost else 1.0
    )

    comparisons.append({
        "comparison": f"E6 vs {control}",
        "control": control,
        "delta_macro_f1":
            RESULTS["E6"]["result"]["macro_f1"]
            - RESULTS[control]["result"]["macro_f1"],
        "ci_low": float(
            np.quantile(delta, .025)
        ),
        "ci_high": float(
            np.quantile(delta, .975)
        ),
        "gained": gained,
        "lost": lost,
        "mcnemar_p": float(p)
    })

COMPARISONS = pd.DataFrame(comparisons)

# Holm correction of paired accuracy tests.

p = COMPARISONS.mcnemar_p.to_numpy()

order = np.argsort(p)

adjusted_sorted = np.maximum.accumulate(
    p[order] * (
        len(p)-np.arange(len(p))
    )
)

adjusted = np.empty_like(p)

adjusted[order] = np.minimum(
    adjusted_sorted, 1.0
)

COMPARISONS["mcnemar_holm_p"] = adjusted

COMPARISONS = table(
    "25_03_paired_comparisons",
    COMPARISONS
)

np.savez_compressed(
    PRED / "stage25_bootstrap.npz",
    **BOOT
)

np.savez_compressed(
    PRED / "stage25_aligned_predictions.npz",
    sample_id=VAL.sample_id.to_numpy(dtype=str),
    labels=Y,
    group_id=GROUPS.astype(str),
    model_names=np.asarray(
        list(EXPERIMENTS), dtype=str
    ),
    probabilities=np.stack(
        [PROBS[e] for e in EXPERIMENTS]
    )
)

ERROR_ROWS = []

for exp, pred in PREDS.items():

    ERROR_ROWS.append({
        "experiment": exp,
        "errors": int((pred != Y).sum()),
        "false_neutral": int(
            ((Y != 1) & (pred == 1)).sum()
        ),
        "missed_neutral": int(
            ((Y == 1) & (pred != 1)).sum()
        ),
        "polarity_reversal": int(
            (
                (Y != 1)
                & (pred != 1)
                & (Y != pred)
            ).sum()
        )
    })

ERRORS = table(
    "25_04_neutral_error_analysis",
    ERROR_ROWS
)

primary = COMPARISONS[
    COMPARISONS.control == "E3"
].iloc[0]

minimum_gain = float(
    PROTOCOL["screening_minimum_gain"]
)

SCREEN_PASS = bool(
    primary.delta_macro_f1 >= minimum_gain
)

print(COMPARISONS.to_string(index=False))
print(ERRORS.to_string(index=False))

print(
    "Primary screening gain:",
    primary.delta_macro_f1
)

print(
    "Required gain:",
    minimum_gain
)

print("Screening gate:", SCREEN_PASS)

# ================================================================
# STEP 364 — PUBLICATION FIGURES
# ================================================================

section("STEP 364 — PUBLICATION FIGURES")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "svg.fonttype": "none"
})

FIGURE_RECORDS = []

def figure(fig, name, caption):

    fig.tight_layout()

    for fmt in ["png", "pdf", "svg"]:

        path = FIGURES / fmt / f"{name}.{fmt}"

        fig.savefig(
            path,
            dpi=600 if fmt == "png" else None,
            bbox_inches="tight",
            facecolor="white"
        )

        FIGURE_RECORDS.append({
            "name": name,
            "format": fmt,
            "path": str(path.relative_to(ROOT)),
            "sha256": sha(path),
            "caption": caption
        })

    plt.show()
    plt.close(fig)

# 1. Main comparison

fig, ax = plt.subplots(figsize=(8, 4))

bars = ax.bar(
    RESULT_TABLE.experiment,
    RESULT_TABLE.macro_f1
)

ax.bar_label(
    bars,
    fmt="%.4f",
    fontsize=9
)

ax.set_ylim(
    max(0, RESULT_TABLE.macro_f1.min()-.05),
    min(1, RESULT_TABLE.macro_f1.max()+.03)
)

ax.set_ylabel("Validation macro-F1")

figure(
    fig,
    "25_01_main_comparison",
    "Controlled validation comparison of the "
    "six BICL training configurations."
)

# 2. Class-wise performance

fig, ax = plt.subplots(figsize=(9, 4))

x = np.arange(6)

for j, (column, label) in enumerate([
    ("negative_f1", "Negative"),
    ("neutral_f1", "Neutral"),
    ("positive_f1", "Positive")
]):

    ax.bar(
        x+(j-1)*.25,
        RESULT_TABLE[column],
        .25,
        label=label
    )

ax.set_xticks(x, RESULT_TABLE.experiment)
ax.set_ylabel("Class F1")
ax.legend(frameon=False, ncol=3)

figure(
    fig,
    "25_02_classwise_performance",
    "Class-wise F1 across experimental conditions."
)

# 3. Learning curves

fig, ax = plt.subplots(figsize=(8, 4))

for exp, group in HISTORY.groupby("experiment"):

    ax.plot(
        group.epoch,
        group.macro_f1,
        marker="o",
        label=exp
    )

ax.set_xlabel("Epoch")
ax.set_ylabel("Validation macro-F1")
ax.legend(frameon=False, ncol=3)

figure(
    fig,
    "25_03_learning_curves",
    "Validation learning curves under the "
    "fixed epoch budget."
)

# 4. Paired confidence intervals

fig, ax = plt.subplots(figsize=(7, 4))

x = COMPARISONS.delta_macro_f1.to_numpy()

lo = COMPARISONS.ci_low.to_numpy()
hi = COMPARISONS.ci_high.to_numpy()

y = np.arange(len(x))

ax.hlines(y, lo, hi)
ax.scatter(x, y)

ax.axvline(
    0,
    linestyle="--",
    color="gray"
)

ax.set_yticks(
    y,
    COMPARISONS.comparison
)

ax.set_xlabel("Macro-F1 difference")

figure(
    fig,
    "25_04_paired_bootstrap",
    "Paired group-bootstrap percentile confidence "
    "intervals for full BICL versus controls."
)

# 5. Neutral-related errors

fig, ax = plt.subplots(figsize=(8, 4))

bottom = np.zeros(6)

for col in [
    "false_neutral",
    "missed_neutral",
    "polarity_reversal"
]:

    values = ERRORS[col].to_numpy()

    ax.bar(
        ERRORS.experiment,
        values,
        bottom=bottom,
        label=col.replace("_", " ")
    )

    bottom += values

ax.set_ylabel("Validation errors")
ax.legend(frameon=False)

figure(
    fig,
    "25_05_neutral_errors",
    "Decomposition of sentiment classification errors."
)

# 6. Full BICL confusion matrix

fig, ax = plt.subplots(figsize=(5, 4.5))

cm = confusion_matrix(
    Y, PREDS["E6"],
    labels=[0, 1, 2]
)

im = ax.imshow(cm, cmap="Blues")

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

ax.set_xticks(range(3), LABELS)
ax.set_yticks(range(3), LABELS)

ax.set_xlabel("Predicted sentiment")
ax.set_ylabel("True sentiment")

fig.colorbar(im, ax=ax)

figure(
    fig,
    "25_06_bicl_confusion_matrix",
    "Validation confusion matrix of full BICL."
)

# 7. Calibration

fig, ax = plt.subplots(figsize=(7, 4))

ax.bar(
    RESULT_TABLE.experiment,
    RESULT_TABLE.ece
)

ax.set_ylabel("Expected calibration error")

figure(
    fig,
    "25_07_calibration",
    "Uncalibrated expected calibration error "
    "across the controlled experiments."
)

# 8. Training objective components

fig, ax = plt.subplots(figsize=(7, 4))

full_history = HISTORY[
    HISTORY.experiment == "E6"
]

for col in [
    "train_original_loss",
    "train_auxiliary_loss",
    "train_boundary_loss",
    "train_consistency_loss"
]:

    ax.plot(
        full_history.epoch,
        full_history[col],
        marker="o",
        label=col.replace(
            "train_", ""
        ).replace("_", " ")
    )

ax.set_xlabel("Epoch")
ax.set_ylabel("Unscaled loss component")
ax.legend(frameon=False)

figure(
    fig,
    "25_08_loss_components",
    "Training dynamics of the four BICL "
    "objective components."
)

table(
    "25_05_figure_manifest",
    FIGURE_RECORDS
)

# ================================================================
# STEP 365 — FINAL BACKUP AND SCIENTIFIC DECISION
# ================================================================

section("STEP 365 — FINAL BACKUP")

SUMMARY = {
    "stage": 25,
    "experiments_completed": len(RESULTS),
    "screening_seed": SEED,
    "training_samples": len(TRAIN),
    "validation_samples": len(VAL),
    "locked_counterfactual_pairs": len(PAIRS),
    "standard_macro_f1":
        RESULTS["E1"]["result"]["macro_f1"],
    "augmentation_macro_f1":
        RESULTS["E3"]["result"]["macro_f1"],
    "full_bicl_macro_f1":
        RESULTS["E6"]["result"]["macro_f1"],
    "full_bicl_neutral_f1":
        RESULTS["E6"]["result"]["neutral_f1"],
    "primary_delta_macro_f1":
        float(primary.delta_macro_f1),
    "primary_ci_low": float(primary.ci_low),
    "primary_ci_high": float(primary.ci_high),
    "primary_mcnemar_holm_p":
        float(primary.mcnemar_holm_p),
    "minimum_screening_gain": minimum_gain,
    "screening_gate_pass": SCREEN_PASS,
    "best_experiment": str(
        RESULT_TABLE.loc[
            RESULT_TABLE.macro_f1.idxmax(),
            "experiment"
        ]
    ),
    "all_update_attempts_equal": len({
        m["optimizer_update_attempts"]
        for m in RESULTS.values()
    }) == 1,
    "all_successful_updates_equal": len({
        m["successful_optimizer_updates"]
        for m in RESULTS.values()
    }) == 1,
    "test_evaluation_performed": False,
    "external_evaluation_performed": False,
    "independent_confirmation": False,
    "novelty_verified": False,
    "superiority_established": False,
    "new_figures": len(FIGURE_RECORDS)//3,
    "new_figure_files": len(FIGURE_RECORDS),
    "decision": (
        "PROCEED TO MULTI-SEED CONFIRMATION"
        if SCREEN_PASS else
        "PRESPECIFIED SCREENING GAIN NOT MET"
    )
}

save_json(
    AUDIT / "stage25_summary.json",
    SUMMARY
)

# Save the tokenizer and model configuration
# needed for subsequent checkpoint recovery.

TOKENIZER.save_pretrained(
    ROOT / "tokenizer"
)

from transformers import AutoConfig

model_config = AutoConfig.from_pretrained(
    MODEL_NAME,
    num_labels=3,
    id2label={
        i: label
        for i, label in enumerate(LABELS)
    },
    label2id=LABEL_MAP
)

model_config.save_pretrained(
    ROOT / "model_config"
)

ARCHIVE = WORK / "stage25_private_archive.zip"

with zipfile.ZipFile(
    ARCHIVE,
    "w",
    compression=zipfile.ZIP_DEFLATED
) as z:

    for folder in [
        PRED, TABLES, AUDIT, FIGURES,
        ROOT / "tokenizer",
        ROOT / "model_config"
    ]:

        for path in folder.rglob("*"):

            if path.is_file():

                z.write(
                    path,
                    path.relative_to(ROOT)
                )

    for path in MODELS.glob("*.json"):

        z.write(
            path,
            path.relative_to(ROOT)
        )

    z.write(SOURCE, SOURCE.name)

with zipfile.ZipFile(ARCHIVE) as z:

    require(
        z.testzip() is None,
        "Archive integrity failed."
    )

upload(ARCHIVE)

upload(
    PRED / "stage25_aligned_predictions.npz"
)

upload(
    PRED / "stage25_bootstrap.npz"
)

# Public repository contains only aggregate
# results, figures, source and protocol metadata.

REPO = WORK / "sentiment_stage25_github"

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

    if result.returncode:

        raise RuntimeError(
            (
                result.stdout + result.stderr
            ).replace(
                TOKEN, "[REDACTED]"
            ).replace(
                AUTH, "[REDACTED]"
            )[:1500]
        )

    return result.stdout.strip()

if not REPO.exists():

    git(
        "clone",
        "--branch", BRANCH,
        "--single-branch",
        f"https://github.com/{OWNER}/{PUBLIC_REPO}.git",
        str(REPO)
    )

else:

    require(
        git(
            "branch",
            "--show-current",
            cwd=REPO
        ) == BRANCH,
        "Unexpected Git branch."
    )

    git("pull", "--ff-only", cwd=REPO)

git(
    "merge-base",
    "--is-ancestor",
    PREVIOUS_COMMIT,
    "HEAD",
    cwd=REPO
)

BACKUP = REPO / "research_stage25"

BACKUP.mkdir(exist_ok=True)

for folder in [TABLES, AUDIT, FIGURES]:

    shutil.copytree(
        folder,
        BACKUP / folder.name,
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns(
            "*remote_manifest*",
            "*final_summary*"
        )
    )

shutil.copy2(
    SOURCE,
    BACKUP / SOURCE.name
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

git(
    "add", "research_stage25",
    cwd=REPO
)

if git(
    "status",
    "--porcelain",
    "--",
    "research_stage25",
    cwd=REPO
):

    git(
        "commit",
        "-m",
        "Stage 25: controlled BICL pilot training "
        "and paired statistical evaluation",
        cwd=REPO
    )

git(
    "push",
    "origin",
    f"HEAD:{BRANCH}",
    cwd=REPO
)

LOCAL = git(
    "rev-parse", "HEAD", cwd=REPO
)

REMOTE = git(
    "ls-remote",
    "origin",
    f"refs/heads/{BRANCH}",
    cwd=REPO
).split()[0]

require(
    LOCAL == REMOTE,
    "GitHub synchronization failed."
)

for record in FIGURE_RECORDS:

    path = BACKUP / record["path"]

    require(
        path.exists()
        and sha(path) == record["sha256"],
        "Figure backup verification failed."
    )

TRACKED = git(
    "ls-files", cwd=REPO
).splitlines()

IMAGE_INVENTORY = {
    fmt: sum(
        p.lower().endswith("." + fmt)
        for p in TRACKED
    )
    for fmt in ["png", "pdf", "svg"]
}

SUMMARY.update({
    "github_synchronized": True,
    "final_public_commit": LOCAL,
    "private_release": RELEASE["html_url"],
    "github_image_inventory": IMAGE_INVENTORY,
    "google_drive_used": False,
    "manual_saving_required": False,
    "runtime_minutes": (
        time.time()-START
    )/60
})

FINAL_SUMMARY = AUDIT / "stage25_final_summary.json"

save_json(FINAL_SUMMARY, SUMMARY)

upload(FINAL_SUMMARY)

MANIFEST = AUDIT / "stage25_remote_manifest.json"

save_json(
    MANIFEST,
    list(REMOTE_RECORDS.values())
)

upload(MANIFEST)

section("FINAL STAGE 25 RESEARCH REPORT")

print("\nCONTROLLED VALIDATION RESULTS")

print(
    RESULT_TABLE.sort_values(
        "macro_f1", ascending=False
    ).to_string(index=False)
)

print("\nPAIRED STATISTICAL COMPARISONS")
print(COMPARISONS.to_string(index=False))

print("\nNEUTRAL ERROR ANALYSIS")
print(ERRORS.to_string(index=False))

print("\nFINAL SUMMARY")
print(json.dumps(SUMMARY, indent=2))

print("\nFinal public commit:", LOCAL)
print("Private release:", RELEASE["html_url"])
print("Remote assets verified:", len(REMOTE_RECORDS))
print("GitHub figures:", IMAGE_INVENTORY)
print("GitHub synchronized: True")
print("Google Drive used: NO")

section(
    "STAGE 25 COMPLETE — "
    + SUMMARY["decision"]
)