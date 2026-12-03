def repair_require(condition, message):
    if not condition:
        raise RuntimeError(message)


def orient_probability_archive(
    probabilities,
    sample_ids,
    model_names
):

    p = np.asarray(probabilities)

    n = len(sample_ids)
    m = len(model_names)

    repair_require(
        p.ndim == 3,
        f"Expected a 3D array; received {p.shape}"
    )

    import itertools

    candidates = []

    for permutation in itertools.permutations(
        range(3)
    ):

        candidate = p.transpose(permutation)

        if candidate.shape == (n, m, 3):

            candidates.append(
                (permutation, candidate)
            )

    repair_require(
        len(candidates) == 1,
        "Probability orientation cannot be "
        f"uniquely established. Shape={p.shape}, "
        f"samples={n}, models={m}"
    )

    permutation, corrected = candidates[0]

    repair_require(
        np.isfinite(corrected).all(),
        "Nonfinite probabilities."
    )

    repair_require(
        (corrected >= -1e-7).all(),
        "Negative probabilities."
    )

    repair_require(
        (corrected <= 1 + 1e-7).all(),
        "Probability exceeds one."
    )

    repair_require(
        np.allclose(
            corrected.sum(axis=2),
            1.0,
            atol=1e-5
        ),
        "Probability rows do not sum to one."
    )

    print("Original shape:", p.shape)
    print("Axis permutation:", permutation)
    print("Corrected shape:", corrected.shape)

    return corrected


# ================================================================
# STAGE 29 — CONTEXTUAL REPRESENTATION BOTTLENECK INVESTIGATION
# STEPS 408–418
#
# Recover 9 OOF checkpoints + 3 full-data checkpoints
# Extract contextual representations
# Train matched representation-level classifiers
# Investigate cross-backbone interaction
# Statistical evaluation and permanent GitHub backup
#
# NO BACKBONE RETRAINING
# NO GOOGLE DRIVE
# NO MANUAL SAVING
# NO TEST OR EXTERNAL EVALUATION
# ================================================================

import os
import sys
import gc
import re
import io
import json
import time
import math
import shutil
import random
import zipfile
import hashlib
import getpass
import subprocess
import unicodedata
import itertools
import warnings

from pathlib import Path

import numpy as np
import pandas as pd
import requests

import torch
import torch.nn as nn
import torch.nn.functional as F

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    log_loss
)

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

from scipy.stats import binomtest

import matplotlib.pyplot as plt

from transformers import (
    AutoConfig,
    AutoTokenizer,
    AutoModelForSequenceClassification
)

warnings.filterwarnings("ignore", category=FutureWarning)

START29 = time.time()

WORK = Path("/kaggle/working")
INPUT = Path("/kaggle/input")

ROOT = WORK / "sentiment_research_stage29"

REC = ROOT / "recovery"
FEAT = ROOT / "representations"
TABLE = ROOT / "tables"
FIG = ROOT / "figures"
AUDIT = ROOT / "audit"
PRED = ROOT / "predictions"
CKPT = ROOT / "fusion_checkpoints"

for folder in [
    ROOT, REC, FEAT, TABLE,
    FIG, AUDIT, PRED, CKPT
]:
    folder.mkdir(parents=True, exist_ok=True)

OWNER = "ankita6876"

PUBLIC_REPO = "bangla-sentiment-research"
PRIVATE_REPO = "bangla-sentiment-research-artifacts"

BRANCH = "research/reconstruction-20261127-080232"

TAG = "stage29-representation-investigation-v1"

BASE_API = (
    f"https://api.github.com/repos/"
    f"{OWNER}/{PRIVATE_REPO}"
)

SEEDS = [42, 123, 2026]

MODELS = [
    "BanglaBERT",
    "XLM-R-Large",
    "IndicBERTv2"
]

SPECS = {
    "BanglaBERT": {
        "repo": "csebuetnlp/banglabert",
        "revision": "9ce791f330578f50da6bc52b54205166fb5d1c8c",
        "hidden": 768,
        "official": True,
        "batch": 32
    },
    "XLM-R-Large": {
        "repo": "FacebookAI/xlm-roberta-large",
        "revision": "c23d21b0620b635a76227c604d44e43a9f0ee389",
        "hidden": 1024,
        "official": False,
        "batch": 16
    },
    "IndicBERTv2": {
        "repo": "ai4bharat/IndicBERTv2-MLM-only",
        "revision": "8598f13fe52443bc3fc054fcd665944560145b5c",
        "hidden": 768,
        "official": False,
        "batch": 32
    }
}

MAXLEN = 96
PCA_DIM = 128
LATENT = 64
EPOCHS = 30
BATCH = 128
LR = 5e-4
WD = 0.01

BOOTSTRAPS = 5000

DESIRED_F1 = 0.87
MIN_GAIN = 0.02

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
        for block in iter(
            lambda: f.read(1048576), b""
        ):
            h.update(block)

    return h.hexdigest()

def hash_text(text):
    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()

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

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def cleanup():
    gc.collect()
    torch.cuda.empty_cache()

def normalize_probs(p):
    p = np.asarray(p, dtype=np.float64)
    p = np.clip(p, 1e-12, None)
    return p / p.sum(axis=1, keepdims=True)

def save_table(df, name):
    df.to_csv(
        TABLE / f"{name}.csv",
        index=False
    )

    (TABLE / f"{name}.tex").write_text(
        df.to_latex(
            index=False,
            float_format="%.6f"
        ),
        encoding="utf-8"
    )

# ================================================================
# STEP 408 — ENVIRONMENT AND AUTHENTICATION
# ================================================================

section("STEP 408 — ENVIRONMENT AND AUTHENTICATION")

require(
    torch.cuda.is_available(),
    "GPU must be enabled."
)

DEVICE = torch.device("cuda:0")

print("GPU:", torch.cuda.get_device_name(0))
print("GPU count:", torch.cuda.device_count())
print("PyTorch:", torch.__version__)

print(
    "Free disk GiB:",
    round(shutil.disk_usage(WORK).free / 2**30, 2)
)

subprocess.run(
    [
        sys.executable, "-m", "pip", "install",
        "-q",
        "git+https://github.com/csebuetnlp/normalizer",
        "sentencepiece"
    ],
    check=True
)

from normalizer import normalize as bn_normalize

TOKEN = getpass.getpass(
    "Enter your working GitHub token: "
).strip()

SESSION = requests.Session()

SESSION.headers.update({
    "Authorization": f"Bearer {TOKEN}",
    "Accept": "application/vnd.github+json",
    "X-GitHub-Api-Version": "2022-11-28"
})

def api(method, url, **kwargs):
    r = SESSION.request(
        method, url,
        timeout=120,
        **kwargs
    )

    if not r.ok:
        raise RuntimeError(
            f"GitHub HTTP {r.status_code}: "
            + r.text[:500].replace(
                TOKEN, "[REDACTED]"
            )
        )

    return r

api("GET", "https://api.github.com/user")

require(
    api("GET", BASE_API).json()["private"],
    "Artifact repository must be private."
)

print("Authentication: PASS")

def release(tag):
    return api(
        "GET",
        f"{BASE_API}/releases/tags/{tag}"
    ).json()

def assets(rel):
    result = []
    page = 1

    while True:
        batch = api(
            "GET",
            f"{BASE_API}/releases/{rel['id']}/assets",
            params={"per_page": 100, "page": page}
        ).json()

        result.extend(batch)

        if len(batch) < 100:
            break

        page += 1

    return result

RELEASE_CACHE = {}

def get_assets(tag, refresh=False):
    if refresh or tag not in RELEASE_CACHE:
        RELEASE_CACHE[tag] = assets(release(tag))

    return RELEASE_CACHE[tag]

def find_asset(tag, prefix, suffix=None):
    matches = [
        a for a in get_assets(tag)
        if a["name"].startswith(prefix)
        and (
            suffix is None
            or a["name"].endswith(suffix)
        )
    ]

    require(
        len(matches) == 1,
        f"Expected one asset for {prefix}; "
        f"found {len(matches)}"
    )

    return matches[0]

def download(asset, directory=REC):
    directory.mkdir(
        parents=True, exist_ok=True
    )

    path = directory / asset["name"]

    digest = asset.get("digest", "")

    require(
        digest.startswith("sha256:"),
        f"Missing remote digest: {asset['name']}"
    )

    expected = digest.split(":", 1)[1]

    if (
        path.exists()
        and path.stat().st_size == asset["size"]
        and sha(path) == expected
    ):
        return path

    tmp = path.with_suffix(
        path.suffix + ".partial"
    )

    with SESSION.get(
        asset["url"],
        headers={
            "Accept": "application/octet-stream"
        },
        stream=True,
        timeout=(30, 1200)
    ) as r:

        r.raise_for_status()

        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1048576):
                if chunk:
                    f.write(chunk)

    require(
        tmp.stat().st_size == asset["size"],
        "Asset size mismatch."
    )

    require(
        sha(tmp) == expected,
        "Asset SHA256 mismatch."
    )

    tmp.replace(path)

    print("Recovered and verified:", path.name)

    return path

def recover(tag, prefix, suffix=None):
    return download(
        find_asset(tag, prefix, suffix)
    )

# Create or recover private Stage 29 release.

r = SESSION.get(
    f"{BASE_API}/releases/tags/{TAG}",
    timeout=60
)

if r.status_code == 404:
    RELEASE = api(
        "POST",
        f"{BASE_API}/releases",
        json={
            "tag_name": TAG,
            "name": "Stage 29 representation investigation",
            "body": (
                "Private research artifacts. "
                "Development-only evaluation."
            ),
            "draft": False,
            "prerelease": True
        }
    ).json()
else:
    r.raise_for_status()
    RELEASE = r.json()

REMOTE = {
    a["name"]: a
    for a in assets(RELEASE)
}

def upload(path):
    path = Path(path)

    digest = sha(path)

    name = (
        f"{path.stem}_{digest[:12]}"
        f"{path.suffix}"
    )

    if name not in REMOTE:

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
                timeout=(30, 1800)
            )

        if not response.ok:
            raise RuntimeError(
                f"Upload failed: {name}; "
                f"HTTP {response.status_code}"
            )

        REMOTE[name] = response.json()

    remote = api(
        "GET",
        REMOTE[name]["url"]
    ).json()

    require(
        remote.get("digest") == f"sha256:{digest}",
        f"Remote digest mismatch: {name}"
    )

    require(
        remote["size"] == path.stat().st_size,
        f"Remote size mismatch: {name}"
    )

    REMOTE[name] = remote

    print("Remote verified:", name)

    return name

print("Private release:", RELEASE["html_url"])

# ================================================================
# STEP 409 — SOURCE AND PROTOCOL BACKUP
# ================================================================

section("STEP 409 — SOURCE AND PROTOCOL BACKUP")

PROTOCOL = {
    "stage": 29,
    "backbones": SPECS,
    "seeds": SEEDS,
    "max_length": MAXLEN,
    "pca_dimension_per_backbone": PCA_DIM,
    "latent_dimension": LATENT,
    "epochs": EPOCHS,
    "batch_size": BATCH,
    "learning_rate": LR,
    "weight_decay": WD,
    "pooling": "CLS concatenated with masked mean",
    "minimum_gain": MIN_GAIN,
    "desired_macro_f1": DESIRED_F1,
    "bootstrap_replicates": BOOTSTRAPS,
    "backbone_training": False,
    "validation_used_for_gradient_training": False,
    "test_evaluation": False,
    "external_evaluation": False
}

PROTOCOL_HASH = hash_text(
    json.dumps(PROTOCOL, sort_keys=True)
)

PROTOCOL["protocol_hash"] = PROTOCOL_HASH

require(
    PROTOCOL_HASH == '9578c7b6a2cf5ef1ccade4cd8d588d5bbed3208961b600bbcb334d0c43aebacf',
    "Original scientific protocol has changed."
)

print("Original protocol unchanged: PASS")

config_path = AUDIT / "stage29_protocol.json"

save_json(config_path, PROTOCOL)

upload(config_path)

# Back up the complete implementation BEFORE extraction.

source_candidates = [
    s for s in get_ipython().user_ns.get("In", [])
    if isinstance(s, str)
    and "STEP 408 — ENVIRONMENT AND AUTHENTICATION" in s
    and "STEP 418 — FINAL DECISION AND BACKUP" in s
    and "class RepresentationNet" in s
    and len(s) > 15000
]

SOURCE = ROOT / "stage29_complete_repaired.py"

standalone_candidates = [
    s for s in get_ipython().user_ns.get("In", [])
    if isinstance(s, str)
    and "STEP 418 — FINAL DECISION AND BACKUP" in s
    and "def orient_probability_archive(" in s
    and "class RepresentationNet" in s
    and len(s) > 15000
]

if "__file__" in globals() and Path(__file__).is_file():
    SOURCE.write_text(
        Path(__file__).read_text(encoding="utf-8"),
        encoding="utf-8"
    )
elif standalone_candidates:
    SOURCE.write_text(
        standalone_candidates[-1],
        encoding="utf-8"
    )
else:
    raise RuntimeError(
        "Standalone source provenance unavailable."
    )

upload(SOURCE)

print("Complete source permanently backed up.")

# ================================================================
# STEP 410 — LOCKED DATA AND FOLD RECOVERY
# ================================================================

section("STEP 410 — LOCKED DATA AND FOLD RECOVERY")

TAG6 = "stage6b-locked-baselines-v1"
TAG27 = "stage27-alternative-backbone-screening-v1"
TAG28 = "stage28bc-csef-oof-pilot-v1"

package = recover(
    TAG6,
    "stage6b_reproducibility_package",
    ".zip"
)

PART = REC / "stage6b_package"

PART.mkdir(exist_ok=True)

with zipfile.ZipFile(package) as z:
    z.extractall(PART)

RAW_HASH = (
    "4580950af06bbfbe5bd79e20957b63a2ed"
    "122af2a6a3e685b10576d3f70241c5"
)

raw_candidates = [
    p for p in INPUT.rglob("*.csv")
    if "becs" in p.name.lower()
]

raw_matches = [
    p for p in raw_candidates
    if sha(p) == RAW_HASH
]

require(
    len(raw_matches) >= 1,
    "Original BECS CSV with expected SHA256 not found."
)

RAW = pd.read_csv(raw_matches[0])

require(
    len(RAW) == 15584,
    "Unexpected raw dataset size."
)

def norm(text):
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

LABEL_MAP = {
    "negative": 0,
    "neutral": 1,
    "positive": 2
}

def recover_partition(split):

    candidates = list(
        PART.rglob(f"seed42_{split}.csv")
    )

    require(
        len(candidates) == 1,
        f"Partition unavailable: {split}"
    )

    df = pd.read_csv(candidates[0])

    df = df.sort_values(
        "partition_order"
    ).reset_index(drop=True)

    rows = RAW.iloc[
        df.raw_row_id.to_numpy(dtype=int)
    ].reset_index(drop=True)

    df["text_norm"] = rows.Bangla.map(norm)

    ids = df.text_norm.map(hash_text)

    require(
        np.array_equal(
            ids.to_numpy(dtype=str),
            df.sample_id.to_numpy(dtype=str)
        ),
        "Recovered sample hashes do not match."
    )

    labels = rows.Label.astype(str).str.lower().str.strip()

    df["label_id"] = labels.map(LABEL_MAP)

    require(
        df.label_id.notna().all(),
        "Unknown sentiment label."
    )

    saved_labels = df.Label.astype(str).str.lower().str.strip()

    if set(saved_labels.unique()).issubset(LABEL_MAP):
        saved_ids = saved_labels.map(LABEL_MAP).to_numpy()
    else:
        saved_ids = pd.to_numeric(saved_labels).to_numpy()

    require(
        np.array_equal(
            saved_ids,
            df.label_id.to_numpy()
        ),
        "Locked partition labels do not match."
    )

    df["label_id"] = df.label_id.astype(int)

    df["official_text"] = df.text_norm.map(
        bn_normalize
    )

    return df

TRAIN = recover_partition("train")
VAL = recover_partition("val")

require(
    len(TRAIN) == 9204
    and len(VAL) == 1840,
    "Unexpected development partition sizes."
)

require(
    not set(TRAIN.sample_id)
    & set(VAL.sample_id),
    "Sample leakage."
)

require(
    not set(TRAIN.group_id)
    & set(VAL.group_id),
    "Group leakage."
)

YTR = TRAIN.label_id.to_numpy()
YVA = VAL.label_id.to_numpy()

membership_path = recover(
    TAG28,
    "locked_oof_membership_",
    ".npz"
)

with np.load(
    membership_path,
    allow_pickle=False
) as m:

    membership = pd.DataFrame({
        "sample_id": m["sample_id"].astype(str),
        "fold_id": m["fold_id"],
        "label_id": m["labels"],
        "oof_group_id": m["group_id"]
    })

require(
    membership.sample_id.is_unique,
    "Duplicate OOF membership."
)

membership = membership.set_index(
    "sample_id"
).loc[
    TRAIN.sample_id
].reset_index()

require(
    np.array_equal(
        membership.label_id.to_numpy(),
        YTR
    ),
    "OOF membership label mismatch."
)

FOLDS = membership.fold_id.to_numpy()

require(
    set(FOLDS) == {0, 1, 2},
    "Invalid fold IDs."
)

require(
    membership.groupby(
        "oof_group_id"
    ).fold_id.nunique().max() == 1,
    "OOF group crosses folds."
)

print("Training samples:", len(TRAIN))
print("Validation samples:", len(VAL))
print("Locked folds:", np.bincount(FOLDS))

# Recover previously evaluated backbone probabilities.

stage28a = recover(
    "stage28a-backbone-recovery-v1",
    "stage28a_aligned_predictions_",
    ".npz"
)

with np.load(
    stage28a,
    allow_pickle=False
) as z:

    old_ids = z["sample_id"].astype(str)
    old_names = z["model_names"].astype(str)
    old_probs = z["probabilities"]
    old_labels = z["labels"]

index = pd.Index(old_ids).get_indexer(
    VAL.sample_id
)

require(
    (index >= 0).all(),
    "Missing validation predictions."
)

require(
    np.array_equal(
        old_labels[index],
        YVA
    ),
    "Previous validation label mismatch."
)

old_probs = orient_probability_archive(
    old_probs,
    old_ids,
    old_names
)

require(
    old_probs.shape == (
        len(old_ids),
        len(old_names),
        3
    ),
    "Probability archive orientation correction failed."
)

PVAL = np.stack([
    normalize_probs(
        old_probs[
            index,
            list(old_names).index(name),
            :
        ]
    )
    for name in MODELS
], axis=1)

PAIR_VAL = normalize_probs(
    PVAL[:, :2, :].mean(axis=1)
)

TRIPLE_VAL = normalize_probs(
    PVAL.mean(axis=1)
)

# Recover OOF probabilities from each locked fold.

PTRAIN = np.zeros(
    (len(TRAIN), 3, 3),
    dtype=np.float64
)

for j, name in enumerate(MODELS):

    for fold in range(3):

        pred_path = recover(
            TAG28,
            f"{name}_oof_fold{fold}_seed42_val_",
            ".npz"
        )

        ids = np.where(FOLDS == fold)[0]

        with np.load(
            pred_path,
            allow_pickle=False
        ) as z:

            ix = pd.Index(
                z["sample_id"].astype(str)
            ).get_indexer(
                TRAIN.iloc[ids].sample_id
            )

            require(
                (ix >= 0).all(),
                "OOF prediction membership mismatch."
            )

            require(
                np.array_equal(
                    z["labels"][ix],
                    YTR[ids]
                ),
                "OOF prediction label mismatch."
            )

            PTRAIN[ids, j] = normalize_probs(
                z["probabilities"][ix]
            )

require(
    np.allclose(PTRAIN.sum(axis=2), 1),
    "Incomplete OOF probabilities."
)

print("Locked OOF evidence: PASS")
print("Test accessed: NO")
print("External data accessed: NO")

# ================================================================
# STEP 411 — CHECKPOINT INVENTORY
# ================================================================

section("STEP 411 — CHECKPOINT INVENTORY")

TASKS = []

for name in MODELS:

    for fold in range(3):

        run = f"{name}_oof_fold{fold}"

        checkpoint = find_asset(
            TAG28,
            f"{run}_seed42_model_",
            ".pt"
        )

        meta_asset = find_asset(
            TAG28,
            f"{run}_seed42_completed_",
            ".json"
        )

        TASKS.append({
            "name": name,
            "split": "oof",
            "fold": fold,
            "run": run,
            "checkpoint": checkpoint,
            "meta": meta_asset,
            "tag": TAG28
        })

    TASKS.append({
        "name": name,
        "split": "validation",
        "fold": -1,
        "run": f"{name}_full",
        "checkpoint": find_asset(
            TAG27,
            f"{name}_seed42_model_",
            ".pt"
        ),
        "meta": find_asset(
            TAG27,
            f"{name}_seed42_completed_",
            ".json"
        ),
        "tag": TAG27
    })

inventory = []

for task in TASKS:

    meta = json.loads(
        download(task["meta"]).read_text()
    )

    require(
        task["checkpoint"]["digest"]
        == "sha256:" + meta["checkpoint_sha256"],
        "Checkpoint metadata mismatch."
    )

    require(
        meta["token_level_validation_overlap"] == 0,
        "Checkpoint token leakage audit failed."
    )

    require(
        meta["revision"]
        == SPECS[task["name"]]["revision"],
        "Backbone revision mismatch."
    )

    if task["split"] == "oof":
        require(
            meta["best_epoch"] == 4,
            "OOF checkpoint is not fixed-epoch."
        )

    inventory.append({
        "run": task["run"],
        "checkpoint": task["checkpoint"]["name"],
        "sha256": task["checkpoint"]["digest"],
        "size_mib": task["checkpoint"]["size"] / 2**20,
        "revision": meta["revision"]
    })

    task["metadata"] = meta

save_table(
    pd.DataFrame(inventory),
    "stage29_checkpoint_inventory"
)

print("Verified checkpoint references:", len(TASKS))

# ================================================================
# STEP 412 — CONTEXTUAL REPRESENTATION EXTRACTION
# ================================================================

section("STEP 412 — CONTEXTUAL REPRESENTATION EXTRACTION")

EXTRACTION_AUDIT = []

def feature_identity(task):

    return hash_text(
        json.dumps({
            "protocol": PROTOCOL_HASH,
            "checkpoint": task["checkpoint"]["digest"],
            "run": task["run"],
            "pooling": "cls_masked_mean",
            "max_length": MAXLEN
        }, sort_keys=True)
    )

def task_data(task):

    if task["split"] == "oof":
        return TRAIN.iloc[
            np.where(FOLDS == task["fold"])[0]
        ].reset_index(drop=True)

    return VAL.copy()

def validate_feature(path, task, df):

    spec = SPECS[task["name"]]

    with np.load(
        path,
        allow_pickle=False
    ) as z:

        require(
            str(z["identity"].item())
            == feature_identity(task),
            "Feature provenance mismatch."
        )

        require(
            np.array_equal(
                z["sample_id"].astype(str),
                df.sample_id.to_numpy(dtype=str)
            ),
            "Feature sample alignment mismatch."
        )

        require(
            np.array_equal(
                z["labels"],
                df.label_id.to_numpy()
            ),
            "Feature label alignment mismatch."
        )

        require(
            z["features"].shape
            == (len(df), 2 * spec["hidden"]),
            "Unexpected feature shape."
        )

        require(
            np.isfinite(z["features"]).all(),
            "Nonfinite representation values."
        )

    return True

def extract_task(task):

    name = task["name"]
    run = task["run"]
    spec = SPECS[name]

    df = task_data(task)

    identity = feature_identity(task)

    path = FEAT / (
        f"{run}_features_{identity[:12]}.npz"
    )

    # Recover already extracted representations.

    candidates = [
        a for a in REMOTE.values()
        if a["name"].startswith(path.stem + "_")
        and a["name"].endswith(".npz")
    ]

    if len(candidates) == 1:

        restored = download(
            candidates[0],
            FEAT
        )

        validate_feature(
            restored, task, df
        )

        print("EXTRACTION SKIPPED:", run)

        return restored

    require(
        len(candidates) <= 1,
        "Ambiguous feature recovery."
    )

    if path.exists():

        validate_feature(path, task, df)
        upload(path)

        return path

    section(f"EXTRACTING {run}")

    cleanup()

    checkpoint_path = download(
        task["checkpoint"]
    )

    # Use the archived tokenizer/config when available.

    tokenizer_reference = (
        task["metadata"]["tokenizer_asset"]
    )

    if isinstance(tokenizer_reference, dict):
        tokenizer_reference = tokenizer_reference["name"]

    tok_asset = [
        a for a in get_assets(task["tag"])
        if a["name"] == tokenizer_reference
    ]

    require(
        len(tok_asset) == 1,
        "Archived tokenizer/config unavailable."
    )

    require(
        tok_asset[0]["digest"]
        == "sha256:" + task["metadata"]["tokenizer_sha256"],
        "Tokenizer archive hash mismatch."
    )

    tok_zip = download(tok_asset[0])

    tok_dir = REC / f"tokenizer_{run}"

    tok_dir.mkdir(exist_ok=True)

    with zipfile.ZipFile(tok_zip) as z:
        z.extractall(tok_dir)

    configs = list(
        tok_dir.rglob("config.json")
    )

    require(
        len(configs) == 1,
        "Expected one archived model config."
    )

    model_dir = configs[0].parent

    tokenizer = AutoTokenizer.from_pretrained(
        str(model_dir),
        local_files_only=True
    )

    config = AutoConfig.from_pretrained(
        str(model_dir),
        local_files_only=True
    )

    require(
        config.hidden_size == spec["hidden"],
        "Hidden dimension mismatch."
    )

    config.num_labels = 3

    model = AutoModelForSequenceClassification.from_config(
        config
    )

    state = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    if (
        isinstance(state, dict)
        and "state_dict" in state
    ):
        state = state["state_dict"]

    elif (
        isinstance(state, dict)
        and "model_state_dict" in state
    ):
        state = state["model_state_dict"]

    if all(
        k.startswith("module.")
        for k in state
    ):
        state = {
            k.removeprefix("module."): v
            for k, v in state.items()
        }

    # Strict loading prevents silently using
    # randomly initialized checkpoint components.

    model.load_state_dict(
        state,
        strict=True
    )

    del state

    model = model.to(
        device=DEVICE,
        dtype=torch.float16
    )

    model.eval()

    for param in model.parameters():
        param.requires_grad_(False)

    text_col = (
        "official_text"
        if spec["official"]
        else "text_norm"
    )

    texts = df[text_col].tolist()

    output = []
    replay_logits = []

    batch_size = spec["batch"]

    with torch.inference_mode():

        for start in range(
            0, len(texts), batch_size
        ):

            enc = tokenizer(
                texts[start:start + batch_size],
                padding="max_length",
                truncation=True,
                max_length=MAXLEN,
                return_tensors="pt"
            )

            enc = {
                k: v.to(DEVICE)
                for k, v in enc.items()
            }

            result = model(
                **enc,
                output_hidden_states=True,
                return_dict=True
            )

            hidden = (
                result.hidden_states[-1].float()
            )

            mask = (
                enc["attention_mask"]
                .unsqueeze(-1)
                .float()
            )

            cls = hidden[:, 0]

            mean = (
                (hidden * mask).sum(dim=1)
                / mask.sum(dim=1).clamp_min(1)
            )

            features = torch.cat(
                [cls, mean],
                dim=1
            )

            output.append(
                features.cpu().numpy().astype(
                    np.float16
                )
            )

            replay_logits.append(
                result.logits.float().cpu().numpy()
            )

            if (
                start // batch_size
            ) % 50 == 0:

                print(
                    f"{run}: "
                    f"{min(start+batch_size, len(texts))}"
                    f"/{len(texts)}"
                )

    features = np.concatenate(
        output, axis=0
    )

    logits = np.concatenate(
        replay_logits, axis=0
    )

    replay_f1 = f1_score(
        df.label_id,
        logits.argmax(axis=1),
        average="macro"
    )

    reference_f1 = (
        task["metadata"]["result"]["macro_f1"]
    )

    delta = float(
        replay_f1 - reference_f1
    )

    print("Archived F1:", reference_f1)
    print("Replayed F1:", replay_f1)
    print("Replay difference:", delta)

    # FP16 inference can introduce small differences.
    # Stop if checkpoint replay differs materially.

    require(
        abs(delta) <= 0.005,
        "Checkpoint replay F1 mismatch exceeds 0.5 pp."
    )

    np.savez_compressed(
        path,
        identity=np.array(identity),
        sample_id=df.sample_id.to_numpy(dtype=str),
        labels=df.label_id.to_numpy(),
        features=features,
        logits=logits.astype(np.float32)
    )

    validate_feature(path, task, df)

    upload(path)

    EXTRACTION_AUDIT.append({
        "run": run,
        "samples": len(df),
        "feature_dimension": features.shape[1],
        "reference_f1": reference_f1,
        "replay_f1": replay_f1,
        "replay_delta": delta,
        "feature_sha256": sha(path)
    })

    del model
    del features
    del output
    del replay_logits
    del logits

    cleanup()

    # Remove large local checkpoint only AFTER
    # extracted features are remotely verified.

    checkpoint_path.unlink(missing_ok=True)

    shutil.rmtree(
        tok_dir,
        ignore_errors=True
    )

    print("COMPLETED:", run)

    return path

FEATURE_PATHS = {}

for task in TASKS:

    FEATURE_PATHS[task["run"]] = extract_task(
        task
    )

    save_json(
        AUDIT / "extraction_progress.json",
        {
            "completed": list(FEATURE_PATHS),
            "total": len(TASKS),
            "audit": EXTRACTION_AUDIT
        }
    )

require(
    len(FEATURE_PATHS) == 12,
    "Representation extraction incomplete."
)

print("All 12 representation sets recovered/extracted.")

# ================================================================
# STEP 413 — REPRESENTATION ALIGNMENT AND PROJECTION
# ================================================================

section("STEP 413 — REPRESENTATION ALIGNMENT AND PROJECTION")

import joblib

XTRAIN = []
XVAL = []

projection_audit = []

for name in MODELS:

    hidden = SPECS[name]["hidden"]

    tr = np.zeros(
        (len(TRAIN), 2 * hidden),
        dtype=np.float32
    )

    covered = np.zeros(
        len(TRAIN),
        dtype=bool
    )

    for fold in range(3):

        ids = np.where(
            FOLDS == fold
        )[0]

        run = f"{name}_oof_fold{fold}"

        with np.load(
            FEATURE_PATHS[run],
            allow_pickle=False
        ) as z:

            require(
                np.array_equal(
                    z["sample_id"].astype(str),
                    TRAIN.iloc[ids].sample_id.to_numpy(
                        dtype=str
                    )
                ),
                "OOF representation alignment failed."
            )

            tr[ids] = z["features"].astype(
                np.float32
            )

        covered[ids] = True

    require(
        covered.all(),
        "Missing OOF representations."
    )

    with np.load(
        FEATURE_PATHS[f"{name}_full"],
        allow_pickle=False
    ) as z:

        require(
            np.array_equal(
                z["sample_id"].astype(str),
                VAL.sample_id.to_numpy(dtype=str)
            ),
            "Validation representation alignment failed."
        )

        va = z["features"].astype(
            np.float32
        )

    # All preprocessing fitted exclusively
    # on OOF training representations.

    scaler = StandardScaler()

    tr_scaled = scaler.fit_transform(tr)
    va_scaled = scaler.transform(va)

    pca = PCA(
        n_components=PCA_DIM,
        svd_solver="randomized",
        random_state=42
    )

    tr_pca = pca.fit_transform(
        tr_scaled
    )

    va_pca = pca.transform(
        va_scaled
    )

    pca_scaler = StandardScaler()

    tr_final = pca_scaler.fit_transform(
        tr_pca
    ).astype(np.float32)

    va_final = pca_scaler.transform(
        va_pca
    ).astype(np.float32)

    XTRAIN.append(tr_final)
    XVAL.append(va_final)

    projection_audit.append({
        "model": name,
        "original_dimension": 2 * hidden,
        "projected_dimension": PCA_DIM,
        "explained_variance": float(
            pca.explained_variance_ratio_.sum()
        ),
        "train_samples": len(tr_final),
        "validation_samples": len(va_final)
    })

    projection_path = FEAT / (
        f"{name}_projection.joblib"
    )

    joblib.dump(
        {
            "scaler": scaler,
            "pca": pca,
            "pca_scaler": pca_scaler
        },
        projection_path,
        compress=3
    )

    upload(projection_path)

    del tr, va
    del tr_scaled, va_scaled
    del tr_pca, va_pca

    cleanup()

XTRAIN = np.stack(
    XTRAIN, axis=1
)

XVAL = np.stack(
    XVAL, axis=1
)

save_table(
    pd.DataFrame(projection_audit),
    "stage29_projection_audit"
)

print(pd.DataFrame(projection_audit))

print("Training representation shape:", XTRAIN.shape)
print("Validation representation shape:", XVAL.shape)

# Representation alignment limitation:
# OOF encoders are separately fine-tuned, whereas
# validation uses full-data fine-tuned encoders.
# Coordinate consistency is not guaranteed.

aligned_path = FEAT / "stage29_aligned_representations.npz"

np.savez_compressed(
    aligned_path,
    train_ids=TRAIN.sample_id.to_numpy(dtype=str),
    val_ids=VAL.sample_id.to_numpy(dtype=str),
    train_labels=YTR,
    val_labels=YVA,
    fold_id=FOLDS,
    train_features=XTRAIN,
    val_features=XVAL,
    train_probabilities=PTRAIN,
    val_probabilities=PVAL
)

upload(aligned_path)

# ================================================================
# STEP 414 — CONVENTIONAL REPRESENTATION BASELINES
# ================================================================

section("STEP 414 — CONVENTIONAL REPRESENTATION BASELINES")

RESULTS = {
    "equal_pair": PAIR_VAL,
    "equal_three": TRIPLE_VAL
}

def logistic_baseline(name, tr, va):

    model = LogisticRegression(
        C=1.0,
        max_iter=2000,
        random_state=42
    )

    model.fit(tr, YTR)

    require(
        np.array_equal(
            model.classes_,
            [0, 1, 2]
        ),
        "Unexpected classifier class order."
    )

    p = normalize_probs(
        model.predict_proba(va)
    )

    RESULTS[name] = p

    path = CKPT / f"{name}.joblib"

    joblib.dump(
        model, path, compress=3
    )

    upload(path)

    print(
        name,
        "macro-F1:",
        round(
            f1_score(
                YVA,
                p.argmax(axis=1),
                average="macro"
            ),
            6
        )
    )

for j, name in enumerate(MODELS):

    RESULTS[f"{name}_original"] = PVAL[:, j]

    logistic_baseline(
        f"{name}_representation_linear",
        XTRAIN[:, j],
        XVAL[:, j]
    )

logistic_baseline(
    "representation_concat_linear",
    XTRAIN.reshape(len(TRAIN), -1),
    XVAL.reshape(len(VAL), -1)
)

LOGTR = np.log(
    np.clip(PTRAIN, 1e-8, 1)
).reshape(len(TRAIN), -1)

LOGVA = np.log(
    np.clip(PVAL, 1e-8, 1)
).reshape(len(VAL), -1)

logistic_baseline(
    "probability_logistic",
    LOGTR,
    LOGVA
)

logistic_baseline(
    "representation_probability_linear",
    np.concatenate([
        XTRAIN.reshape(len(TRAIN), -1),
        LOGTR
    ], axis=1),
    np.concatenate([
        XVAL.reshape(len(VAL), -1),
        LOGVA
    ], axis=1)
)

# ================================================================
# STEP 415 — REPRESENTATION INTERACTION ARCHITECTURE
# ================================================================

section("STEP 415 — REPRESENTATION INTERACTION ARCHITECTURE")

# Candidate architecture:
# Independent backbone projections
# Shared pairwise agreement/disagreement encoder
# Learned reliability weights
# Contextual residual sentiment correction
#
# This is a provisional architecture, not a
# verified novel contribution.

class RepresentationNet(nn.Module):

    def __init__(self, mode="full"):

        super().__init__()

        self.mode = mode

        self.projectors = nn.ModuleList([
            nn.Sequential(
                nn.Linear(PCA_DIM, LATENT),
                nn.LayerNorm(LATENT),
                nn.GELU(),
                nn.Dropout(0.15)
            )
            for _ in range(3)
        ])

        if mode in [
            "full",
            "no_reliability",
            "representation_only"
        ]:

            self.interaction = nn.Sequential(
                nn.Linear(
                    2 * LATENT,
                    LATENT
                ),
                nn.LayerNorm(LATENT),
                nn.GELU(),
                nn.Dropout(0.15)
            )

        if mode in [
            "full",
            "no_interaction"
        ]:

            self.reliability = nn.Sequential(
                nn.Linear(
                    LATENT + 3,
                    32
                ),
                nn.GELU(),
                nn.Linear(32, 1)
            )

        if mode in [
            "full",
            "no_reliability",
            "representation_only"
        ]:
            input_dim = 2 * LATENT
        else:
            input_dim = LATENT

        if mode != "representation_only":
            input_dim += 9

        self.head = nn.Sequential(
            nn.Linear(input_dim, LATENT),
            nn.LayerNorm(LATENT),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(LATENT, 3)
        )

        if mode != "representation_only":
            nn.init.zeros_(
                self.head[-1].weight
            )
            nn.init.zeros_(
                self.head[-1].bias
            )

    def forward(self, x, p):

        h = torch.stack([
            self.projectors[j](x[:, j])
            for j in range(3)
        ], dim=1)

        logp = torch.log(
            p.clamp_min(1e-8)
        )

        if self.mode in [
            "full",
            "no_interaction"
        ]:

            weights = torch.softmax(
                self.reliability(
                    torch.cat([h, logp], dim=-1)
                ).squeeze(-1),
                dim=1
            )

        else:

            weights = torch.full(
                (len(x), 3),
                1 / 3,
                device=x.device,
                dtype=x.dtype
            )

        fused = (
            h * weights.unsqueeze(-1)
        ).sum(dim=1)

        pieces = [fused]

        if self.mode in [
            "full",
            "no_reliability",
            "representation_only"
        ]:

            interactions = []

            for i, j in [
                (0, 1),
                (0, 2),
                (1, 2)
            ]:

                pair = torch.cat([
                    h[:, i] * h[:, j],
                    torch.abs(
                        h[:, i] - h[:, j]
                    )
                ], dim=1)

                interactions.append(
                    self.interaction(pair)
                )

            pieces.append(
                torch.stack(
                    interactions, dim=1
                ).mean(dim=1)
            )

        if self.mode == "representation_only":

            return self.head(
                torch.cat(pieces, dim=1)
            )

        pieces.append(
            logp.flatten(1)
        )

        base = (
            p * weights.unsqueeze(-1)
        ).sum(dim=1)

        residual = self.head(
            torch.cat(pieces, dim=1)
        )

        return (
            torch.log(base.clamp_min(1e-8))
            + residual
        )

def count_parameters(model):
    return sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

TARGET_PARAMS = count_parameters(
    RepresentationNet("full")
)

class GenericRepresentationControl(nn.Module):

    def __init__(self, width, use_probabilities=True):

        super().__init__()

        self.use_probabilities = use_probabilities

        input_dim = 3 * PCA_DIM

        if use_probabilities:
            input_dim += 9

        self.network = nn.Sequential(
            nn.Linear(input_dim, width),
            nn.LayerNorm(width),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(width, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(64, 3)
        )

        if use_probabilities:
            nn.init.zeros_(
                self.network[-1].weight
            )
            nn.init.zeros_(
                self.network[-1].bias
            )

    def forward(self, x, p):

        x = x.flatten(1)

        if self.use_probabilities:

            x = torch.cat([
                x,
                torch.log(
                    p.clamp_min(1e-8)
                ).flatten(1)
            ], dim=1)

            return (
                torch.log(
                    p.mean(dim=1).clamp_min(1e-8)
                )
                + self.network(x)
            )

        return self.network(x)

WIDTH = min(
    range(16, 257),
    key=lambda w: abs(
        count_parameters(
            GenericRepresentationControl(w)
        ) - TARGET_PARAMS
    )
)

GENERIC_PARAMS = count_parameters(
    GenericRepresentationControl(WIDTH)
)

require(
    abs(GENERIC_PARAMS - TARGET_PARAMS)
    / TARGET_PARAMS < 0.02,
    "Generic control capacity mismatch exceeds 2%."
)

print("Proposed parameters:", TARGET_PARAMS)
print("Matched control parameters:", GENERIC_PARAMS)
print("Generic hidden width:", WIDTH)

MODES = [
    "generic_control",
    "representation_only",
    "no_interaction",
    "no_reliability",
    "full"
]

def make_model(mode):

    if mode == "generic_control":
        return GenericRepresentationControl(
            WIDTH
        )

    return RepresentationNet(mode)

# ================================================================
# STEP 416 — MATCHED THREE-SEED TRAINING
# ================================================================

section("STEP 416 — MATCHED THREE-SEED TRAINING")

XT = torch.tensor(
    XTRAIN,
    dtype=torch.float32
)

PT = torch.tensor(
    PTRAIN,
    dtype=torch.float32
)

YT = torch.tensor(
    YTR,
    dtype=torch.long
)

XV = torch.tensor(
    XVAL,
    dtype=torch.float32
)

PV = torch.tensor(
    PVAL,
    dtype=torch.float32
)

TRAINING_LOG = []
MODEL_PARAMETERS = []

def evaluate_net(model):

    model.eval()

    predictions = []

    with torch.inference_mode():

        for start in range(
            0, len(XV), BATCH
        ):

            logits = model(
                XV[start:start+BATCH].to(DEVICE),
                PV[start:start+BATCH].to(DEVICE)
            )

            predictions.append(
                torch.softmax(
                    logits, dim=1
                ).cpu().numpy()
            )

    return normalize_probs(
        np.concatenate(
            predictions, axis=0
        )
    )

for mode in MODES:

    seed_predictions = []

    MODEL_PARAMETERS.append({
        "mode": mode,
        "trainable_parameters": count_parameters(
            make_model(mode)
        )
    })

    for seed in SEEDS:

        set_seed(seed)

        model = make_model(mode).to(DEVICE)

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=LR,
            weight_decay=WD
        )

        history = []

        generator = np.random.default_rng(seed)

        # Fixed epoch schedule. Validation is not
        # used to select the training epoch.

        for epoch in range(EPOCHS):

            model.train()

            order = generator.permutation(
                len(TRAIN)
            )

            total_loss = 0.0
            total_count = 0

            for start in range(
                0, len(order), BATCH
            ):

                ids = order[start:start+BATCH]

                x = XT[ids].to(DEVICE)
                p = PT[ids].to(DEVICE)
                y = YT[ids].to(DEVICE)

                optimizer.zero_grad(
                    set_to_none=True
                )

                logits = model(x, p)

                loss = F.cross_entropy(
                    logits, y
                )

                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    1.0
                )

                optimizer.step()

                total_loss += (
                    loss.item() * len(ids)
                )

                total_count += len(ids)

            history.append({
                "mode": mode,
                "seed": seed,
                "epoch": epoch + 1,
                "training_loss":
                    total_loss / total_count
            })

        probabilities = evaluate_net(model)

        seed_predictions.append(
            probabilities
        )

        RESULTS[
            f"representation_{mode}_seed{seed}"
        ] = probabilities

        checkpoint_path = CKPT / (
            f"representation_{mode}_seed{seed}.pt"
        )

        torch.save({
            "state_dict": {
                k: v.detach().cpu()
                for k, v in model.state_dict().items()
            },
            "mode": mode,
            "seed": seed,
            "protocol_hash": PROTOCOL_HASH,
            "generic_width": WIDTH
        }, checkpoint_path)

        upload(checkpoint_path)

        prediction_path = PRED / (
            f"representation_{mode}_seed{seed}.npz"
        )

        np.savez_compressed(
            prediction_path,
            sample_id=VAL.sample_id.to_numpy(dtype=str),
            labels=YVA,
            probabilities=probabilities
        )

        upload(prediction_path)

        TRAINING_LOG.extend(history)

        print(
            mode,
            seed,
            "macro-F1:",
            round(
                f1_score(
                    YVA,
                    probabilities.argmax(axis=1),
                    average="macro"
                ),
                6
            )
        )

        del model, optimizer
        cleanup()

    RESULTS[f"representation_{mode}"] = (
        normalize_probs(
            np.mean(
                seed_predictions,
                axis=0
            )
        )
    )

save_table(
    pd.DataFrame(TRAINING_LOG),
    "stage29_training_history"
)

save_table(
    pd.DataFrame(MODEL_PARAMETERS),
    "stage29_parameter_counts"
)

# ================================================================
# STEP 417 — STATISTICAL EVALUATION AND FIGURES
# ================================================================

section("STEP 417 — STATISTICAL EVALUATION AND FIGURES")

def ece_score(y, p, bins=15):

    confidence = p.max(axis=1)

    correct = (
        p.argmax(axis=1) == y
    )

    edges = np.linspace(
        0, 1, bins + 1
    )

    score = 0.0

    for j in range(bins):

        mask = (
            (confidence >= edges[j])
            & (
                confidence <= edges[j+1]
                if j == bins - 1
                else confidence < edges[j+1]
            )
        )

        if mask.any():

            score += mask.mean() * abs(
                correct[mask].mean()
                - confidence[mask].mean()
            )

    return float(score)

def metrics(y, p):

    p = normalize_probs(p)

    pred = p.argmax(axis=1)

    class_f1 = f1_score(
        y, pred,
        labels=[0, 1, 2],
        average=None,
        zero_division=0
    )

    return {
        "accuracy": accuracy_score(y, pred),
        "macro_f1": float(class_f1.mean()),
        "negative_f1": float(class_f1[0]),
        "neutral_f1": float(class_f1[1]),
        "positive_f1": float(class_f1[2]),
        "macro_precision": precision_score(
            y, pred,
            labels=[0, 1, 2],
            average="macro",
            zero_division=0
        ),
        "macro_recall": recall_score(
            y, pred,
            labels=[0, 1, 2],
            average="macro",
            zero_division=0
        ),
        "nll": log_loss(
            y, p,
            labels=[0, 1, 2]
        ),
        "brier": float(
            np.mean(
                np.sum(
                    (
                        p - np.eye(3)[y]
                    ) ** 2,
                    axis=1
                )
            )
        ),
        "ece": ece_score(y, p)
    }

# Include previous CSEF-Net results from the
# verified Stage 28BC final archive.

previous_path = recover(
    TAG28,
    "stage28bc_aligned_validation_",
    ".npz"
)

with np.load(
    previous_path,
    allow_pickle=False
) as z:

    print("Previous archive keys:", z.files)

    require(
        "sample_id" in z.files
        and "labels" in z.files,
        "Previous archive alignment keys unavailable."
    )

    previous_index = pd.Index(
        z["sample_id"].astype(str)
    ).get_indexer(
        VAL.sample_id
    )

    require(
        (previous_index >= 0).all(),
        "Previous validation alignment failed."
    )

    require(
        np.array_equal(
            z["labels"][previous_index],
            YVA
        ),
        "Previous validation labels differ."
    )

    recovered_previous = []

    # Support individually stored prediction arrays.

    for name in [
        "fusion_full",
        "fusion_generic_control",
        "fusion_no_boundary",
        "weighted_average",
        "logistic_stacking"
    ]:

        keys = [
            name,
            f"probabilities_{name}",
            f"probs_{name}"
        ]

        for key in keys:

            if key in z.files:

                p = z[key]

                if p.shape == (
                    len(previous_index), 3
                ):

                    RESULTS[
                        f"previous_{name}"
                    ] = normalize_probs(
                        p[previous_index]
                    )

                    recovered_previous.append(name)

                    break

    # Support stacked system prediction archives.

    if not recovered_previous:

        for names_key in [
            "system_names",
            "model_names",
            "names"
        ]:

            if names_key not in z.files:
                continue

            names = z[names_key].astype(str)

            for probs_key in [
                "probabilities",
                "all_probabilities"
            ]:

                if probs_key not in z.files:
                    continue

                p = z[probs_key]

                if p.shape == (
                    len(previous_index),
                    len(names),
                    3
                ):
                    p = p.transpose(1, 0, 2)

                if p.shape != (
                    len(names),
                    len(previous_index),
                    3
                ):
                    continue

                for name in [
                    "fusion_full",
                    "fusion_generic_control",
                    "fusion_no_boundary",
                    "weighted_average",
                    "logistic_stacking"
                ]:

                    if name in names:

                        RESULTS[
                            f"previous_{name}"
                        ] = normalize_probs(
                            p[
                                list(names).index(name),
                                previous_index
                            ]
                        )

                        recovered_previous.append(
                            name
                        )

print(
    "Recovered previous fusion systems:",
    recovered_previous
)

ALL_METRICS = pd.DataFrame([
    {"system": name, **metrics(YVA, p)}
    for name, p in RESULTS.items()
])

ALL_METRICS = ALL_METRICS.sort_values(
    "macro_f1",
    ascending=False
).reset_index(drop=True)

MAIN = ALL_METRICS[
    ~ALL_METRICS.system.str.contains(
        r"_seed\d+$",
        regex=True
    )
].reset_index(drop=True)

save_table(
    ALL_METRICS,
    "stage29_all_seed_metrics"
)

save_table(
    MAIN,
    "stage29_main_metrics"
)

print(MAIN.to_string(index=False))

CANDIDATE = "representation_full"

REFERENCES = [
    name for name in MAIN.system
    if name != CANDIDATE
]

# Paired group bootstrap.

groups = VAL.group_id.to_numpy()

unique_groups, inverse = np.unique(
    groups,
    return_inverse=True
)

group_members = [
    np.where(inverse == j)[0]
    for j in range(len(unique_groups))
]

candidate_pred = RESULTS[
    CANDIDATE
].argmax(axis=1)

def fast_macro_f1(y, pred):

    cm = np.bincount(
        3 * y + pred,
        minlength=9
    ).reshape(3, 3)

    tp = np.diag(cm)

    denom = (
        cm.sum(axis=0)
        + cm.sum(axis=1)
    )

    return np.mean(
        np.divide(
            2 * tp,
            denom,
            out=np.zeros(3, dtype=float),
            where=denom > 0
        )
    )

reference_predictions = {
    name: RESULTS[name].argmax(axis=1)
    for name in REFERENCES
}

boot = np.zeros(
    (BOOTSTRAPS, len(REFERENCES)),
    dtype=np.float32
)

rng = np.random.default_rng(42)

for b in range(BOOTSTRAPS):

    chosen = rng.integers(
        0,
        len(unique_groups),
        size=len(unique_groups)
    )

    ids = np.concatenate([
        group_members[j]
        for j in chosen
    ])

    candidate_f1 = fast_macro_f1(
        YVA[ids],
        candidate_pred[ids]
    )

    for j, name in enumerate(REFERENCES):

        boot[b, j] = (
            candidate_f1
            - fast_macro_f1(
                YVA[ids],
                reference_predictions[name][ids]
            )
        )

    if (b + 1) % 1000 == 0:
        print(
            "Bootstrap:",
            b + 1,
            "/",
            BOOTSTRAPS
        )

paired_rows = []

for j, name in enumerate(REFERENCES):

    ref_pred = reference_predictions[name]

    candidate_correct = (
        candidate_pred == YVA
    )

    reference_correct = (
        ref_pred == YVA
    )

    gained = int(
        (
            candidate_correct
            & ~reference_correct
        ).sum()
    )

    lost = int(
        (
            ~candidate_correct
            & reference_correct
        ).sum()
    )

    pvalue = (
        binomtest(
            gained,
            gained + lost,
            p=0.5
        ).pvalue
        if gained + lost > 0
        else 1.0
    )

    lo, hi = np.quantile(
        boot[:, j],
        [0.025, 0.975]
    )

    paired_rows.append({
        "candidate": CANDIDATE,
        "reference": name,
        "delta_macro_f1": (
            fast_macro_f1(
                YVA, candidate_pred
            )
            - fast_macro_f1(
                YVA, ref_pred
            )
        ),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "gained": gained,
        "lost": lost,
        "mcnemar_p": pvalue
    })

PAIRED = pd.DataFrame(paired_rows)

pvalues = PAIRED.mcnemar_p.to_numpy()

order = np.argsort(pvalues)

adjusted = np.empty_like(pvalues)

adjusted[order] = np.minimum(
    1.0,
    np.maximum.accumulate(
        pvalues[order]
        * (
            len(pvalues)
            - np.arange(len(pvalues))
        )
    )
)

PAIRED["mcnemar_holm_p"] = adjusted

save_table(
    PAIRED,
    "stage29_paired_statistics"
)

print(PAIRED.to_string(index=False))

bootstrap_path = PRED / "stage29_bootstrap.npz"

np.savez_compressed(
    bootstrap_path,
    references=np.array(REFERENCES),
    differences=boot
)

upload(bootstrap_path)

# Neutral sentiment error decomposition.

error_rows = []

for name in MAIN.system:

    pred = RESULTS[name].argmax(axis=1)

    error_rows.append({
        "system": name,
        "errors": int((pred != YVA).sum()),
        "false_neutral": int(
            ((YVA != 1) & (pred == 1)).sum()
        ),
        "missed_neutral": int(
            ((YVA == 1) & (pred != 1)).sum()
        ),
        "polarity_reversal": int(
            (
                (YVA != 1)
                & (pred != 1)
                & (pred != YVA)
            ).sum()
        )
    })

ERRORS = pd.DataFrame(error_rows)

save_table(
    ERRORS,
    "stage29_error_decomposition"
)

# Representation distribution shift diagnostics.
# These are descriptive, not proof of coordinate
# consistency or model generalization.

shift_rows = []

for j, name in enumerate(MODELS):

    train_mean = XTRAIN[:, j].mean(axis=0)
    val_mean = XVAL[:, j].mean(axis=0)

    shift_rows.append({
        "model": name,
        "train_val_mean_shift_l2": float(
            np.linalg.norm(
                train_mean - val_mean
            )
        ),
        "validation_mean_std": float(
            XVAL[:, j].std(axis=0).mean()
        )
    })

    for fold in range(3):

        fold_mean = XTRAIN[
            FOLDS == fold, j
        ].mean(axis=0)

        shift_rows.append({
            "model": f"{name}_fold{fold}",
            "train_val_mean_shift_l2": float(
                np.linalg.norm(
                    fold_mean - val_mean
                )
            ),
            "validation_mean_std": float(
                XVAL[:, j].std(axis=0).mean()
            )
        })

save_table(
    pd.DataFrame(shift_rows),
    "stage29_representation_shift"
)

# Publication-ready figures.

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

plot_df = MAIN.head(15).iloc[::-1]

fig, ax = plt.subplots(
    figsize=(9, 7)
)

ax.barh(
    plot_df.system,
    plot_df.macro_f1 * 100,
    color=[
        "#376B9E"
        if s == CANDIDATE
        else "#A7ADB4"
        for s in plot_df.system
    ]
)

ax.set_xlabel("Macro-F1 (%)")
ax.set_xlim(0, 100)

save_figure(
    fig,
    "stage29_01_macro_f1",
    "Development validation macro-F1 comparison."
)

fig, ax = plt.subplots(
    figsize=(8, 5)
)

selected = MAIN.head(8)

x = np.arange(len(selected))

for i, col in enumerate([
    "negative_f1",
    "neutral_f1",
    "positive_f1"
]):

    ax.bar(
        x + (i-1)*0.25,
        selected[col]*100,
        width=0.25,
        label=col.replace("_f1", "").title()
    )

ax.set_xticks(
    x,
    selected.system,
    rotation=35,
    ha="right"
)

ax.set_ylabel("Class F1 (%)")
ax.legend(frameon=False)

save_figure(
    fig,
    "stage29_02_class_f1",
    "Class-specific sentiment classification performance."
)

fig, ax = plt.subplots(
    figsize=(8, 6)
)

ax.scatter(
    MAIN.ece*100,
    MAIN.macro_f1*100,
    s=35
)

for name in [
    CANDIDATE,
    "representation_generic_control",
    "equal_pair"
]:

    row = MAIN[
        MAIN.system == name
    ].iloc[0]

    ax.annotate(
        name,
        (
            row.ece*100,
            row.macro_f1*100
        ),
        fontsize=8
    )

ax.set_xlabel("Expected calibration error (%)")
ax.set_ylabel("Macro-F1 (%)")

save_figure(
    fig,
    "stage29_03_calibration_tradeoff",
    "Discrimination and calibration trade-off."
)

fig, ax = plt.subplots(
    figsize=(9, 7)
)

pp = PAIRED.sort_values(
    "delta_macro_f1"
)

delta = pp.delta_macro_f1.to_numpy()*100

lower = (
    pp.delta_macro_f1 - pp.ci_low
).to_numpy()*100

upper = (
    pp.ci_high - pp.delta_macro_f1
).to_numpy()*100

ax.errorbar(
    delta,
    np.arange(len(pp)),
    xerr=np.maximum(
        0,
        np.stack([lower, upper])
    ),
    fmt="o",
    capsize=3
)

ax.axvline(
    0,
    color="black",
    linestyle="--"
)

ax.set_yticks(
    np.arange(len(pp)),
    pp.reference
)

ax.set_xlabel("Macro-F1 difference (percentage points)")

save_figure(
    fig,
    "stage29_04_paired_bootstrap",
    "Paired group-bootstrap confidence intervals."
)

fig, ax = plt.subplots(
    figsize=(8, 6)
)

ep = ERRORS.set_index(
    "system"
).loc[
    MAIN.head(8).system
]

bottom = np.zeros(len(ep))

for col in [
    "false_neutral",
    "missed_neutral",
    "polarity_reversal"
]:

    ax.bar(
        ep.index,
        ep[col],
        bottom=bottom,
        label=col.replace("_", " ")
    )

    bottom += ep[col].to_numpy()

ax.tick_params(
    axis="x",
    labelrotation=40
)

plt.setp(
    ax.get_xticklabels(),
    ha="right"
)

ax.set_ylabel("Number of errors")
ax.legend(frameon=False)

save_figure(
    fig,
    "stage29_05_error_decomposition",
    "Neutral-related errors and polarity reversals."
)

fig, ax = plt.subplots(
    figsize=(5, 4.5)
)

cm = confusion_matrix(
    YVA,
    candidate_pred,
    labels=[0, 1, 2]
)

im = ax.imshow(
    cm,
    cmap="Blues"
)

for i in range(3):
    for j in range(3):

        ax.text(
            j, i, cm[i, j],
            ha="center",
            va="center",
            color=(
                "white"
                if cm[i,j] > cm.max()/2
                else "black"
            )
        )

labels = [
    "Negative",
    "Neutral",
    "Positive"
]

ax.set_xticks(range(3), labels)
ax.set_yticks(range(3), labels)

ax.set_xlabel("Predicted label")
ax.set_ylabel("True label")

fig.colorbar(im, ax=ax)

save_figure(
    fig,
    "stage29_06_confusion_matrix",
    "Confusion matrix for the full representation model."
)

fig, ax = plt.subplots(
    figsize=(7, 4)
)

pa = pd.DataFrame(
    projection_audit
)

ax.bar(
    pa.model,
    pa.explained_variance*100
)

ax.set_ylabel("Explained variance (%)")
ax.set_ylim(0, 100)

save_figure(
    fig,
    "stage29_07_projection_variance",
    "OOF-fitted PCA explained variance."
)

fig, ax = plt.subplots(
    figsize=(7, 4.5)
)

history_df = pd.DataFrame(
    TRAINING_LOG
)

for mode in MODES:

    h = history_df[
        history_df["mode"] == mode
    ].groupby(
        "epoch"
    ).training_loss.mean()

    ax.plot(
        h.index,
        h.values,
        label=mode
    )

ax.set_xlabel("Training epoch")
ax.set_ylabel("Mean training loss")
ax.legend(frameon=False)

save_figure(
    fig,
    "stage29_08_training_curves",
    "Fixed-epoch representation classifier training curves."
)

save_json(
    FIG / "figure_captions.json",
    CAPTIONS
)

# ================================================================
# STEP 418 — FINAL DECISION AND BACKUP
# ================================================================

section("STEP 418 — FINAL DECISION AND BACKUP")

main_index = MAIN.set_index("system")

full_metrics = main_index.loc[
    CANDIDATE
].to_dict()

strongest_reference = MAIN[
    MAIN.system != CANDIDATE
].iloc[0]

strongest_name = strongest_reference.system

gain = (
    full_metrics["macro_f1"]
    - strongest_reference.macro_f1
)

primary_comparison = PAIRED[
    PAIRED.reference == strongest_name
].iloc[0]

higher_metrics = [
    "accuracy",
    "macro_f1",
    "macro_precision",
    "macro_recall",
    "negative_f1",
    "neutral_f1",
    "positive_f1"
]

lower_metrics = [
    "nll",
    "brier",
    "ece"
]

improvements = {}

for key in higher_metrics:

    improvements[key] = bool(
        full_metrics[key]
        > strongest_reference[key]
    )

for key in lower_metrics:

    improvements[key] = bool(
        full_metrics[key]
        < strongest_reference[key]
    )

previous_required = {
    "fusion_full",
    "fusion_generic_control",
    "fusion_no_boundary"
}

historical_comparison_complete = (
    previous_required.issubset(
        recovered_previous
    )
)

screening_pass = bool(
    historical_comparison_complete
    and gain >= MIN_GAIN
    and primary_comparison.ci_low > 0
    and all(improvements.values())
)

target_reached = bool(
    full_metrics["macro_f1"] >= DESIRED_F1
)

if not historical_comparison_complete:

    decision = (
        "INCOMPLETE HISTORICAL COMPARISON — "
        "NO SUPERIORITY CLAIM"
    )

elif screening_pass and target_reached:

    decision = (
        "PROMISING DEVELOPMENT SCREEN — "
        "INDEPENDENT CONFIRMATION REQUIRED"
    )

else:

    decision = (
        "STRICT PERFORMANCE REQUIREMENT NOT MET"
    )

summary = {
    "stage": 29,
    "protocol_hash": PROTOCOL_HASH,
    "backbone_checkpoints": len(TASKS),
    "backbone_retraining": False,
    "representation_sets": len(FEATURE_PATHS),
    "training_samples": len(TRAIN),
    "validation_samples": len(VAL),
    "candidate": CANDIDATE,
    "candidate_metrics": full_metrics,
    "best_system": MAIN.iloc[0].system,
    "best_macro_f1": float(
        MAIN.iloc[0].macro_f1
    ),
    "strongest_reference": strongest_name,
    "gain_over_strongest_reference": float(gain),
    "primary_ci_low": float(
        primary_comparison.ci_low
    ),
    "primary_ci_high": float(
        primary_comparison.ci_high
    ),
    "metric_improvements": improvements,
    "minimum_gain": MIN_GAIN,
    "desired_macro_f1": DESIRED_F1,
    "desired_target_reached": target_reached,
    "historical_comparison_complete":
        historical_comparison_complete,
    "screening_gate_pass": screening_pass,
    "novelty_verified": False,
    "independent_superiority_established": False,
    "test_evaluation": False,
    "external_evaluation": False,
    "limitations": [
        "Repeated development validation use",
        "Separately fine-tuned OOF encoder coordinates",
        "OOF versus full-data representation shift",
        "PCA may discard useful linguistic information",
        "Fusion seeds do not represent independent backbone seeds",
        "Candidate novelty not established"
    ],
    "decision": decision,
    "new_figures": len(CAPTIONS),
    "new_figure_files": len(CAPTIONS)*3,
    "google_drive_used": False,
    "manual_saving_required": False
}

final_prediction_path = (
    PRED / "stage29_aligned_predictions.npz"
)

system_names = list(RESULTS)

np.savez_compressed(
    final_prediction_path,
    sample_id=VAL.sample_id.to_numpy(dtype=str),
    labels=YVA,
    group_id=VAL.group_id.to_numpy(),
    system_names=np.array(system_names),
    probabilities=np.stack([
        RESULTS[name]
        for name in system_names
    ], axis=1)
)

upload(final_prediction_path)

save_json(
    AUDIT / "stage29_extraction_audit.json",
    EXTRACTION_AUDIT
)

save_json(
    AUDIT / "stage29_final_summary.json",
    summary
)

# Private archive.
# Large representations already backed up individually.

archive_path = (
    ROOT / "stage29_private_archive.zip"
)

with zipfile.ZipFile(
    archive_path,
    "w",
    compression=zipfile.ZIP_DEFLATED
) as z:

    for folder in [
        TABLE, FIG, AUDIT, PRED, CKPT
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

upload(archive_path)

# Public GitHub synchronization.
# No raw reviews, sample identifiers, private
# representations, predictions or checkpoints.

PUBLIC_LOCAL = (
    WORK / "sentiment_stage29_github"
)

ASKPASS = ROOT / "git_askpass.sh"

ASKPASS.write_text(
    '#!/bin/sh\n'
    'case "$1" in\n'
    '*Username*) echo "x-access-token" ;;\n'
    '*) echo "$GITHUB_STAGE29_TOKEN" ;;\n'
    'esac\n'
)

ASKPASS.chmod(0o700)

git_env = os.environ.copy()

git_env.update({
    "GIT_ASKPASS": str(ASKPASS),
    "GIT_TERMINAL_PROMPT": "0",
    "GITHUB_STAGE29_TOKEN": TOKEN
})

def git(args, cwd=None):

    result = subprocess.run(
        ["git"] + args,
        cwd=cwd,
        env=git_env,
        capture_output=True,
        text=True
    )

    if result.returncode != 0:

        raise RuntimeError(
            result.stderr.replace(
                TOKEN,
                "[REDACTED]"
            )
        )

    return result.stdout.strip()

public_url = (
    f"https://github.com/"
    f"{OWNER}/{PUBLIC_REPO}.git"
)

try:

    if not (PUBLIC_LOCAL / ".git").exists():

        git([
            "clone",
            "--single-branch",
            "--branch", BRANCH,
            public_url,
            str(PUBLIC_LOCAL)
        ])

    else:

        git(
            ["pull", "--ff-only", "origin", BRANCH],
            cwd=PUBLIC_LOCAL
        )

    DEST = PUBLIC_LOCAL / "research_stage29"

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
        config_path,
        DEST / config_path.name
    )

    save_json(
        DEST / "stage29_final_summary.json",
        summary
    )

    git(
        ["config", "user.name", "Research"],
        cwd=PUBLIC_LOCAL
    )

    git(
        [
            "config",
            "user.email",
            "research@users.noreply.github.com"
        ],
        cwd=PUBLIC_LOCAL
    )

    git(
        ["add", "research_stage29"],
        cwd=PUBLIC_LOCAL
    )

    status = git(
        ["status", "--porcelain"],
        cwd=PUBLIC_LOCAL
    )

    if status:

        git([
            "commit", "-m",
            "research: stage29 contextual representation investigation"
        ], cwd=PUBLIC_LOCAL)

        git(
            ["push", "origin", BRANCH],
            cwd=PUBLIC_LOCAL
        )

    local_commit = git(
        ["rev-parse", "HEAD"],
        cwd=PUBLIC_LOCAL
    )

    remote_commit = git(
        [
            "ls-remote",
            "origin",
            f"refs/heads/{BRANCH}"
        ],
        cwd=PUBLIC_LOCAL
    ).split()[0]

    require(
        local_commit == remote_commit,
        "Public GitHub synchronization mismatch."
    )

    summary["github_synchronized"] = True

    summary["final_public_commit"] = (
        local_commit
    )

    summary["github_image_inventory"] = {
        ext: len(
            list(
                PUBLIC_LOCAL.rglob(f"*.{ext}")
            )
        )
        for ext in ["png", "pdf", "svg"]
    }

except Exception as exc:

    summary["github_synchronized"] = False

    summary["public_backup_error"] = (
        str(exc).replace(
            TOKEN,
            "[REDACTED]"
        )
    )

    print(
        "Public backup requires attention:",
        summary["public_backup_error"]
    )

finally:

    ASKPASS.unlink(missing_ok=True)

    git_env.pop(
        "GITHUB_STAGE29_TOKEN",
        None
    )

summary["private_release"] = RELEASE["html_url"]

summary["runtime_minutes"] = (
    time.time() - START29
) / 60

summary_path = AUDIT / "stage29_final_summary.json"

save_json(
    summary_path,
    summary
)

upload(summary_path)

manifest = []

for asset in assets(RELEASE):

    manifest.append({
        "name": asset["name"],
        "size": asset["size"],
        "digest": asset.get("digest"),
        "id": asset["id"]
    })

manifest_path = AUDIT / "stage29_remote_manifest.json"

save_json(
    manifest_path,
    manifest
)

upload(manifest_path)

section("FINAL STAGE 29 RESEARCH REPORT")

print("\nREPRESENTATION PROJECTION")

print(
    pd.DataFrame(
        projection_audit
    ).to_string(index=False)
)

print("\nMAIN SYSTEM RESULTS")

print(
    MAIN.to_string(index=False)
)

print("\nPAIRED STATISTICS")

print(
    PAIRED.to_string(index=False)
)

print("\nFINAL SUMMARY")

print(
    json.dumps(
        summary,
        indent=2,
        default=str
    )
)

print(
    "\nVerified private assets:",
    len(assets(RELEASE))
)

print("Private release:", RELEASE["html_url"])

print("Backbone retraining: NO")
print("Google Drive used: NO")
print("Manual saving required: NO")

section(
    "STAGE 29 COMPLETE — " + decision
)