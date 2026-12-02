# ================================================================
# STAGE 26 — FINAL PERFORMANCE BOTTLENECK INVESTIGATION
# STEPS 366–375
# NO NEW MODEL TRAINING
# ================================================================

import os
import sys
import io
import re
import gc
import json
import time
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
import torch.nn.functional as F

import matplotlib.pyplot as plt

from scipy.special import softmax
from scipy.stats import entropy

from sklearn.metrics import (
    f1_score,
    accuracy_score,
    confusion_matrix,
    silhouette_score,
    balanced_accuracy_score
)

from sklearn.decomposition import PCA
from sklearn.preprocessing import normalize as l2_normalize
from sklearn.neighbors import NearestNeighbors
from sklearn.linear_model import LogisticRegression

from transformers import (
    AutoTokenizer,
    AutoConfig,
    AutoModelForSequenceClassification
)

START26 = time.time()

WORK = Path("/kaggle/working")
INPUT = Path("/kaggle/input")

ROOT26 = WORK / "sentiment_research_stage26"

REC26 = ROOT26 / "recovered"
TABLES26 = ROOT26 / "tables"
AUDIT26 = ROOT26 / "audit"
PRIVATE26 = ROOT26 / "private"
FIGURES26 = ROOT26 / "figures"

for p in [
    REC26, TABLES26, AUDIT26,
    PRIVATE26, FIGURES26
]:
    p.mkdir(parents=True, exist_ok=True)

for fmt in ["png", "pdf", "svg"]:
    (FIGURES26 / fmt).mkdir(exist_ok=True)

OWNER26 = "ankita6876"
PUBLIC26 = "bangla-sentiment-research"
VAULT26 = "bangla-sentiment-research-artifacts"

BRANCH26 = "research/reconstruction-20261127-080232"

PREVIOUS26 = (
    "67c03062ccdbf8c55fc5f9dfe65cf083163a0eff"
)

TAG24 = "stage24-bicl-locked-supervision-v1"
TAG25 = "stage25-bicl-controlled-pilot-v1"
TAG26 = "stage26-final-bottleneck-investigation-v1"

RAW_SHA26 = (
    "4580950af06bbfbe5bd79e20957b63a2e"
    "d122af2a6a3e685b10576d3f70241c5"
)

LABELS26 = ["Negative", "Neutral", "Positive"]
MAP26 = dict(zip(LABELS26, range(3)))

EXPS26 = {
    "E1": "Standard",
    "E2": "Source replay",
    "E3": "Counterfactual CE",
    "E4": "Boundary",
    "E5": "Consistency",
    "E6": "Full BICL"
}

def section26(title):
    print("\n" + "=" * 90)
    print(title)
    print("=" * 90)

def require26(condition, message):
    if not condition:
        raise RuntimeError(message)

def sha26(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(1048576), b""
        ):
            h.update(chunk)
    return h.hexdigest()

def hashtext26(text):
    return hashlib.sha256(
        str(text).encode("utf-8")
    ).hexdigest()

def norm26(text):
    text = unicodedata.normalize(
        "NFC", str(text)
    )
    text = re.sub(
        r"[\u200b\u200c\u200d\u2060\ufeff]",
        "", text
    )
    return re.sub(
        r"\s+", " ", text
    ).strip().casefold()

def json26(path, obj):
    path.write_text(
        json.dumps(
            obj,
            indent=2,
            ensure_ascii=False,
            default=str
        ),
        encoding="utf-8"
    )

def table26(name, data):
    df = (
        data.copy()
        if isinstance(data, pd.DataFrame)
        else pd.DataFrame(data)
    )

    df.to_csv(
        TABLES26 / f"{name}.csv",
        index=False
    )

    (TABLES26 / f"{name}.tex").write_text(
        df.to_latex(
            index=False,
            escape=True,
            float_format="%.4f"
        ),
        encoding="utf-8"
    )
    return df

def macro26(y, p):
    return float(
        f1_score(
            y, p,
            labels=[0, 1, 2],
            average="macro",
            zero_division=0
        )
    )

# ================================================================
# STEP 366 — VERIFIED ARTIFACT RECOVERY
# ================================================================

section26("STEP 366 — VERIFIED ARTIFACT RECOVERY")

require26(
    torch.cuda.is_available(),
    "Enable GPU accelerator."
)

DEVICE26 = torch.device("cuda:0")

TOKEN26 = getpass.getpass(
    "Enter working GitHub token: "
).strip()

require26(bool(TOKEN26), "Empty token.")

S26 = requests.Session()

S26.headers.update({
    "Authorization": f"Bearer {TOKEN26}",
    "Accept": "application/vnd.github+json",
    "X-GitHub-Api-Version": "2022-11-28"
})

API26 = "https://api.github.com"

PUBAPI26 = (
    f"{API26}/repos/{OWNER26}/{PUBLIC26}"
)

PRIVAPI26 = (
    f"{API26}/repos/{OWNER26}/{VAULT26}"
)

def api26(method, url, **kwargs):
    r = S26.request(
        method, url,
        timeout=120,
        **kwargs
    )

    if not r.ok:
        raise RuntimeError(
            f"GitHub HTTP {r.status_code}: "
            + r.text[:400].replace(
                TOKEN26, "[REDACTED]"
            )
        )

    return r

api26("GET", f"{API26}/user")

require26(
    api26("GET", PRIVAPI26).json()["private"],
    "Private vault verification failed."
)

api26(
    "GET",
    f"{PUBAPI26}/commits/{PREVIOUS26}"
)

def paginate26(url):
    result = []
    page = 1

    while True:
        batch = api26(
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

RELEASE_CACHE26 = {}

def assets26(tag):
    if tag not in RELEASE_CACHE26:
        release = api26(
            "GET",
            f"{PRIVAPI26}/releases/tags/{tag}"
        ).json()

        RELEASE_CACHE26[tag] = paginate26(
            f"{PRIVAPI26}/releases/"
            f"{release['id']}/assets"
        )

    return RELEASE_CACHE26[tag]

def download26(asset):
    path = REC26 / asset["name"]

    digest = asset.get("digest", "")

    require26(
        digest.startswith("sha256:"),
        "Remote digest unavailable."
    )

    expected = digest.split(":")[1]

    if not (
        path.exists()
        and path.stat().st_size == asset["size"]
        and sha26(path) == expected
    ):
        r = S26.get(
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
            for chunk in r.iter_content(1048576):
                if chunk:
                    f.write(chunk)

        require26(
            sha26(tmp) == expected,
            f"Download digest mismatch: {path.name}"
        )

        tmp.replace(path)

    require26(
        path.stat().st_size == asset["size"],
        "Asset size mismatch."
    )

    print("Recovered and verified:", path.name)

    return path

def recover26(tag, prefix, suffix):
    matches = [
        a for a in assets26(tag)
        if a["name"].startswith(prefix)
        and a["name"].endswith(suffix)
    ]

    require26(
        len(matches) == 1,
        f"Missing or ambiguous asset: {prefix}"
    )

    return download26(matches[0])

PAIR26 = recover26(
    TAG24,
    "bicl_locked_training_pairs_",
    ".csv"
)

PROTOCOL26 = recover26(
    TAG24,
    "bicl_locked_protocol_",
    ".json"
)

CONFIG26 = recover26(
    TAG25,
    "stage25_config_",
    ".json"
)

PRED26 = recover26(
    TAG25,
    "stage25_aligned_predictions_",
    ".npz"
)

SUMMARY25 = recover26(
    TAG25,
    "stage25_final_summary_",
    ".json"
)

PACKAGE26 = recover26(
    "stage6b-locked-baselines-v1",
    "stage6b_reproducibility_package",
    ".zip"
)

PAIRS26 = pd.read_csv(PAIR26)

C26 = json.loads(CONFIG26.read_text())
PROT26 = json.loads(PROTOCOL26.read_text())
OLD_SUMMARY26 = json.loads(SUMMARY25.read_text())

require26(
    len(PAIRS26) == 177,
    "Unexpected supervision count."
)

require26(
    sha26(PAIR26) == C26["pair_sha256"],
    "Pair integrity failed."
)

require26(
    sha26(PROTOCOL26) == C26["protocol_sha256"],
    "Protocol integrity failed."
)

require26(
    OLD_SUMMARY26["experiments_completed"] == 6,
    "Incomplete Stage 25."
)

print("Stage 25 recovery: PASS")

# ================================================================
# STEP 367 — LOCKED DATASET RECOVERY
# ================================================================

section26("STEP 367 — LOCKED DATASET RECOVERY")

try:
    from normalizer import normalize as bn_normalize26

except ImportError:
    subprocess.check_call([
        sys.executable,
        "-m", "pip", "install", "-q",
        "git+https://github.com/csebuetnlp/normalizer"
    ])

    from normalizer import normalize as bn_normalize26

raw_candidates26 = [
    p for p in INPUT.rglob("BECS Dataset.csv")
    if sha26(p) == RAW_SHA26
]

require26(
    bool(raw_candidates26),
    "Verified original BECS dataset not found."
)

RAW26 = pd.read_csv(raw_candidates26[0])

def zipread26(path, suffix):
    with zipfile.ZipFile(path) as z:
        matches = [
            n for n in z.namelist()
            if n.endswith(suffix)
        ]

        require26(
            len(matches) == 1,
            f"Missing archive member: {suffix}"
        )

        return z.read(matches[0])

def label26(x):
    s = str(x).strip()

    if s in ["0", "1", "2"]:
        return int(s)

    if s in ["0.0", "1.0", "2.0"]:
        return int(float(s))

    return MAP26.get(s.title(), -1)

DATA26 = {}

for split in ["train", "val"]:
    df = pd.read_csv(
        io.BytesIO(
            zipread26(
                PACKAGE26,
                f"partitions/seed42_{split}.csv"
            )
        ),
        dtype={"sample_id": str}
    )

    df["text_norm"] = RAW26.iloc[
        df.raw_row_id.to_numpy(dtype=int)
    ].Bangla.map(norm26).to_numpy()

    require26(
        np.array_equal(
            df.text_norm.map(hashtext26),
            df.sample_id
        ),
        f"Membership mismatch: {split}"
    )

    df["label_id"] = df.Label.map(label26)

    require26(
        df.label_id.isin([0, 1, 2]).all(),
        "Invalid label."
    )

    df["model_text"] = df.text_norm.map(
        bn_normalize26
    )

    DATA26[split] = df.reset_index(drop=True)

TRAIN26 = DATA26["train"]
VAL26 = DATA26["val"]

require26(
    len(TRAIN26) == 9204,
    "Training count mismatch."
)

require26(
    len(VAL26) == 1840,
    "Validation count mismatch."
)

require26(
    not set(TRAIN26.group_id)
    .intersection(VAL26.group_id),
    "Group leakage."
)

require26(
    set(PAIRS26.source_id).issubset(
        set(TRAIN26.sample_id)
    ),
    "Counterfactual source leakage."
)

Y26 = VAL26.label_id.to_numpy(dtype=int)
YT26 = TRAIN26.label_id.to_numpy(dtype=int)

YS26 = PAIRS26.human_source_label.to_numpy(dtype=int)
YC26 = PAIRS26.human_target_label.to_numpy(dtype=int)

CHANGED26 = YS26 != YC26
PRESERVED26 = YS26 == YC26

require26(
    CHANGED26.sum() == 104,
    "Boundary pair count mismatch."
)

require26(
    PRESERVED26.sum() == 73,
    "Preservation pair count mismatch."
)

del RAW26
gc.collect()

print("Training samples:", len(TRAIN26))
print("Validation samples:", len(VAL26))
print("Counterfactual pairs:", len(PAIRS26))
print("Test and external labels accessed: NO")

# ================================================================
# STEP 368 — CROSS-MODEL ERROR STRUCTURE
# ================================================================

section26("STEP 368 — CROSS-MODEL ERROR STRUCTURE")

with np.load(
    PRED26,
    allow_pickle=False
) as p:

    require26(
        np.array_equal(
            p["sample_id"],
            VAL26.sample_id.to_numpy(dtype=str)
        ),
        "Validation ID alignment failed."
    )

    require26(
        np.array_equal(
            p["labels"], Y26
        ),
        "Validation label alignment failed."
    )

    MODEL_NAMES26 = p["model_names"].astype(str)

    PROB26 = {
        name: probs.astype(np.float64)
        for name, probs in zip(
            MODEL_NAMES26,
            p["probabilities"]
        )
    }

require26(
    set(PROB26) == set(EXPS26),
    "Missing model predictions."
)

for name in PROB26:
    PROB26[name] /= PROB26[name].sum(
        axis=1, keepdims=True
    )

PRED_MATRIX26 = np.stack([
    PROB26[e].argmax(axis=1)
    for e in EXPS26
])

CORRECT26 = (
    PRED_MATRIX26 == Y26[None, :]
)

N_CORRECT26 = CORRECT26.sum(axis=0)

ALL_WRONG26 = N_CORRECT26 == 0
ALL_RIGHT26 = N_CORRECT26 == 6

ORACLE26 = N_CORRECT26 > 0

DISAGREEMENT26 = np.zeros(
    (6, 6), dtype=float
)

for i in range(6):
    for j in range(6):
        DISAGREEMENT26[i, j] = np.mean(
            PRED_MATRIX26[i]
            != PRED_MATRIX26[j]
        )

ERROR_DIST26 = table26(
    "26_01_cross_model_correctness",
    [
        {
            "correct_models": k,
            "samples": int(
                (N_CORRECT26 == k).sum()
            )
        }
        for k in range(7)
    ]
)

CLASS_ERRORS26 = table26(
    "26_02_shared_errors_by_class",
    [
        {
            "class": LABELS26[c],
            "samples": int((Y26 == c).sum()),
            "all_models_wrong": int(
                ((Y26 == c) & ALL_WRONG26).sum()
            ),
            "all_models_correct": int(
                ((Y26 == c) & ALL_RIGHT26).sum()
            ),
            "shared_failure_rate": float(
                ALL_WRONG26[Y26 == c].mean()
            )
        }
        for c in range(3)
    ]
)

print(ERROR_DIST26.to_string(index=False))
print(CLASS_ERRORS26.to_string(index=False))

print(
    "Six-model oracle accuracy:",
    float(ORACLE26.mean())
)

print(
    "Samples missed by all six:",
    int(ALL_WRONG26.sum())
)

# Private failure inventory.
# Not authorized for subsequent training.

FAIL26 = VAL26[
    ["sample_id", "group_id",
     "text_norm", "label_id"]
].copy()

FAIL26["correct_models"] = N_CORRECT26

for i, name in enumerate(EXPS26):
    FAIL26[f"{name}_prediction"] = (
        PRED_MATRIX26[i]
    )

FAIL26["mean_confidence"] = np.mean(
    np.stack([
        p.max(axis=1)
        for p in PROB26.values()
    ]),
    axis=0
)

FAIL26["mean_entropy"] = np.mean(
    np.stack([
        entropy(p.T)
        for p in PROB26.values()
    ]),
    axis=0
)

FAIL26["authorized_for_training"] = False

FAIL26.sort_values(
    ["correct_models", "mean_confidence"],
    ascending=[True, False]
).to_csv(
    PRIVATE26 / "validation_failure_inventory.csv",
    index=False
)

# ================================================================
# STEP 369 — COUNTERFACTUAL EXPOSURE AUDIT
# ================================================================

section26("STEP 369 — COUNTERFACTUAL EXPOSURE")

SEED26 = int(C26["seed"])
EPOCHS26 = int(C26["epochs"])
MICRO26 = int(C26["microbatch"])
PAIR_BATCH26 = int(C26["pair_batch"])
MAXLEN26 = int(C26["max_length"])

rng26 = np.random.default_rng(SEED26)

EXPOSURES26 = np.zeros(
    len(PAIRS26), dtype=int
)

for epoch in range(EPOCHS26):

    order = rng26.permutation(len(TRAIN26))

    n_batches = len(
        range(0, len(order), MICRO26)
    )

    pair_order = []

    while len(pair_order) < n_batches*PAIR_BATCH26:
        pair_order.extend(
            rng26.permutation(
                len(PAIRS26)
            ).tolist()
        )

    selected = np.asarray(
        pair_order[:n_batches*PAIR_BATCH26]
    )

    np.add.at(
        EXPOSURES26,
        selected,
        1
    )

EXPOSURE26 = PAIRS26[
    ["pair_id", "source_id",
     "intervention", "combined_weight"]
].copy()

EXPOSURE26["exposures"] = EXPOSURES26

EXPOSURE26["weighted_exposure_proxy"] = (
    EXPOSURES26
    * EXPOSURE26.combined_weight
)

EXPOSURE26.to_csv(
    PRIVATE26 / "counterfactual_exposures.csv",
    index=False
)

EXPOSURE_TABLE26 = table26(
    "26_03_counterfactual_exposure",
    EXPOSURE26.groupby("intervention").agg(
        pairs=("pair_id", "count"),
        total_exposures=("exposures", "sum"),
        mean_exposures=("exposures", "mean"),
        min_exposures=("exposures", "min"),
        max_exposures=("exposures", "max"),
        weighted_exposure_proxy=(
            "weighted_exposure_proxy", "sum"
        )
    ).reset_index()
)

print(EXPOSURE_TABLE26.to_string(index=False))

print(
    "Original sample exposures:",
    len(TRAIN26)*EPOCHS26
)

print(
    "Counterfactual exposures per applicable model:",
    int(EXPOSURES26.sum())
)

print(
    "Mean counterfactual repetitions:",
    float(EXPOSURES26.mean())
)

# This measures schedule exposure, not actual
# gradient contribution or causal influence.

# ================================================================
# STEP 370 — CHECKPOINT INFERENCE AND MEMORIZATION
# ================================================================

section26("STEP 370 — CHECKPOINT INFERENCE")

TOKENIZER26 = AutoTokenizer.from_pretrained(
    C26["backbone"]
)

MODEL_CONFIG26 = AutoConfig.from_pretrained(
    C26["backbone"],
    num_labels=3,
    id2label=dict(enumerate(LABELS26)),
    label2id=MAP26
)

def encode26(texts):
    return TOKENIZER26(
        list(texts),
        padding="max_length",
        truncation=True,
        max_length=MAXLEN26,
        return_tensors="pt"
    )

SOURCE_ENC26 = encode26(
    PAIRS26.source_text.map(norm26)
    .map(bn_normalize26)
)

CF_ENC26 = encode26(
    PAIRS26.candidate_text.map(norm26)
    .map(bn_normalize26)
)

VAL_ENC26 = encode26(VAL26.model_text)

# Full training representations for three models.
TRAIN_ENC26 = encode26(TRAIN26.model_text)

def get_batch26(enc, start, end):
    return {
        k: v[start:end].to(DEVICE26)
        for k, v in enc.items()
    }

@torch.no_grad()
def inference26(model, enc, embeddings=False):

    model.eval()

    n = len(enc["input_ids"])

    logits_list = []
    emb_list = []

    for start in range(0, n, 64):

        batch = get_batch26(
            enc, start, min(start+64, n)
        )

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16
        ):

            out = model(
                **batch,
                output_hidden_states=embeddings,
                return_dict=True
            )

        logits_list.append(
            out.logits.float().cpu().numpy()
        )

        if embeddings:
            h = out.hidden_states[-1].float()

            mask = (
                batch["attention_mask"]
                .unsqueeze(-1).float()
            )

            mean = (
                (h*mask).sum(dim=1)
                / mask.sum(dim=1).clamp_min(1)
            )

            pooled = torch.cat(
                [h[:, 0], mean], dim=-1
            )

            emb_list.append(
                pooled.cpu().numpy()
            )

    logits = np.concatenate(logits_list)

    require26(
        np.isfinite(logits).all(),
        "Nonfinite logits."
    )

    probs = softmax(
        logits.astype(np.float64),
        axis=1
    )

    embs = (
        np.concatenate(emb_list)
        if embeddings else None
    )

    return logits, probs, embs

def jsd26(p, q):
    m = .5*(p+q)

    return .5*(
        np.sum(
            p*np.log(
                np.clip(p, 1e-12, 1)
                / np.clip(m, 1e-12, 1)
            ),
            axis=1
        )
        +
        np.sum(
            q*np.log(
                np.clip(q, 1e-12, 1)
                / np.clip(m, 1e-12, 1)
            ),
            axis=1
        )
    )

MEM_ROWS26 = []
PAIR_ROWS26 = []
REP_ROWS26 = []
REPLAY_ROWS26 = []

for exp in EXPS26:

    section26(
        f"RECOVERING {exp} — {EXPS26[exp]}"
    )

    meta_path = recover26(
        TAG25,
        f"{exp}_seed42_completed_",
        ".json"
    )

    meta = json.loads(meta_path.read_text())

    asset = [
        a for a in assets26(TAG25)
        if a["name"] == meta["checkpoint_asset"]
    ]

    require26(
        len(asset) == 1,
        "Missing checkpoint."
    )

    checkpoint = download26(asset[0])

    require26(
        sha26(checkpoint)
        == meta["checkpoint_sha256"],
        "Checkpoint SHA mismatch."
    )

    model = (
        AutoModelForSequenceClassification
        .from_config(MODEL_CONFIG26)
    )

    state = torch.load(
        checkpoint,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(
        state, strict=True
    )

    del state

    model.to(DEVICE26)
    model.eval()

    # Extract representations only from the
    # baseline, augmentation and full BICL.

    need_embeddings = exp in [
        "E1", "E3", "E6"
    ]

    zv, pv, ev = inference26(
        model,
        VAL_ENC26,
        embeddings=need_embeddings
    )

    archived = PROB26[exp]

    max_difference = float(
        np.max(np.abs(pv-archived))
    )

    replay_agreement = float(
        np.mean(
            pv.argmax(axis=1)
            == archived.argmax(axis=1)
        )
    )

    REPLAY_ROWS26.append({
        "experiment": exp,
        "max_probability_difference":
            max_difference,
        "prediction_agreement":
            replay_agreement
    })

    require26(
        replay_agreement >= .999,
        f"Checkpoint replay failed: {exp}"
    )

    zs, ps, es = inference26(
        model,
        SOURCE_ENC26,
        embeddings=need_embeddings
    )

    zc, pc, ec = inference26(
        model,
        CF_ENC26,
        embeddings=need_embeddings
    )

    src_pred = ps.argmax(axis=1)
    cf_pred = pc.argmax(axis=1)

    src_correct = src_pred == YS26
    cf_correct = cf_pred == YC26

    both_correct = (
        src_correct & cf_correct
    )

    divergence = jsd26(ps, pc)

    rows = np.arange(len(PAIRS26))

    original_gap = (
        zs[rows, YS26]
        - zs[rows, YC26]
    )

    counterfactual_gap = (
        zc[rows, YC26]
        - zc[rows, YS26]
    )

    margin = float(C26["margin"])

    margin_success = (
        (original_gap >= margin)
        & (counterfactual_gap >= margin)
    )

    MEM_ROWS26.append({
        "experiment": exp,
        "source_accuracy":
            float(src_correct.mean()),
        "candidate_accuracy":
            float(cf_correct.mean()),
        "pair_joint_accuracy":
            float(both_correct.mean()),
        "changed_pair_success":
            float(
                both_correct[CHANGED26].mean()
            ),
        "preserved_pair_success":
            float(
                both_correct[PRESERVED26].mean()
            ),
        "neutral_candidate_accuracy":
            float(
                cf_correct[YC26 == 1].mean()
            ),
        "boundary_margin_success":
            float(
                margin_success[CHANGED26].mean()
            ),
        "preserved_mean_jsd":
            float(
                divergence[PRESERVED26].mean()
            ),
        "candidate_true_confidence":
            float(pc[rows, YC26].mean()),
        "validation_accuracy":
            float(
                accuracy_score(
                    Y26, pv.argmax(axis=1)
                )
            ),
        "validation_macro_f1":
            macro26(Y26, pv.argmax(axis=1))
    })

    for i in range(len(PAIRS26)):

        PAIR_ROWS26.append({
            "experiment": exp,
            "pair_id": PAIRS26.pair_id.iloc[i],
            "intervention":
                PAIRS26.intervention.iloc[i],
            "source_label": int(YS26[i]),
            "candidate_label": int(YC26[i]),
            "source_correct": bool(src_correct[i]),
            "candidate_correct": bool(cf_correct[i]),
            "joint_correct": bool(both_correct[i]),
            "candidate_true_confidence":
                float(pc[i, YC26[i]]),
            "jsd": float(divergence[i]),
            "margin_success":
                bool(margin_success[i])
        })

    np.savez_compressed(
        PRIVATE26 / f"{exp}_pair_predictions.npz",
        pair_id=PAIRS26.pair_id.to_numpy(dtype=str),
        source_probabilities=ps.astype(np.float32),
        candidate_probabilities=pc.astype(np.float32),
        source_labels=YS26,
        candidate_labels=YC26
    )

    if need_embeddings:

        _, _, et = inference26(
            model,
            TRAIN_ENC26,
            embeddings=True
        )

        np.savez_compressed(
            PRIVATE26 / f"{exp}_representations.npz",
            train_ids=TRAIN26.sample_id.to_numpy(
                dtype=str
            ),
            val_ids=VAL26.sample_id.to_numpy(
                dtype=str
            ),
            train_embeddings=et.astype(np.float16),
            val_embeddings=ev.astype(np.float16),
            source_embeddings=es.astype(np.float16),
            candidate_embeddings=ec.astype(np.float16)
        )

        del et, ev, es, ec

    print(
        pd.DataFrame(MEM_ROWS26)
        .round(4).to_string(index=False)
    )

    del model

    gc.collect()
    torch.cuda.empty_cache()

    # Checkpoint already exists in verified vault.
    # Remove the temporary local copy.
    checkpoint.unlink()

MEM26 = table26(
    "26_04_counterfactual_memorization",
    MEM_ROWS26
)

REPLAY26 = table26(
    "26_05_checkpoint_replay",
    REPLAY_ROWS26
)

PAIR_DETAIL26 = pd.DataFrame(PAIR_ROWS26)

PAIR_DETAIL26.to_csv(
    PRIVATE26 / "pair_level_diagnostics.csv",
    index=False
)

PAIR_TYPE26 = table26(
    "26_06_intervention_performance",
    PAIR_DETAIL26.groupby(
        ["experiment", "intervention"]
    ).agg(
        pairs=("pair_id", "count"),
        candidate_accuracy=(
            "candidate_correct", "mean"
        ),
        joint_accuracy=("joint_correct", "mean"),
        mean_confidence=(
            "candidate_true_confidence", "mean"
        ),
        mean_jsd=("jsd", "mean")
    ).reset_index()
)

# ================================================================
# STEP 371 — REPRESENTATION SEPARABILITY
# ================================================================

section26("STEP 371 — REPRESENTATION SEPARABILITY")

PCA_POINTS26 = {}

for exp in ["E1", "E3", "E6"]:

    path = PRIVATE26 / f"{exp}_representations.npz"

    with np.load(
        path,
        allow_pickle=False
    ) as p:

        require26(
            np.array_equal(
                p["train_ids"],
                TRAIN26.sample_id.to_numpy(dtype=str)
            ),
            "Training representation alignment failed."
        )

        require26(
            np.array_equal(
                p["val_ids"],
                VAL26.sample_id.to_numpy(dtype=str)
            ),
            "Validation representation alignment failed."
        )

        et = p["train_embeddings"].astype(np.float32)
        ev = p["val_embeddings"].astype(np.float32)
        es = p["source_embeddings"].astype(np.float32)
        ec = p["candidate_embeddings"].astype(np.float32)

    et = l2_normalize(et)
    ev = l2_normalize(ev)

    # PCA fitted exclusively on training features.

    pca = PCA(
        n_components=64,
        random_state=42,
        svd_solver="randomized"
    )

    zt = pca.fit_transform(et)
    zv = pca.transform(ev)

    # Linear probe: diagnostic only.
    # Not selected as a new proposed model.

    probe = LogisticRegression(
        C=1.0,
        max_iter=2000,
        random_state=42
    )

    probe.fit(zt, YT26)

    probe_pred = probe.predict(zv)

    nn26 = NearestNeighbors(
        n_neighbors=15,
        metric="cosine",
        algorithm="brute",
        n_jobs=-1
    )

    nn26.fit(et)

    distances, neighbors = nn26.kneighbors(ev)

    neighbor_labels = YT26[neighbors]

    purity = np.mean(
        neighbor_labels == Y26[:, None],
        axis=1
    )

    centroids = np.stack([
        et[YT26 == c].mean(axis=0)
        for c in range(3)
    ])

    centroids = l2_normalize(centroids)

    similarities = ev @ centroids.T

    centroid_pred = similarities.argmax(axis=1)

    es = l2_normalize(es)
    ec = l2_normalize(ec)

    pair_cosine = np.sum(
        es*ec, axis=1
    )

    sil = silhouette_score(
        ev,
        Y26,
        metric="cosine"
    )

    REP_ROWS26.append({
        "experiment": exp,
        "validation_silhouette": float(sil),
        "linear_probe_macro_f1":
            macro26(Y26, probe_pred),
        "centroid_macro_f1":
            macro26(Y26, centroid_pred),
        "mean_neighbor_purity":
            float(purity.mean()),
        "negative_neighbor_purity":
            float(purity[Y26 == 0].mean()),
        "neutral_neighbor_purity":
            float(purity[Y26 == 1].mean()),
        "positive_neighbor_purity":
            float(purity[Y26 == 2].mean()),
        "changed_pair_cosine":
            float(pair_cosine[CHANGED26].mean()),
        "preserved_pair_cosine":
            float(pair_cosine[PRESERVED26].mean()),
        "pca_explained_variance_64":
            float(
                pca.explained_variance_ratio_.sum()
            )
    })

    PCA_POINTS26[exp] = zv[:, :2].copy()

    np.savez_compressed(
        PRIVATE26 / f"{exp}_representation_diagnostics.npz",
        sample_id=VAL26.sample_id.to_numpy(dtype=str),
        labels=Y26,
        pca_coordinates=zv[:, :2],
        neighbor_purity=purity,
        centroid_similarity=similarities,
        linear_probe_prediction=probe_pred,
        pair_cosine=pair_cosine
    )

    del et, ev, es, ec, zt, zv
    gc.collect()

REP26 = table26(
    "26_07_representation_separability",
    REP_ROWS26
)

print(REP26.to_string(index=False))

# ================================================================
# STEP 372 — NEUTRAL BOUNDARY DIAGNOSTICS
# ================================================================

section26("STEP 372 — NEUTRAL BOUNDARY DIAGNOSTICS")

BOUNDARY_ROWS26 = []
THRESHOLD_ROWS26 = []

# Diagnostic threshold sweep only.
# These validation-derived thresholds must not
# be treated as independently confirmed results.

BIAS_GRID26 = np.linspace(-1.5, 1.5, 61)

for exp, probs in PROB26.items():

    pred = probs.argmax(axis=1)

    neutral_score = probs[:, 1]

    polar_score = np.maximum(
        probs[:, 0],
        probs[:, 2]
    )

    neutral_margin = (
        np.log(np.clip(neutral_score, 1e-12, 1))
        - np.log(np.clip(polar_score, 1e-12, 1))
    )

    neutral_correct = (
        (Y26 == 1) & (pred == 1)
    )

    missed_neutral = (
        (Y26 == 1) & (pred != 1)
    )

    false_neutral = (
        (Y26 != 1) & (pred == 1)
    )

    polar_correct = (
        (Y26 != 1) & (pred == Y26)
    )

    for name, mask in [
        ("correct_neutral", neutral_correct),
        ("missed_neutral", missed_neutral),
        ("false_neutral", false_neutral),
        ("correct_polar", polar_correct)
    ]:

        BOUNDARY_ROWS26.append({
            "experiment": exp,
            "category": name,
            "samples": int(mask.sum()),
            "mean_neutral_probability":
                float(neutral_score[mask].mean())
                if mask.any() else np.nan,
            "mean_neutral_log_margin":
                float(neutral_margin[mask].mean())
                if mask.any() else np.nan
        })

    logp = np.log(
        np.clip(probs, 1e-12, 1)
    )

    for bias in BIAS_GRID26:

        adjusted = logp.copy()
        adjusted[:, 1] += bias

        pred_bias = adjusted.argmax(axis=1)

        THRESHOLD_ROWS26.append({
            "experiment": exp,
            "neutral_logit_bias": float(bias),
            "macro_f1":
                macro26(Y26, pred_bias),
            "neutral_f1": float(
                f1_score(
                    Y26 == 1,
                    pred_bias == 1,
                    zero_division=0
                )
            ),
            "false_neutral": int(
                (
                    (Y26 != 1)
                    & (pred_bias == 1)
                ).sum()
            ),
            "missed_neutral": int(
                (
                    (Y26 == 1)
                    & (pred_bias != 1)
                ).sum()
            ),
            "predicted_neutral_fraction":
                float((pred_bias == 1).mean())
        })

BOUNDARY26 = table26(
    "26_08_neutral_boundary",
    BOUNDARY_ROWS26
)

THRESHOLD26 = table26(
    "26_09_neutral_bias_diagnostic",
    THRESHOLD_ROWS26
)

# Do not lock or deploy any threshold.
# Summarize only the potential diagnostic gain.

THRESHOLD_BEST26 = []

for exp, group in THRESHOLD26.groupby("experiment"):

    best = group.loc[group.macro_f1.idxmax()]

    baseline = macro26(
        Y26, PROB26[exp].argmax(axis=1)
    )

    THRESHOLD_BEST26.append({
        "experiment": exp,
        "original_macro_f1": baseline,
        "best_in_sample_diagnostic_f1":
            float(best.macro_f1),
        "diagnostic_gain":
            float(best.macro_f1-baseline),
        "diagnostic_bias":
            float(best.neutral_logit_bias),
        "independent_confirmation": False
    })

BIAS_SUMMARY26 = table26(
    "26_10_boundary_diagnostic_summary",
    THRESHOLD_BEST26
)

print(BOUNDARY26.to_string(index=False))
print(BIAS_SUMMARY26.to_string(index=False))

# ================================================================
# STEP 373 — TRAINING LABEL RELIABILITY AUDIT
# ================================================================

section26("STEP 373 — TRAINING LABEL RELIABILITY")

OOF26 = recover26(
    "stage7de-dgsl-screening-v1",
    "locked_oof_",
    ".npz"
)

with np.load(
    OOF26,
    allow_pickle=False
) as p:

    ids = p["sample_id"].astype(str)

    require26(
        len(np.unique(ids)) == len(ids),
        "Duplicate OOF IDs."
    )

    require26(
        set(ids) == set(TRAIN26.sample_id),
        "OOF membership mismatch."
    )

    idx_map = dict(
        zip(ids, range(len(ids)))
    )

    order = np.asarray([
        idx_map[s]
        for s in TRAIN26.sample_id
    ])

    oof_probs = p["probabilities"][order].astype(
        np.float64
    )

    oof_labels = p["labels"][order].astype(int)

require26(
    np.array_equal(oof_labels, YT26),
    "OOF label mismatch."
)

oof_probs /= oof_probs.sum(
    axis=1, keepdims=True
)

oof_pred = oof_probs.argmax(axis=1)
oof_conf = oof_probs.max(axis=1)

oof_wrong = oof_pred != YT26

oof_true = oof_probs[
    np.arange(len(YT26)), YT26
]

oof_entropy = entropy(oof_probs.T)

OOF_ROWS26 = []

for c in range(3):

    mask = YT26 == c

    OOF_ROWS26.append({
        "class": LABELS26[c],
        "samples": int(mask.sum()),
        "oof_errors": int(
            (mask & oof_wrong).sum()
        ),
        "oof_error_rate":
            float(oof_wrong[mask].mean()),
        "mean_true_label_probability":
            float(oof_true[mask].mean()),
        "mean_entropy":
            float(oof_entropy[mask].mean()),
        "wrong_confidence_ge_0_8": int(
            (
                mask
                & oof_wrong
                & (oof_conf >= .8)
            ).sum()
        )
    })

OOF_TABLE26 = table26(
    "26_11_training_label_difficulty",
    OOF_ROWS26
)

TRAIN_AUDIT26 = TRAIN26[
    ["sample_id", "group_id",
     "text_norm", "label_id"]
].copy()

TRAIN_AUDIT26["oof_prediction"] = oof_pred
TRAIN_AUDIT26["oof_confidence"] = oof_conf
TRAIN_AUDIT26["oof_true_probability"] = oof_true
TRAIN_AUDIT26["oof_entropy"] = oof_entropy
TRAIN_AUDIT26["oof_wrong"] = oof_wrong

# Disagreement is not proof of incorrect annotation.

TRAIN_AUDIT26["verified_label_error"] = False

TRAIN_AUDIT26.sort_values(
    ["oof_wrong", "oof_confidence"],
    ascending=False
).to_csv(
    PRIVATE26 / "training_label_review_inventory.csv",
    index=False
)

print(OOF_TABLE26.to_string(index=False))

print(
    "OOF training macro-F1:",
    macro26(YT26, oof_pred)
)

# ================================================================
# STEP 374 — PUBLICATION FIGURES
# ================================================================

section26("STEP 374 — PUBLICATION FIGURES")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "svg.fonttype": "none"
})

FIG_MANIFEST26 = []

def savefig26(fig, name, caption):

    fig.tight_layout()

    for fmt in ["png", "pdf", "svg"]:

        path = FIGURES26 / fmt / f"{name}.{fmt}"

        fig.savefig(
            path,
            dpi=600 if fmt == "png" else None,
            bbox_inches="tight",
            facecolor="white"
        )

        FIG_MANIFEST26.append({
            "name": name,
            "format": fmt,
            "path": str(path.relative_to(ROOT26)),
            "sha256": sha26(path),
            "caption": caption
        })

    plt.show()
    plt.close(fig)

# Figure 1 — shared model failures.

fig, ax = plt.subplots(figsize=(7, 4))

bars = ax.bar(
    ERROR_DIST26.correct_models,
    ERROR_DIST26.samples
)

ax.bar_label(bars, fontsize=9)

ax.set_xlabel("Number of correct models")
ax.set_ylabel("Validation samples")

savefig26(
    fig,
    "26_01_shared_model_failures",
    "Distribution of correctly predicting models "
    "across the six controlled conditions."
)

# Figure 2 — model disagreement.

fig, ax = plt.subplots(figsize=(6, 5))

im = ax.imshow(
    DISAGREEMENT26,
    cmap="Blues",
    vmin=0
)

for i in range(6):
    for j in range(6):
        ax.text(
            j, i,
            f"{100*DISAGREEMENT26[i,j]:.1f}%",
            ha="center",
            va="center",
            fontsize=9
        )

ax.set_xticks(range(6), list(EXPS26))
ax.set_yticks(range(6), list(EXPS26))

fig.colorbar(im, ax=ax)

savefig26(
    fig,
    "26_02_prediction_disagreement",
    "Pairwise prediction disagreement between "
    "the six Stage 25 models."
)

# Figure 3 — class-specific shared failure.

fig, ax = plt.subplots(figsize=(6, 4))

bars = ax.bar(
    CLASS_ERRORS26["class"],
    CLASS_ERRORS26.shared_failure_rate
)

ax.bar_label(bars, fmt="%.3f")

ax.set_ylabel("Shared failure fraction")

savefig26(
    fig,
    "26_03_shared_failure_by_class",
    "Fraction of each sentiment class missed "
    "by all six models."
)

# Figure 4 — counterfactual repetitions.

fig, ax = plt.subplots(figsize=(7, 4))

values, counts = np.unique(
    EXPOSURES26,
    return_counts=True
)

ax.bar(values, counts)

ax.set_xlabel("Counterfactual exposures")
ax.set_ylabel("Unique pairs")

savefig26(
    fig,
    "26_04_counterfactual_repetition",
    "Reconstructed counterfactual exposure "
    "frequency under the locked schedule."
)

# Figure 5 — training-pair fit versus validation.

fig, ax = plt.subplots(figsize=(9, 4))

x = np.arange(len(MEM26))

ax.bar(
    x-.2,
    MEM26.candidate_accuracy,
    .4,
    label="Candidate accuracy"
)

ax.bar(
    x+.2,
    MEM26.validation_accuracy,
    .4,
    label="Validation accuracy"
)

ax.set_xticks(x, MEM26.experiment)
ax.set_ylim(0, 1.05)
ax.set_ylabel("Accuracy")
ax.legend(frameon=False)

savefig26(
    fig,
    "26_05_pair_fit_generalization",
    "Accuracy on counterfactual candidates versus "
    "validation data. The two sets differ in difficulty."
)

# Figure 6 — boundary margin satisfaction.

fig, ax = plt.subplots(figsize=(7, 4))

ax.bar(
    MEM26.experiment,
    MEM26.boundary_margin_success
)

ax.set_ylim(0, 1.05)
ax.set_ylabel("Margin satisfaction fraction")

savefig26(
    fig,
    "26_06_boundary_margin_satisfaction",
    "Fraction of label-changing training pairs "
    "satisfying both logit-margin constraints."
)

# Figure 7 — consistency divergence.

fig, ax = plt.subplots(figsize=(7, 4))

ax.bar(
    MEM26.experiment,
    MEM26.preserved_mean_jsd
)

ax.set_ylabel("Mean Jensen–Shannon divergence")

savefig26(
    fig,
    "26_07_preservation_consistency",
    "Predictive divergence across sentiment-preserving "
    "training pairs."
)

# Figures 8–10 — representation projections.

for exp in ["E1", "E3", "E6"]:

    fig, ax = plt.subplots(figsize=(6, 5))

    xy = PCA_POINTS26[exp]

    for c in range(3):

        mask = Y26 == c

        ax.scatter(
            xy[mask, 0],
            xy[mask, 1],
            s=9,
            alpha=.4,
            label=LABELS26[c],
            rasterized=True
        )

    ax.set_xlabel("Principal component 1")
    ax.set_ylabel("Principal component 2")
    ax.legend(frameon=False)

    savefig26(
        fig,
        f"26_pca_{exp}",
        f"Validation representation projection for "
        f"{exp}; PCA fitted on training representations."
    )

# Figure 11 — neighborhood purity.

fig, ax = plt.subplots(figsize=(8, 4))

x = np.arange(len(REP26))

for j, c in enumerate(LABELS26):

    ax.bar(
        x+(j-1)*.25,
        REP26[f"{c.lower()}_neighbor_purity"],
        .25,
        label=c
    )

ax.set_xticks(x, REP26.experiment)
ax.set_ylabel("Training-neighbor label purity")
ax.legend(frameon=False)

savefig26(
    fig,
    "26_11_neighborhood_purity",
    "Class-wise purity of the 15 nearest "
    "training representations."
)

# Figure 12 — diagnostic neutral boundary sweep.

fig, ax = plt.subplots(figsize=(8, 4))

for exp, group in THRESHOLD26.groupby("experiment"):

    ax.plot(
        group.neutral_logit_bias,
        group.macro_f1,
        label=exp
    )

ax.axvline(
    0, linestyle="--", color="gray"
)

ax.set_xlabel("Added neutral logit bias")
ax.set_ylabel("Validation macro-F1")
ax.legend(frameon=False, ncol=3)

savefig26(
    fig,
    "26_12_neutral_boundary_sensitivity",
    "Exploratory validation sensitivity to a neutral "
    "logit offset; not independently validated."
)

# Figure 13 — OOF class difficulty.

fig, ax = plt.subplots(figsize=(6, 4))

bars = ax.bar(
    OOF_TABLE26["class"],
    OOF_TABLE26.oof_error_rate
)

ax.bar_label(bars, fmt="%.3f")

ax.set_ylabel("Out-of-fold training error rate")

savefig26(
    fig,
    "26_13_oof_training_difficulty",
    "Class-specific training difficulty estimated "
    "from previously locked out-of-fold predictions."
)

table26(
    "26_12_figure_manifest",
    FIG_MANIFEST26
)

# ================================================================
# STEP 375 — SCIENTIFIC SYNTHESIS AND PERMANENT BACKUP
# ================================================================

section26("STEP 375 — FINAL SCIENTIFIC SYNTHESIS")

m = MEM26.set_index("experiment")
r = REP26.set_index("experiment")
o = OOF_TABLE26.set_index("class")

SUMMARY26 = {
    "stage": 26,
    "models_recovered": 6,
    "training_samples": len(TRAIN26),
    "validation_samples": len(VAL26),
    "counterfactual_pairs": len(PAIRS26),
    "counterfactual_exposures":
        int(EXPOSURES26.sum()),
    "mean_pair_repetitions":
        float(EXPOSURES26.mean()),
    "all_six_models_wrong":
        int(ALL_WRONG26.sum()),
    "all_six_models_correct":
        int(ALL_RIGHT26.sum()),
    "oracle_accuracy":
        float(ORACLE26.mean()),
    "standard_candidate_accuracy":
        float(m.loc["E1", "candidate_accuracy"]),
    "augmentation_candidate_accuracy":
        float(m.loc["E3", "candidate_accuracy"]),
    "bicl_candidate_accuracy":
        float(m.loc["E6", "candidate_accuracy"]),
    "bicl_validation_macro_f1":
        float(m.loc["E6", "validation_macro_f1"]),
    "bicl_boundary_margin_success":
        float(m.loc["E6", "boundary_margin_success"]),
    "standard_neutral_neighbor_purity":
        float(r.loc["E1", "neutral_neighbor_purity"]),
    "augmentation_neutral_neighbor_purity":
        float(r.loc["E3", "neutral_neighbor_purity"]),
    "bicl_neutral_neighbor_purity":
        float(r.loc["E6", "neutral_neighbor_purity"]),
    "neutral_oof_error_rate":
        float(o.loc["Neutral", "oof_error_rate"]),
    "negative_oof_error_rate":
        float(o.loc["Negative", "oof_error_rate"]),
    "positive_oof_error_rate":
        float(o.loc["Positive", "oof_error_rate"]),
    "largest_in_sample_bias_diagnostic_gain":
        float(BIAS_SUMMARY26.diagnostic_gain.max()),
    "new_neural_training": False,
    "diagnostic_linear_probes_fitted": 3,
    "alternative_backbone_evaluated": False,
    "test_evaluation": False,
    "external_evaluation": False,
    "label_errors_human_verified": False,
    "counterfactual_memorization_causally_established":
        False,
    "novelty_verified": False,
    "superiority_established": False,
    "stage25_screening_gate_pass": False,
    "new_figures": len(FIG_MANIFEST26)//3,
    "new_figure_files": len(FIG_MANIFEST26),
    "decision":
        "DIAGNOSTICS COMPLETE — REVIEW EVIDENCE "
        "BEFORE FURTHER TRAINING"
}

json26(
    AUDIT26 / "stage26_summary.json",
    SUMMARY26
)

LIMITATIONS26 = """
STAGE 26 INTERPRETATION LIMITATIONS

1. All validation analyses are exploratory.
2. Training-pair accuracy does not by itself prove memorization.
3. Counterfactual repetition is reconstructed from the
   locked schedule, not measured gradient influence.
4. OOF disagreement is not proof of label corruption.
5. Representation purity depends on the chosen representation
   and distance metric.
6. PCA is a visualization, not proof of class separability.
7. Neutral bias sweeps use the development labels and are
   not independently validated performance improvements.
8. No new backbone was evaluated.
9. No new neural network was trained.
10. Three diagnostic linear probes were fitted on training
    representations.
11. No validation failure examples are authorized for training.
12. BICL superiority remains unestablished.
13. The supervision has AI-assisted annotation provenance
    and no independent second-reviewer confirmation.
14. Checkpoint replay uses prediction agreement as its
    acceptance criterion; numerical deviations are recorded.
"""

(AUDIT26 / "interpretation_limitations.txt").write_text(
    LIMITATIONS26,
    encoding="utf-8"
)

# Preserve the executed source.

history26 = get_ipython().user_ns.get("In", [])

source_candidates26 = [
    cell for cell in history26
    if "STAGE 26 — FINAL PERFORMANCE BOTTLENECK" in cell
    and "STEP 375" in cell
    and len(cell) > 10000
]

require26(
    bool(source_candidates26),
    "Executed source recovery failed."
)

SOURCE26 = ROOT26 / "stage26_complete.py"

SOURCE26.write_text(
    source_candidates26[-1],
    encoding="utf-8"
)

require26(
    TOKEN26 not in SOURCE26.read_text(),
    "Credential detected in source."
)

# Create private release.

response26 = S26.get(
    f"{PRIVAPI26}/releases/tags/{TAG26}",
    timeout=60
)

if response26.status_code == 404:

    RELEASE26 = api26(
        "POST",
        f"{PRIVAPI26}/releases",
        json={
            "tag_name": TAG26,
            "name": "Stage 26 Bottleneck Investigation",
            "draft": False,
            "prerelease": False
        }
    ).json()

else:

    response26.raise_for_status()
    RELEASE26 = response26.json()

REMOTE26 = []

def upload26(path):

    digest = sha26(path)

    name = (
        f"{path.stem}_{digest[:12]}"
        f"{path.suffix}"
    )

    existing = [
        a for a in paginate26(
            f"{PRIVAPI26}/releases/"
            f"{RELEASE26['id']}/assets"
        )
        if a["name"] == name
    ]

    if existing:
        asset = existing[0]

    else:
        with open(path, "rb") as f:

            response = S26.post(
                RELEASE26["upload_url"].split("{")[0],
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

    remote = api26(
        "GET",
        f"{PRIVAPI26}/releases/assets/{asset['id']}"
    ).json()

    require26(
        remote.get("digest") == "sha256:" + digest,
        "Remote SHA256 mismatch."
    )

    require26(
        remote["size"] == path.stat().st_size,
        "Remote size mismatch."
    )

    REMOTE26.append({
        "name": name,
        "asset_id": remote["id"],
        "sha256": digest,
        "size_bytes": remote["size"]
    })

    print("Remote verified:", name)

# Private archive includes representations,
# individual predictions and raw-text diagnostics.

ARCHIVE26 = WORK / "stage26_private_archive.zip"

with zipfile.ZipFile(
    ARCHIVE26,
    "w",
    compression=zipfile.ZIP_DEFLATED
) as z:

    for folder in [
        TABLES26, AUDIT26,
        PRIVATE26, FIGURES26
    ]:

        for path in folder.rglob("*"):

            if path.is_file():

                z.write(
                    path,
                    path.relative_to(ROOT26)
                )

    z.write(SOURCE26, SOURCE26.name)

with zipfile.ZipFile(ARCHIVE26) as z:

    require26(
        z.testzip() is None,
        "Private archive integrity failed."
    )

upload26(ARCHIVE26)
upload26(SOURCE26)

# Public GitHub backup.
# Only aggregate statistics, figures and code.

REPO26 = WORK / "sentiment_stage26_github"

AUTH26 = base64.b64encode(
    f"x-access-token:{TOKEN26}".encode()
).decode()

ENV26 = os.environ.copy()

ENV26.update({
    "GIT_TERMINAL_PROMPT": "0",
    "GIT_CONFIG_COUNT": "1",
    "GIT_CONFIG_KEY_0":
        "http.https://github.com/.extraheader",
    "GIT_CONFIG_VALUE_0":
        f"AUTHORIZATION: basic {AUTH26}"
})

def git26(*args, cwd=None):

    result = subprocess.run(
        ["git", *args],
        cwd=cwd,
        env=ENV26,
        capture_output=True,
        text=True
    )

    if result.returncode:
        raise RuntimeError(
            (
                result.stdout + result.stderr
            ).replace(
                TOKEN26, "[REDACTED]"
            ).replace(
                AUTH26, "[REDACTED]"
            )[:1500]
        )

    return result.stdout.strip()

if not REPO26.exists():

    git26(
        "clone",
        "--branch", BRANCH26,
        "--single-branch",
        f"https://github.com/{OWNER26}/{PUBLIC26}.git",
        str(REPO26)
    )

else:

    require26(
        git26(
            "branch",
            "--show-current",
            cwd=REPO26
        ) == BRANCH26,
        "Unexpected branch."
    )

    git26(
        "pull", "--ff-only",
        cwd=REPO26
    )

git26(
    "merge-base",
    "--is-ancestor",
    PREVIOUS26,
    "HEAD",
    cwd=REPO26
)

BACKUP26 = REPO26 / "research_stage26"

BACKUP26.mkdir(exist_ok=True)

for folder in [
    TABLES26, AUDIT26, FIGURES26
]:

    shutil.copytree(
        folder,
        BACKUP26 / folder.name,
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns(
            "*remote_manifest*",
            "*final_summary*"
        )
    )

shutil.copy2(
    SOURCE26,
    BACKUP26 / SOURCE26.name
)

git26(
    "config", "user.name",
    "Research Backup",
    cwd=REPO26
)

git26(
    "config", "user.email",
    "research-backup@users.noreply.github.com",
    cwd=REPO26
)

git26(
    "add", "research_stage26",
    cwd=REPO26
)

if git26(
    "status",
    "--porcelain",
    "--",
    "research_stage26",
    cwd=REPO26
):

    git26(
        "commit",
        "-m",
        "Stage 26: checkpoint-based bottleneck "
        "and representation investigation",
        cwd=REPO26
    )

git26(
    "push",
    "origin",
    f"HEAD:{BRANCH26}",
    cwd=REPO26
)

LOCAL26 = git26(
    "rev-parse", "HEAD",
    cwd=REPO26
)

REMOTE_HEAD26 = git26(
    "ls-remote",
    "origin",
    f"refs/heads/{BRANCH26}",
    cwd=REPO26
).split()[0]

require26(
    LOCAL26 == REMOTE_HEAD26,
    "GitHub synchronization failed."
)

for record in FIG_MANIFEST26:

    path = BACKUP26 / record["path"]

    require26(
        path.exists()
        and sha26(path) == record["sha256"],
        "Figure backup verification failed."
    )

TRACKED26 = git26(
    "ls-files",
    cwd=REPO26
).splitlines()

INVENTORY26 = {
    fmt: sum(
        p.lower().endswith("." + fmt)
        for p in TRACKED26
    )
    for fmt in ["png", "pdf", "svg"]
}

SUMMARY26.update({
    "github_synchronized": True,
    "final_public_commit": LOCAL26,
    "private_release": RELEASE26["html_url"],
    "github_image_inventory": INVENTORY26,
    "google_drive_used": False,
    "manual_saving_required": False,
    "runtime_minutes":
        (time.time()-START26)/60
})

FINAL26 = AUDIT26 / "stage26_final_summary.json"

json26(FINAL26, SUMMARY26)

upload26(FINAL26)

MANIFEST26 = AUDIT26 / "stage26_remote_manifest.json"

json26(MANIFEST26, REMOTE26)

upload26(MANIFEST26)

section26("FINAL STAGE 26 RESEARCH REPORT")

print("\nCOUNTERFACTUAL FIT")
print(MEM26.to_string(index=False))

print("\nREPRESENTATION SEPARABILITY")
print(REP26.to_string(index=False))

print("\nSHARED FAILURE ANALYSIS")
print(CLASS_ERRORS26.to_string(index=False))

print("\nCOUNTERFACTUAL EXPOSURE")
print(EXPOSURE_TABLE26.to_string(index=False))

print("\nNEUTRAL BOUNDARY DIAGNOSTICS")
print(BIAS_SUMMARY26.to_string(index=False))

print("\nOOF TRAINING LABEL DIFFICULTY")
print(OOF_TABLE26.to_string(index=False))

print("\nCHECKPOINT REPLAY")
print(REPLAY26.to_string(index=False))

print("\nFINAL SUMMARY")
print(json.dumps(SUMMARY26, indent=2))

print("\nPublic commit:", LOCAL26)
print("Private release:", RELEASE26["html_url"])
print("Verified private assets:", len(REMOTE26))
print("GitHub figures:", INVENTORY26)
print("GitHub synchronized: True")
print("New neural training: NO")
print("Google Drive used: NO")

section26(
    "STAGE 26 COMPLETE — "
    "BOTTLENECK EVIDENCE READY"
)