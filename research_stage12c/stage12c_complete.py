# ================================================================
# STAGE 12C — TRAINING DATA QUALITY AND SEMANTIC INVESTIGATION
# STEPS 255–266
#
# CPU ONLY
# No model training
# No external threshold tuning
# No Google Drive
# Automatic permanent GitHub backup
# ================================================================

import os
import re
import io
import gc
import json
import time
import hashlib
import zipfile
import base64
import shutil
import subprocess
import getpass
import unicodedata
from collections import Counter
from pathlib import Path

import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    f1_score,
    confusion_matrix,
    accuracy_score
)

from sklearn.feature_extraction.text import (
    TfidfVectorizer,
    CountVectorizer
)

from sklearn.neighbors import NearestNeighbors

START = time.time()

OWNER = "ankita6876"
PUBLIC_REPO = "bangla-sentiment-research"
PRIVATE_REPO = "bangla-sentiment-research-artifacts"

BRANCH = "research/reconstruction-20261127-080232"

PREVIOUS_COMMIT = (
    "d944fc608590e6017d56f27bf00483b0362c5b3b"
)

NEW_TAG = "stage12c-training-quality-audit-v1"

BASELINE_TAG = "stage6b-locked-baselines-v1"
OOF_TAG = "stage7de-dgsl-screening-v1"
EXTERNAL_TAG = "stage10b-external-data-audit-v1"

RAW_SHA = (
    "4580950af06bbfbe5bd79e20957b63a2ed"
    "122af2a6a3e685b10576d3f70241c5"
)

WORK = Path("/kaggle/working")
INPUT = Path("/kaggle/input")

ROOT = WORK / "sentiment_research_stage12c"

TABLES = ROOT / "tables"
AUDIT = ROOT / "audit"
FIGURES = ROOT / "figures"
PRIVATE = ROOT / "private"
REC = ROOT / "recovered"

for folder in [
    ROOT, TABLES, AUDIT,
    FIGURES, PRIVATE, REC
]:
    folder.mkdir(parents=True, exist_ok=True)

for fmt in ["png", "pdf", "svg"]:
    (FIGURES / fmt).mkdir(exist_ok=True)

LABELS = ["Negative", "Neutral", "Positive"]
LABEL_MAP = dict(zip(LABELS, range(3)))

RNG = np.random.default_rng(42)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "figure.dpi": 130
})

COLORS = ["#4477AA", "#EEAA33", "#228833"]

FIGURE_RECORDS = []

def section(title):
    print("\n" + "=" * 90)
    print(title)
    print("=" * 90)

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(block)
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

def write_json(path, obj):

    path.write_text(
        json.dumps(
            obj,
            indent=2,
            ensure_ascii=False,
            default=str
        ),
        encoding="utf-8"
    )

def save_table(name, rows):

    df = (
        rows.copy()
        if isinstance(rows, pd.DataFrame)
        else pd.DataFrame(rows)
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

def save_figure(fig, name, caption):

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
            "figure": name,
            "format": fmt,
            "path": str(path.relative_to(ROOT)),
            "sha256": sha256(path),
            "caption": caption
        })

    plt.show()
    plt.close(fig)

# ================================================================
# STEP 255 — VERIFIED GITHUB CONNECTION
# ================================================================

section("STEP 255 — VERIFIED GITHUB CONNECTION")

TOKEN = getpass.getpass(
    "Enter your working GitHub token: "
).strip()

SESSION = requests.Session()

SESSION.headers.update({
    "Authorization": f"Bearer {TOKEN}",
    "Accept": "application/vnd.github+json",
    "X-GitHub-Api-Version": "2022-11-28"
})

API = "https://api.github.com"

PUBLIC_API = (
    f"{API}/repos/{OWNER}/{PUBLIC_REPO}"
)

PRIVATE_API = (
    f"{API}/repos/{OWNER}/{PRIVATE_REPO}"
)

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

assert api(
    "GET", PRIVATE_API
).json()["private"]

api(
    "GET",
    f"{PUBLIC_API}/commits/{PREVIOUS_COMMIT}"
)

print("Authentication: PASS")
print("Private artifact vault: VERIFIED")
print("Previous commit: VERIFIED")

def assets(tag):

    release = api(
        "GET",
        f"{PRIVATE_API}/releases/tags/{tag}"
    ).json()

    result = []
    page = 1

    while True:

        batch = api(
            "GET",
            f"{PRIVATE_API}/releases/"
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

def find_asset(tag, prefix, suffix):

    matches = [
        a for a in assets(tag)
        if a["name"].startswith(prefix)
        and a["name"].endswith(suffix)
    ]

    assert len(matches) == 1, (
        tag, prefix,
        [a["name"] for a in matches]
    )

    return matches[0]

def download(asset):

    path = REC / asset["name"]

    digest = asset.get("digest", "")

    assert digest.startswith("sha256:")

    expected = digest.split(":", 1)[1]

    if (
        path.exists()
        and path.stat().st_size == asset["size"]
        and sha256(path) == expected
    ):

        print("Cached and verified:", path.name)
        return path

    response = SESSION.get(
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
    assert sha256(temp) == expected

    temp.replace(path)

    print("Recovered and verified:", path.name)

    return path

# ================================================================
# STEP 256 — EXACT BECS TRAINING COHORT RECOVERY
# ================================================================

section("STEP 256 — EXACT BECS TRAINING RECOVERY")

raw_candidates = [
    p for p in INPUT.rglob("*.csv")
    if "becs" in str(p).lower()
]

RAW_PATH = None

for path in raw_candidates:

    if sha256(path) == RAW_SHA:

        RAW_PATH = path
        break

assert RAW_PATH is not None, (
    "Attach the original BECS dataset to Kaggle."
)

RAW = pd.read_csv(RAW_PATH)

assert len(RAW) == 15584
assert {"Bangla", "Label"}.issubset(RAW.columns)
assert RAW[["Bangla", "Label"]].notna().all().all()

RAW["raw_row_id"] = np.arange(len(RAW))

RAW["text_norm"] = RAW["Bangla"].map(normalize)

RAW["Label"] = (
    RAW["Label"].astype(str).str.strip().str.title()
)

assert set(RAW["Label"]) == set(LABELS)

RAW["sample_id"] = RAW["text_norm"].map(text_hash)

BASE_PACKAGE = download(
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

        assert len(matches) == 1, (
            suffix, matches
        )

        return z.read(matches[0])

def recover_partition(split):

    membership = pd.read_csv(
        io.BytesIO(
            zip_member(
                BASE_PACKAGE,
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

    frame = RAW.iloc[
        membership["raw_row_id"].astype(int)
    ].copy().reset_index(drop=True)

    assert (
        frame.sample_id.tolist()
        == membership.sample_id.tolist()
    )

    assert (
        frame.Label.tolist()
        == membership.Label.tolist()
    )

    frame["group_id"] = membership["group_id"]
    frame["label_id"] = frame.Label.map(LABEL_MAP)

    return frame

TRAIN = recover_partition("train")
VAL = recover_partition("val")

assert len(TRAIN) == 9204
assert len(VAL) == 1840

assert TRAIN.sample_id.is_unique
assert VAL.sample_id.is_unique

assert not (
    set(TRAIN.sample_id)
    & set(VAL.sample_id)
)

assert not (
    set(TRAIN.group_id)
    & set(VAL.group_id)
)

print("Raw BECS:", len(RAW))
print("Training:", len(TRAIN))
print("Validation:", len(VAL))
print("Membership and group separation: PASS")

# No internal test texts are recovered or inspected.

# ================================================================
# STEP 257 — EXTERNAL LABEL MAPPING AUDIT
# ================================================================

section("STEP 257 — EXTERNAL LABEL MAPPING AUDIT")

EXT_PACKAGE = download(
    find_asset(
        EXTERNAL_TAG,
        "stage10b_external_membership",
        ".zip"
    )
)

EXTERNAL = {}

EXPECTED_EXTERNAL = {
    "SentNoB": 13408,
    "SentiGOLD": 69983
}

MAPPING_ROWS = []

for dataset, n in EXPECTED_EXTERNAL.items():

    frame = pd.read_csv(
        io.BytesIO(
            zip_member(
                EXT_PACKAGE,
                f"{dataset}_membership.csv"
            )
        ),
        dtype={"sample_id": str}
    )

    assert len(frame) == n
    assert frame.sample_id.is_unique

    assert set(
        frame.label_id.astype(int).unique()
    ) == {0, 1, 2}

    EXTERNAL[dataset] = frame

    counts = frame.groupby(
        ["original_label", "label_id"],
        dropna=False
    ).size()

    for (original, label_id), count in counts.items():

        MAPPING_ROWS.append({
            "dataset": dataset,
            "original_label": str(original),
            "mapped_label": LABELS[int(label_id)],
            "label_id": int(label_id),
            "samples": int(count),
            "verification_scope":
                "Archived mapping consistency"
        })

MAPPING = save_table(
    "12c_01_external_label_mapping",
    MAPPING_ROWS
)

print(MAPPING.to_string(index=False))

# Verify consistency with the original Stage 10B
# mapping, without silently changing any labels.

EXPECTED_MAPS = {
    "SentNoB": {
        "0": 1,
        "1": 2,
        "2": 0
    },
    "SentiGOLD": {
        "SN": 0,
        "WN": 0,
        "NU": 1,
        "WP": 2,
        "SP": 2
    }
}

def canonical_original(value):

    value = str(value).strip().upper()

    if re.fullmatch(r"\d+\.0", value):
        value = value.split(".")[0]

    return value

MAPPING_STATUS = []

for dataset, frame in EXTERNAL.items():

    original = frame.original_label.map(
        canonical_original
    )

    expected = original.map(
        EXPECTED_MAPS[dataset]
    )

    consistent = (
        expected.notna().all()
        and np.array_equal(
            expected.astype(int),
            frame.label_id.astype(int)
        )
    )

    MAPPING_STATUS.append({
        "dataset": dataset,
        "archived_mapping_consistent":
            bool(consistent),
        "independent_annotation_documentation_verified":
            False
    })

    print(
        dataset,
        "| Archived mapping consistency:",
        consistent
    )

save_table(
    "12c_02_mapping_verification_status",
    MAPPING_STATUS
)

# ================================================================
# STEP 258 — CLASS DISTRIBUTION AND PRIOR SHIFT
# ================================================================

section("STEP 258 — CLASS DISTRIBUTION AND PRIOR SHIFT")

DISTRIBUTION_ROWS = []

for name, frame in [
    ("BECS_train", TRAIN),
    ("BECS_val", VAL),
    *EXTERNAL.items()
]:

    for label_id, label in enumerate(LABELS):

        count = int(
            (frame.label_id == label_id).sum()
        )

        DISTRIBUTION_ROWS.append({
            "dataset": name,
            "class": label,
            "samples": count,
            "total": len(frame),
            "prevalence": count / len(frame)
        })

DISTRIBUTION = save_table(
    "12c_03_class_distribution",
    DISTRIBUTION_ROWS
)

print(DISTRIBUTION.to_string(index=False))

train_prior = np.bincount(
    TRAIN.label_id, minlength=3
) / len(TRAIN)

PRIOR_ROWS = []

for name, frame in EXTERNAL.items():

    target_prior = np.bincount(
        frame.label_id.astype(int),
        minlength=3
    ) / len(frame)

    for i, label in enumerate(LABELS):

        PRIOR_ROWS.append({
            "dataset": name,
            "class": label,
            "training_prior": train_prior[i],
            "external_prior": target_prior[i],
            "difference_percentage_points":
                100 * (
                    target_prior[i] - train_prior[i]
                ),
            "descriptive_prior_ratio":
                target_prior[i] / train_prior[i]
        })

PRIOR = save_table(
    "12c_04_prior_shift",
    PRIOR_ROWS
)

print(PRIOR.to_string(index=False))

# These ratios are descriptive only.
# They are NOT applied to model predictions.

# ================================================================
# STEP 259 — TRAINING LINGUISTIC CHARACTERISTICS
# ================================================================

section("STEP 259 — LINGUISTIC CHARACTERISTICS")

NEGATION = {
    "না", "নয়", "নয়", "নেই", "নাই",
    "কখনোই", "নাহ", "নাকো"
}

CONTRAST = {
    "কিন্তু", "তবে", "যদিও",
    "অথচ", "তবুও", "বরং"
}

INTENSIFIERS = {
    "খুব", "অনেক", "অত্যন্ত", "বেশি",
    "ভীষণ", "একদম", "দারুণ", "যথেষ্ট"
}

HEDGES = {
    "মোটামুটি", "হয়তো", "হয়তো",
    "সম্ভবত", "কিছুটা", "মনে",
    "প্রায়", "প্রায়", "মন্দ"
}

# Exploratory cue lists, not validated sentiment lexicons.

def words(text):

    return re.findall(
        r"[^\W\d_]+(?:[\u0980-\u09ff]*)",
        text,
        flags=re.UNICODE
    )

def enrich(frame):

    frame = frame.copy()

    tokens = frame.text_norm.map(words)

    frame["word_count"] = (
        frame.text_norm.str.split().str.len()
    )

    frame["char_count"] = (
        frame.text_norm.str.len()
    )

    for name, lexicon in [
        ("negation", NEGATION),
        ("contrast", CONTRAST),
        ("intensifier", INTENSIFIERS),
        ("hedge", HEDGES)
    ]:

        frame[f"has_{name}"] = tokens.map(
            lambda x: bool(set(x) & lexicon)
        )

    frame["has_latin"] = (
        frame.text_norm.str.contains(
            r"[a-zA-Z]", regex=True
        )
    )

    frame["has_question"] = (
        frame.text_norm.str.contains(
            r"[?？]", regex=True
        )
    )

    frame["has_exclamation"] = (
        frame.text_norm.str.contains(
            r"[!！]", regex=True
        )
    )

    frame["has_emoji"] = (
        frame.text_norm.str.contains(
            r"[\U0001F300-\U0001FAFF]",
            regex=True
        )
    )

    return frame

TRAIN = enrich(TRAIN)
VAL = enrich(VAL)

CUES = [
    "has_negation",
    "has_contrast",
    "has_intensifier",
    "has_hedge",
    "has_latin",
    "has_question",
    "has_exclamation",
    "has_emoji"
]

LING_ROWS = []

for label, frame in TRAIN.groupby("Label"):

    row = {
        "class": label,
        "samples": len(frame),
        "mean_words": frame.word_count.mean(),
        "median_words": frame.word_count.median(),
        "mean_characters": frame.char_count.mean(),
        "single_word_fraction":
            (frame.word_count == 1).mean()
    }

    for cue in CUES:

        row[cue] = frame[cue].mean()

    LING_ROWS.append(row)

LING = save_table(
    "12c_05_training_linguistic_characteristics",
    LING_ROWS
)

print(LING.to_string(index=False))

# ================================================================
# STEP 260 — ANNOTATION CONFLICTS AND NEAR DUPLICATES
# ================================================================

section("STEP 260 — ANNOTATION CONFLICTS")

raw_groups = RAW.groupby("sample_id")

conflict_ids = raw_groups.Label.nunique()

conflict_ids = set(
    conflict_ids[conflict_ids > 1].index
)

CONFLICT = RAW[
    RAW.sample_id.isin(conflict_ids)
].copy()

assert len(conflict_ids) == 78
assert len(CONFLICT) == 774

assert not (
    conflict_ids & set(TRAIN.sample_id)
)

assert not (
    conflict_ids & set(VAL.sample_id)
)

CONFLICT_ROWS = []

for sample_id, frame in CONFLICT.groupby(
    "sample_id"
):

    row = {
        "sample_id": sample_id,
        "raw_rows": len(frame),
        "distinct_labels": frame.Label.nunique()
    }

    for label in LABELS:

        row[label] = int(
            (frame.Label == label).sum()
        )

    CONFLICT_ROWS.append(row)

CONFLICT_TABLE = pd.DataFrame(CONFLICT_ROWS)

CONFLICT_TABLE.to_csv(
    PRIVATE / "excluded_conflict_groups.csv",
    index=False
)

conflict_patterns = (
    CONFLICT.groupby("sample_id").Label
    .apply(lambda x: " + ".join(sorted(set(x))))
    .value_counts()
    .rename_axis("label_combination")
    .reset_index(name="groups")
)

save_table(
    "12c_06_conflicting_annotation_patterns",
    conflict_patterns
)

print(conflict_patterns.to_string(index=False))

print("\nTraining-only near-duplicate analysis")

vectorizer = TfidfVectorizer(
    analyzer="char",
    ngram_range=(3, 5),
    min_df=2,
    max_features=100000,
    dtype=np.float32
)

X = vectorizer.fit_transform(
    TRAIN.text_norm
)

NN = NearestNeighbors(
    n_neighbors=2,
    metric="cosine",
    algorithm="brute",
    n_jobs=-1
).fit(X)

nearest_indices = []
nearest_similarity = []

for start in range(0, len(TRAIN), 256):

    end = min(start + 256, len(TRAIN))

    distances, indices = NN.kneighbors(
        X[start:end]
    )

    for offset, (dd, ii) in enumerate(
        zip(distances, indices)
    ):

        i = start + offset

        candidates = [
            (d, j)
            for d, j in zip(dd, ii)
            if j != i
        ]

        assert candidates

        distance, neighbor = candidates[0]

        nearest_indices.append(int(neighbor))
        nearest_similarity.append(
            float(np.clip(1 - distance, 0, 1))
        )

TRAIN["nearest_index"] = nearest_indices
TRAIN["nearest_similarity"] = nearest_similarity

TRAIN["nearest_label"] = (
    TRAIN.iloc[nearest_indices]
    .Label.to_numpy()
)

TRAIN["neighbor_label_disagreement"] = (
    TRAIN.Label != TRAIN.nearest_label
)

NEIGHBOR_ROWS = []

for threshold in [.50, .60, .70, .80, .90]:

    for label in LABELS:

        subset = TRAIN[
            (TRAIN.Label == label)
            & (
                TRAIN.nearest_similarity
                >= threshold
            )
        ]

        NEIGHBOR_ROWS.append({
            "similarity_threshold": threshold,
            "class": label,
            "samples": len(subset),
            "label_disagreements": int(
                subset.neighbor_label_disagreement.sum()
            ),
            "disagreement_fraction":
                subset.neighbor_label_disagreement.mean()
                if len(subset) else np.nan
        })

NEIGHBORS = save_table(
    "12c_07_near_neighbor_label_disagreement",
    NEIGHBOR_ROWS
)

print(NEIGHBORS.to_string(index=False))

# ================================================================
# STEP 261 — TRAINING-ONLY OOF PREDICTION RECOVERY
# ================================================================

section("STEP 261 — TRAINING-ONLY OOF RECOVERY")

oof_asset = find_asset(
    OOF_TAG,
    "locked_oof_",
    ".npz"
)

OOF_PATH = download(oof_asset)

# The archive is a previously generated private
# research artifact with verified SHA256.
# Pickle compatibility is used only for identifiers
# if the legacy archive requires it.

def read_verified_array(path, key):

    try:

        with np.load(
            path, allow_pickle=False
        ) as z:

            return z[key]

    except ValueError as error:

        if "Object arrays" not in str(error):
            raise

        assert key in [
            "sample_id", "sample_ids", "ids"
        ]

        with np.load(
            path, allow_pickle=True
        ) as z:

            result = z[key]

        assert result.ndim == 1

        assert all(
            isinstance(v, (str, np.str_))
            for v in result.tolist()
        )

        return result.astype(str)

with np.load(
    OOF_PATH, allow_pickle=False
) as z:

    OOF_KEYS = z.files

print("OOF archive keys:", OOF_KEYS)

def resolve_key(candidates, required=True):

    for key in candidates:

        if key in OOF_KEYS:
            return key

    if required:

        raise KeyError(
            f"Missing OOF key: {candidates}; "
            f"available: {OOF_KEYS}"
        )

    return None

id_key = resolve_key([
    "sample_id", "sample_ids", "ids",
    "train_sample_id", "train_ids"
])

label_key = resolve_key([
    "labels", "label_id", "y",
    "y_true", "y_train", "train_labels"
])

prob_key = resolve_key([
    "probabilities", "oof_probabilities",
    "oof_probs", "probs", "p_oof",
    "train_oof_probs", "oof_prob", "probs_oof",
    "oof_p", "oof_p_train"
], required=False)

logit_key = resolve_key([
    "logits", "oof_logits", "logits_oof"
], required=False)

OOF_IDS = read_verified_array(
    OOF_PATH, id_key
).astype(str)

OOF_Y = read_verified_array(
    OOF_PATH, label_key
).astype(int).reshape(-1)

if prob_key is not None:

    OOF_P = read_verified_array(
        OOF_PATH, prob_key
    ).astype(np.float64)

elif logit_key is not None:

    from scipy.special import softmax

    OOF_P = softmax(
        read_verified_array(
            OOF_PATH, logit_key
        ).astype(np.float64),
        axis=1
    )

else:

    raise RuntimeError(
        "OOF probability schema requires inspection. "
        "No probabilities will be guessed."
    )

assert len(OOF_IDS) == len(TRAIN)
assert len(np.unique(OOF_IDS)) == len(TRAIN)
assert OOF_P.shape == (len(TRAIN), 3)

assert np.isfinite(OOF_P).all()
assert (OOF_P >= 0).all()

assert np.allclose(
    OOF_P.sum(1), 1, atol=1e-5
)

assert set(OOF_IDS) == set(TRAIN.sample_id)

index = pd.Index(OOF_IDS).get_indexer(
    TRAIN.sample_id
)

assert (index >= 0).all()

OOF_P = OOF_P[index]
OOF_Y = OOF_Y[index]

assert np.array_equal(
    OOF_Y, TRAIN.label_id.to_numpy()
)

TRAIN["oof_prediction"] = OOF_P.argmax(1)

TRAIN["oof_confidence"] = OOF_P.max(1)

TRAIN["oof_true_probability"] = OOF_P[
    np.arange(len(TRAIN)), OOF_Y
]

TRAIN["oof_error"] = (
    TRAIN.oof_prediction != TRAIN.label_id
)

TRAIN["oof_entropy"] = (
    -np.sum(
        OOF_P * np.log(
            np.clip(OOF_P, 1e-12, 1)
        ),
        axis=1
    ) / np.log(3)
)

TRAIN["difficulty"] = (
    .5 * (1 - TRAIN.oof_true_probability)
    + .3 * TRAIN.oof_error.astype(float)
    + .2 * TRAIN.oof_entropy
)

OOF_F1 = f1_score(
    OOF_Y,
    OOF_P.argmax(1),
    labels=[0, 1, 2],
    average="macro"
)

print("OOF sample alignment: PASS")
print("OOF label alignment: PASS")
print("OOF macro-F1:", OOF_F1)

OOF_CM = confusion_matrix(
    OOF_Y,
    OOF_P.argmax(1),
    labels=[0, 1, 2]
)

OOF_ROWS = []

for i, label in enumerate(LABELS):

    subset = TRAIN[TRAIN.label_id == i]

    OOF_ROWS.append({
        "class": label,
        "samples": len(subset),
        "errors": int(subset.oof_error.sum()),
        "error_rate": subset.oof_error.mean(),
        "mean_true_probability":
            subset.oof_true_probability.mean(),
        "mean_entropy": subset.oof_entropy.mean(),
        "mean_difficulty": subset.difficulty.mean(),
        "high_confidence_errors": int(
            (
                subset.oof_error
                & (subset.oof_confidence >= .90)
            ).sum()
        )
    })

OOF_SUMMARY = save_table(
    "12c_08_training_oof_difficulty",
    OOF_ROWS
)

print(OOF_SUMMARY.to_string(index=False))

# ================================================================
# STEP 262 — NEUTRAL AMBIGUITY INVESTIGATION
# ================================================================

section("STEP 262 — NEUTRAL AMBIGUITY INVESTIGATION")

TRAIN["error_type"] = np.select(
    [
        ~TRAIN.oof_error,
        (
            (TRAIN.label_id != 1)
            & (TRAIN.oof_prediction == 1)
        ),
        (
            (TRAIN.label_id == 1)
            & (TRAIN.oof_prediction != 1)
        )
    ],
    [
        "correct",
        "false_neutral",
        "missed_neutral"
    ],
    default="polarity_reversal"
)

ERROR_ROWS = []

for name, subset in TRAIN.groupby(
    "error_type"
):

    row = {
        "error_type": name,
        "samples": len(subset),
        "mean_words": subset.word_count.mean(),
        "mean_confidence":
            subset.oof_confidence.mean(),
        "mean_entropy":
            subset.oof_entropy.mean(),
        "mean_neighbor_similarity":
            subset.nearest_similarity.mean(),
        "neighbor_disagreement":
            subset.neighbor_label_disagreement.mean()
    }

    for cue in CUES:

        row[cue] = subset[cue].mean()

    ERROR_ROWS.append(row)

ERROR_PROFILE = save_table(
    "12c_09_oof_error_profiles",
    ERROR_ROWS
)

print(ERROR_PROFILE.to_string(index=False))

# Compare cue-positive and cue-negative samples.
# Observational associations, not causal effects.

CUE_ROWS = []

for cue in CUES:

    for label in LABELS:

        subset = TRAIN[TRAIN.Label == label]

        present = subset[subset[cue]]
        absent = subset[~subset[cue]]

        present_error = (
            present.oof_error.mean()
            if len(present) else np.nan
        )

        absent_error = (
            absent.oof_error.mean()
            if len(absent) else np.nan
        )

        CUE_ROWS.append({
            "cue": cue,
            "class": label,
            "present_samples": len(present),
            "absent_samples": len(absent),
            "present_error_rate": present_error,
            "absent_error_rate": absent_error,
            "error_rate_difference":
                present_error - absent_error
        })

CUE_EFFECTS = save_table(
    "12c_10_cue_error_associations",
    CUE_ROWS
)

# ================================================================
# STEP 263 — LEXICAL SHORTCUTS AND DATASET DIFFERENCES
# ================================================================

section("STEP 263 — LEXICAL AND DATASET DIFFERENCES")

# Training-only word association analysis.
# Strong association is not proof of shortcut learning.

word_vectorizer = CountVectorizer(
    tokenizer=str.split,
    token_pattern=None,
    binary=True,
    ngram_range=(1, 2),
    min_df=10,
    max_features=30000,
    lowercase=False
)

W = word_vectorizer.fit_transform(
    TRAIN.text_norm
)

terms = word_vectorizer.get_feature_names_out()

TERM_ROWS = []

for i, label in enumerate(LABELS):

    mask = OOF_Y == i

    in_class = np.asarray(
        W[mask].sum(0)
    ).ravel()

    out_class = np.asarray(
        W[~mask].sum(0)
    ).ravel()

    n_in = int(mask.sum())
    n_out = int((~mask).sum())

    log_odds = (
        np.log(
            (in_class + .5)
            / (n_in - in_class + .5)
        )
        - np.log(
            (out_class + .5)
            / (n_out - out_class + .5)
        )
    )

    valid = np.flatnonzero(in_class >= 10)

    ranked = valid[
        np.argsort(log_odds[valid])[::-1]
    ][:40]

    for rank, j in enumerate(ranked, 1):

        TERM_ROWS.append({
            "class": label,
            "rank": rank,
            "term": terms[j],
            "class_document_count":
                int(in_class[j]),
            "other_document_count":
                int(out_class[j]),
            "smoothed_log_odds":
                float(log_odds[j])
        })

TERM_TABLE = pd.DataFrame(TERM_ROWS)

TERM_TABLE.to_csv(
    PRIVATE / "training_lexical_associations.csv",
    index=False
)

# Public aggregate summaries only.
# Raw sentences and lexical terms remain private.

TERM_SUMMARY = save_table(
    "12c_11_lexical_association_summary",
    TERM_TABLE.groupby("class").agg(
        selected_terms=("term", "size"),
        mean_log_odds=(
            "smoothed_log_odds", "mean"
        ),
        maximum_log_odds=(
            "smoothed_log_odds", "max"
        )
    ).reset_index()
)

LENGTH_ROWS = []

for name, frame in [
    ("BECS_train", TRAIN),
    *EXTERNAL.items()
]:

    if "word_count" not in frame.columns:
        continue

    for i, label in enumerate(LABELS):

        lengths = pd.to_numeric(
            frame.loc[
                frame.label_id == i,
                "word_count"
            ],
            errors="coerce"
        ).dropna()

        LENGTH_ROWS.append({
            "dataset": name,
            "class": label,
            "samples": len(lengths),
            "mean_words": lengths.mean(),
            "median_words": lengths.median(),
            "q25": lengths.quantile(.25),
            "q75": lengths.quantile(.75),
            "single_word_fraction":
                (lengths == 1).mean()
        })

LENGTHS = save_table(
    "12c_12_cross_dataset_length_shift",
    LENGTH_ROWS
)

print(LENGTHS.to_string(index=False))

# ================================================================
# STEP 264 — ANNOTATION REVIEW AND DESIGN REQUIREMENTS
# ================================================================

section("STEP 264 — ANNOTATION REVIEW PREPARATION")

# Select training-only examples for blinded review.
# Do not automatically relabel or delete any samples.

review_parts = []

for label in LABELS:

    subset = TRAIN[
        TRAIN.Label == label
    ].copy()

    high_error = subset[
        subset.oof_error
        & (subset.oof_confidence >= .80)
    ].sort_values(
        "difficulty", ascending=False
    ).head(30).copy()

    high_error["review_stratum"] = (
        "high_confidence_error"
    )

    remaining = subset[
        ~subset.sample_id.isin(
            high_error.sample_id
        )
    ]

    uncertain = remaining.sort_values(
        "oof_entropy", ascending=False
    ).head(30).copy()

    uncertain["review_stratum"] = (
        "high_uncertainty"
    )

    remaining = remaining[
        ~remaining.sample_id.isin(
            uncertain.sample_id
        )
    ]

    neighbor_conflict = remaining[
        remaining.neighbor_label_disagreement
    ].sort_values(
        "nearest_similarity",
        ascending=False
    ).head(30).copy()

    neighbor_conflict["review_stratum"] = (
        "neighbor_disagreement"
    )

    remaining = remaining[
        ~remaining.sample_id.isin(
            neighbor_conflict.sample_id
        )
    ]

    random_control = remaining.sample(
        n=min(30, len(remaining)),
        random_state=42
    ).copy()

    random_control["review_stratum"] = (
        "random_control"
    )

    review_parts.extend([
        high_error,
        uncertain,
        neighbor_conflict,
        random_control
    ])

REVIEW = pd.concat(
    review_parts,
    ignore_index=True
).drop_duplicates("sample_id")

REVIEW = REVIEW.sample(
    frac=1, random_state=42
).reset_index(drop=True)

REVIEW["review_id"] = [
    f"R{i:04d}"
    for i in range(1, len(REVIEW) + 1)
]

BLINDED = REVIEW[
    ["review_id", "Bangla"]
].copy()

BLINDED["reviewer_label"] = ""
BLINDED["ambiguity_category"] = ""
BLINDED["reviewer_confidence"] = ""
BLINDED["notes"] = ""

BLINDED.to_csv(
    PRIVATE / "blinded_annotation_review.csv",
    index=False
)

REVIEW_KEY = REVIEW[[
    "review_id",
    "sample_id",
    "Label",
    "review_stratum",
    "oof_prediction",
    "oof_confidence",
    "oof_entropy",
    "difficulty",
    "nearest_similarity",
    "nearest_label"
]]

REVIEW_KEY.to_csv(
    PRIVATE / "annotation_review_key.csv",
    index=False
)

REVIEW_SUMMARY = save_table(
    "12c_13_annotation_review_sampling",
    REVIEW.groupby(
        ["Label", "review_stratum"]
    ).size().reset_index(name="samples")
)

print(REVIEW_SUMMARY.to_string(index=False))

print("Total blinded review samples:", len(REVIEW))
print("Human-verified annotations: 0")

review_instructions = """
Annotation review protocol

1. Assign Negative, Neutral, Positive, or Unclear.
2. Judge the sentiment expressed in the sentence.
3. Record ambiguity separately from sentiment.
4. Distinguish factual statements, mixed sentiment,
   weak sentiment, sarcasm, missing context,
   negation and possible annotation errors.
5. Do not inspect original labels or model predictions
   before assigning the independent review label.
6. Ideally use two independent Bengali-speaking
   reviewers and adjudicate disagreements.
7. Do not treat model disagreement as proof of
   annotation error.
8. The stratified review sample is not representative
   of the entire corpus without appropriate weighting.
"""

(PRIVATE / "annotation_review_protocol.txt").write_text(
    review_instructions.strip(),
    encoding="utf-8"
)

# Save private training-level diagnostics for
# subsequent reproducible model development.

np.savez_compressed(
    PRIVATE / "stage12c_training_diagnostics.npz",
    sample_id=TRAIN.sample_id.to_numpy(dtype=str),
    labels=OOF_Y.astype(np.int64),
    probabilities=OOF_P,
    difficulty=TRAIN.difficulty.to_numpy(),
    entropy=TRAIN.oof_entropy.to_numpy(),
    error=TRAIN.oof_error.to_numpy(),
    neighbor_similarity=(
        TRAIN.nearest_similarity.to_numpy()
    ),
    neighbor_disagreement=(
        TRAIN.neighbor_label_disagreement.to_numpy()
    )
)

DESIGN_ROWS = [
    {
        "requirement": "Neutral-boundary discrimination",
        "motivation":
            "Previously observed external false-neutral errors",
        "status": "Supported diagnostic target"
    },
    {
        "requirement": "Preserve polarity discrimination",
        "motivation":
            "Strong forced positive-negative discrimination",
        "status": "Supported diagnostic target"
    },
    {
        "requirement": "Robustness to ambiguous annotations",
        "motivation":
            "Training conflicts and OOF disagreement",
        "status": "Requires human verification"
    },
    {
        "requirement": "Separate sentiment from uncertainty",
        "motivation":
            "Neutral predictions may not equal semantic neutrality",
        "status": "Hypothesis requiring controlled testing"
    },
    {
        "requirement": "Capacity-matched controls",
        "motivation":
            "Earlier architectural gains were not established",
        "status": "Mandatory"
    },
    {
        "requirement": "Untouched confirmation cohort",
        "motivation":
            "Existing external cohorts have been examined",
        "status": "Mandatory"
    }
]

save_table(
    "12c_14_architecture_requirements",
    DESIGN_ROWS
)

# ================================================================
# STEP 265 — PUBLICATION FIGURES
# ================================================================

section("STEP 265 — PUBLICATION FIGURES")

# Figure 1 — Class distributions

fig, ax = plt.subplots(figsize=(8.5, 4.8))

pivot = DISTRIBUTION.pivot(
    index="dataset",
    columns="class",
    values="prevalence"
).loc[
    ["BECS_train", "BECS_val",
     "SentNoB", "SentiGOLD"],
    LABELS
]

bottom = np.zeros(len(pivot))

for i, label in enumerate(LABELS):

    ax.bar(
        pivot.index,
        pivot[label],
        bottom=bottom,
        label=label,
        color=COLORS[i]
    )

    bottom += pivot[label].to_numpy()

ax.set_ylabel("Class prevalence")
ax.set_ylim(0, 1)
ax.legend(frameon=False, ncol=3)

save_figure(
    fig,
    "12c_01_class_prior_shift",
    "Class prevalence across development and "
    "external diagnostic cohorts."
)

# Figure 2 — Training sentence lengths

fig, ax = plt.subplots(figsize=(7.5, 4.8))

ax.boxplot(
    [
        TRAIN.loc[
            TRAIN.Label == label,
            "word_count"
        ].to_numpy()
        for label in LABELS
    ],
    showfliers=False
)

ax.set_xticks([1, 2, 3], LABELS)
ax.set_ylabel("Words per sentence")

save_figure(
    fig,
    "12c_02_training_length_distribution",
    "Training sentence length by sentiment class."
)

# Figure 3 — Linguistic cues

fig, ax = plt.subplots(figsize=(9, 5))

matrix = (
    LING.set_index("class")
    .loc[LABELS, CUES]
    .to_numpy(dtype=float)
)

image = ax.imshow(
    matrix, cmap="Blues", aspect="auto"
)

for i in range(matrix.shape[0]):

    for j in range(matrix.shape[1]):

        ax.text(
            j, i,
            f"{matrix[i,j]:.1%}",
            ha="center", va="center",
            fontsize=8,
            color=(
                "white"
                if matrix[i,j] > .65 * matrix.max()
                else "black"
            )
        )

ax.set_yticks(range(3), LABELS)

ax.set_xticks(
    range(len(CUES)),
    [c.replace("has_", "") for c in CUES],
    rotation=35,
    ha="right"
)

fig.colorbar(image, ax=ax)

save_figure(
    fig,
    "12c_03_linguistic_cue_prevalence",
    "Exploratory linguistic cue prevalence "
    "within the training cohort."
)

# Figure 4 — Conflicting annotation patterns

fig, ax = plt.subplots(figsize=(8, 4.8))

ax.barh(
    conflict_patterns.label_combination,
    conflict_patterns.groups,
    color="#4477AA"
)

ax.set_xlabel("Excluded normalized-text groups")

save_figure(
    fig,
    "12c_04_annotation_conflicts",
    "Label combinations among excluded "
    "conflicting normalized-text groups."
)

# Figure 5 — Near-neighbor label disagreement

fig, ax = plt.subplots(figsize=(8, 4.8))

for i, label in enumerate(LABELS):

    sub = NEIGHBORS[
        NEIGHBORS["class"] == label
    ]

    ax.plot(
        sub.similarity_threshold,
        sub.disagreement_fraction,
        marker="o",
        label=label,
        color=COLORS[i]
    )

ax.set_xlabel("Minimum character TF-IDF similarity")
ax.set_ylabel("Nearest-neighbor label disagreement")
ax.set_ylim(0, 1)
ax.legend(frameon=False)

save_figure(
    fig,
    "12c_05_neighbor_label_disagreement",
    "Training nearest-neighbor label disagreement "
    "at descriptive similarity thresholds."
)

# Figure 6 — OOF confusion matrix

fig, ax = plt.subplots(figsize=(5.5, 4.8))

cm = OOF_CM / OOF_CM.sum(
    axis=1, keepdims=True
)

image = ax.imshow(
    cm, cmap="Blues", vmin=0, vmax=1
)

for i in range(3):

    for j in range(3):

        ax.text(
            j, i,
            f"{cm[i,j]:.1%}",
            ha="center", va="center",
            color=(
                "white"
                if cm[i,j] > .55
                else "black"
            )
        )

ax.set_xticks(range(3), LABELS)
ax.set_yticks(range(3), LABELS)
ax.set_xlabel("OOF prediction")
ax.set_ylabel("Training annotation")

fig.colorbar(image, ax=ax)

save_figure(
    fig,
    "12c_06_oof_confusion",
    "Row-normalized training-only "
    "out-of-fold confusion matrix."
)

# Figure 7 — Classwise OOF error

fig, ax = plt.subplots(figsize=(7, 4.6))

ordered = OOF_SUMMARY.set_index(
    "class"
).loc[LABELS]

ax.bar(
    LABELS,
    ordered.error_rate,
    color=COLORS
)

ax.set_ylabel("Out-of-fold error rate")
ax.set_ylim(0, 1)

save_figure(
    fig,
    "12c_07_classwise_oof_errors",
    "Training out-of-fold error rates by class."
)

# Figure 8 — OOF difficulty

fig, ax = plt.subplots(figsize=(7.5, 4.8))

ax.boxplot(
    [
        TRAIN.loc[
            TRAIN.Label == label,
            "difficulty"
        ].to_numpy()
        for label in LABELS
    ],
    showfliers=False
)

ax.set_xticks([1, 2, 3], LABELS)
ax.set_ylabel("OOF difficulty score")

save_figure(
    fig,
    "12c_08_oof_difficulty_distribution",
    "Distribution of previously defined "
    "OOF difficulty scores."
)

# Figure 9 — Cue/error association

fig, ax = plt.subplots(figsize=(9, 5))

matrix = CUE_EFFECTS.pivot(
    index="class",
    columns="cue",
    values="error_rate_difference"
).loc[LABELS, CUES].to_numpy()

finite = np.abs(matrix[np.isfinite(matrix)])

limit = max(
    finite.max() if len(finite) else 0,
    .01
)

image = ax.imshow(
    matrix,
    cmap="RdBu_r",
    vmin=-limit,
    vmax=limit,
    aspect="auto"
)

for i in range(3):

    for j in range(len(CUES)):

        value = matrix[i, j]

        ax.text(
            j, i,
            f"{100 * value:+.1f}"
            if np.isfinite(value)
            else "NA",
            ha="center",
            va="center",
            fontsize=8
        )

ax.set_yticks(range(3), LABELS)

ax.set_xticks(
    range(len(CUES)),
    [c.replace("has_", "") for c in CUES],
    rotation=35,
    ha="right"
)

fig.colorbar(
    image,
    ax=ax,
    label="Error-rate difference"
)

save_figure(
    fig,
    "12c_09_cue_error_association",
    "Observational differences in OOF error rates "
    "between cue-positive and cue-negative samples; "
    "cell annotations are percentage points."
)

# Figure 10 — Cross-dataset length shift

fig, ax = plt.subplots(figsize=(8, 4.8))

datasets = [
    "BECS_train",
    "SentNoB",
    "SentiGOLD"
]

x = np.arange(len(datasets))

for i, label in enumerate(LABELS):

    values = [
        LENGTHS.loc[
            (LENGTHS.dataset == d)
            & (LENGTHS["class"] == label),
            "median_words"
        ].iloc[0]
        for d in datasets
    ]

    ax.bar(
        x + (i - 1) * .24,
        values,
        .24,
        label=label,
        color=COLORS[i]
    )

ax.set_xticks(x, datasets)
ax.set_ylabel("Median words")
ax.legend(frameon=False)

save_figure(
    fig,
    "12c_10_cross_dataset_length_shift",
    "Class-specific sentence length differences "
    "across datasets."
)

# Figure 11 — Review sample composition

fig, ax = plt.subplots(figsize=(9, 4.8))

review_pivot = REVIEW_SUMMARY.pivot(
    index="review_stratum",
    columns="Label",
    values="samples"
).reindex(
    columns=LABELS
).fillna(0)

bottom = np.zeros(len(review_pivot))

for i, label in enumerate(LABELS):

    ax.bar(
        review_pivot.index,
        review_pivot[label],
        bottom=bottom,
        color=COLORS[i],
        label=label
    )

    bottom += review_pivot[label].to_numpy()

ax.set_ylabel("Review samples")
ax.tick_params(axis="x", rotation=20)
ax.legend(frameon=False)

save_figure(
    fig,
    "12c_11_annotation_review_design",
    "Stratified sampling design for blinded "
    "human annotation review."
)

save_table(
    "12c_15_figure_manifest",
    FIGURE_RECORDS
)

# ================================================================
# STEP 266 — AUTOMATIC PERMANENT GITHUB BACKUP
# ================================================================

section("STEP 266 — PERMANENT GITHUB BACKUP")

SUMMARY = {
    "stage": "12C",
    "raw_becs_rows": len(RAW),
    "training_samples": len(TRAIN),
    "validation_samples": len(VAL),
    "excluded_conflicting_groups": len(conflict_ids),
    "excluded_conflicting_rows": len(CONFLICT),
    "oof_macro_f1": float(OOF_F1),
    "oof_samples": len(OOF_Y),
    "oof_errors": int(TRAIN.oof_error.sum()),
    "oof_false_neutral": int(
        (TRAIN.error_type == "false_neutral").sum()
    ),
    "oof_missed_neutral": int(
        (TRAIN.error_type == "missed_neutral").sum()
    ),
    "oof_polarity_reversal": int(
        (TRAIN.error_type == "polarity_reversal").sum()
    ),
    "annotation_review_samples": len(REVIEW),
    "human_verified_annotations": 0,
    "external_mapping_status": MAPPING_STATUS,
    "new_figures": len({
        r["figure"] for r in FIGURE_RECORDS
    }),
    "new_figure_files": len(FIGURE_RECORDS),
    "new_training": False,
    "new_gpu_inference": False,
    "internal_test_texts_inspected": False,
    "external_threshold_tuning": False,
    "automatic_relabeling": False,
    "automatic_training_sample_removal": False,
    "architectural_novelty_verified": False,
    "architectural_superiority_established": False,
    "limitations": [
        "Archived label mapping consistency is not "
        "independent verification of annotation guidelines.",
        "Lexical association does not establish "
        "causal shortcut learning.",
        "OOF disagreement does not establish "
        "annotation error.",
        "Semantic ambiguity requires human review.",
        "Previously opened evaluation cohorts "
        "are diagnostic, not untouched confirmation."
    ],
    "manual_saving_required": False,
    "google_drive_used": False
}

write_json(
    AUDIT / "stage12c_summary.json",
    SUMMARY
)

# Preserve complete executable source.

history = get_ipython().user_ns.get("In", [])

sources = [
    cell for cell in history
    if (
        "STAGE 12C — TRAINING DATA QUALITY" in cell
        and "STEP 266" in cell
        and len(cell) > 15000
    )
]

assert sources

source = sources[-1]

assert TOKEN not in source

(ROOT / "stage12c_complete.py").write_text(
    source,
    encoding="utf-8"
)

# Create private archive containing all new research
# artifacts, including the blinded review dataset.
# Do not include downloaded historical archives.

ARCHIVE = WORK / "sentiment_stage12c_private.zip"

with zipfile.ZipFile(
    ARCHIVE,
    "w",
    compression=zipfile.ZIP_DEFLATED
) as z:

    for path in ROOT.rglob("*"):

        if (
            path.is_file()
            and REC not in path.parents
        ):

            z.write(
                path,
                path.relative_to(ROOT)
            )

with zipfile.ZipFile(ARCHIVE) as z:

    assert z.testzip() is None

release_response = SESSION.get(
    f"{PRIVATE_API}/releases/tags/{NEW_TAG}",
    timeout=60
)

if release_response.status_code == 404:

    release = api(
        "POST",
        f"{PRIVATE_API}/releases",
        json={
            "tag_name": NEW_TAG,
            "name": "Stage 12C Training Quality Audit",
            "body": (
                "Training-only OOF diagnostics, "
                "annotation review preparation, "
                "figures and reproducibility assets."
            ),
            "draft": False,
            "prerelease": False
        }
    ).json()

else:

    release_response.raise_for_status()
    release = release_response.json()

def upload_verified(path):

    digest = sha256(path)

    name = (
        f"{path.stem}_{digest[:12]}"
        f"{path.suffix}"
    )

    existing = [
        a for a in assets(NEW_TAG)
        if a["name"] == name
    ]

    if existing:

        asset = existing[0]

    else:

        url = release[
            "upload_url"
        ].split("{")[0]

        with open(path, "rb") as f:

            response = SESSION.post(
                url,
                params={"name": name},
                headers={
                    "Content-Type":
                        "application/octet-stream"
                },
                data=f,
                timeout=600
            )

        response.raise_for_status()
        asset = response.json()

    remote = api(
        "GET",
        f"{PRIVATE_API}/releases/assets/"
        f"{asset['id']}"
    ).json()

    assert remote["size"] == path.stat().st_size

    assert (
        remote.get("digest")
        == f"sha256:{digest}"
    )

    print("Remote verified:", name)

    return {
        "asset_id": remote["id"],
        "name": name,
        "sha256": digest,
        "size_bytes": path.stat().st_size,
        "verified": True
    }

REMOTE_MANIFEST = []

for path in [
    ARCHIVE,
    PRIVATE / "stage12c_training_diagnostics.npz",
    PRIVATE / "blinded_annotation_review.csv",
    ROOT / "stage12c_complete.py"
]:

    REMOTE_MANIFEST.append(
        upload_verified(path)
    )

write_json(
    AUDIT / "remote_artifact_manifest.json",
    REMOTE_MANIFEST
)

# Public repository synchronization.
# Only aggregate tables, figures, audit and code.
# No raw sentences or per-sample predictions.

REPO = WORK / "sentiment_stage12c_github"

auth = base64.b64encode(
    f"x-access-token:{TOKEN}".encode()
).decode()

git_env = os.environ.copy()

git_env.update({
    "GIT_TERMINAL_PROMPT": "0",
    "GIT_CONFIG_COUNT": "1",
    "GIT_CONFIG_KEY_0":
        "http.https://github.com/.extraheader",
    "GIT_CONFIG_VALUE_0":
        f"AUTHORIZATION: basic {auth}"
})

def git(*args, cwd=None):

    result = subprocess.run(
        ["git", *args],
        cwd=cwd,
        env=git_env,
        capture_output=True,
        text=True
    )

    if result.returncode != 0:

        message = (
            result.stdout + result.stderr
        ).replace(
            TOKEN, "[REDACTED]"
        ).replace(
            auth, "[REDACTED]"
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

    assert git(
        "branch", "--show-current",
        cwd=REPO
    ) == BRANCH

    git(
        "pull", "--ff-only",
        cwd=REPO
    )

git(
    "merge-base",
    "--is-ancestor",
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

BACKUP = REPO / "research_stage12c"
BACKUP.mkdir(exist_ok=True)

for folder in [TABLES, AUDIT, FIGURES]:

    shutil.copytree(
        folder,
        BACKUP / folder.name,
        dirs_exist_ok=True
    )

shutil.copy2(
    ROOT / "stage12c_complete.py",
    BACKUP / "stage12c_complete.py"
)

for record in FIGURE_RECORDS:

    target = BACKUP / record["path"]

    assert target.exists()
    assert sha256(target) == record["sha256"]

git(
    "add",
    "research_stage12c",
    cwd=REPO
)

if git(
    "status",
    "--porcelain",
    "--",
    "research_stage12c",
    cwd=REPO
):

    git(
        "commit",
        "-m",
        "Stage 12C: training quality and neutral ambiguity audit",
        cwd=REPO
    )

git(
    "push",
    "origin",
    f"HEAD:{BRANCH}",
    cwd=REPO
)

local_head = git(
    "rev-parse", "HEAD",
    cwd=REPO
)

remote_head = git(
    "ls-remote",
    "origin",
    f"refs/heads/{BRANCH}",
    cwd=REPO
).split()[0]

assert local_head == remote_head

tracked = git(
    "ls-files",
    cwd=REPO
).splitlines()

inventory = {
    fmt: sum(
        p.lower().endswith(f".{fmt}")
        for p in tracked
    )
    for fmt in ["png", "pdf", "svg"]
}

# ================================================================
# FINAL RESEARCH REPORT
# ================================================================

section("FINAL STAGE 12C RESEARCH REPORT")

print("\nEXTERNAL LABEL MAPPING")
print(MAPPING.to_string(index=False))

print("\nCLASS PRIOR SHIFT")
print(PRIOR.to_string(index=False))

print("\nLINGUISTIC CHARACTERISTICS")
print(LING.to_string(index=False))

print("\nCONFLICTING ANNOTATION PATTERNS")
print(conflict_patterns.to_string(index=False))

print("\nNEAR-NEIGHBOR LABEL DISAGREEMENT")
print(NEIGHBORS.to_string(index=False))

print("\nOOF CLASSWISE DIFFICULTY")
print(OOF_SUMMARY.to_string(index=False))

print("\nOOF ERROR PROFILES")
print(ERROR_PROFILE.to_string(index=False))

print("\nCUE-ERROR ASSOCIATIONS")
print(CUE_EFFECTS.to_string(index=False))

print("\nCROSS-DATASET LENGTH SHIFT")
print(LENGTHS.to_string(index=False))

print("\nANNOTATION REVIEW DESIGN")
print(REVIEW_SUMMARY.to_string(index=False))

SUMMARY.update({
    "github_synchronized": True,
    "final_public_commit": local_head,
    "private_release": release["html_url"],
    "private_assets_verified":
        len(REMOTE_MANIFEST),
    "github_image_inventory": inventory,
    "runtime_minutes":
        (time.time() - START) / 60
})

print("\nRESEARCH SUMMARY")

print(
    json.dumps(
        SUMMARY,
        indent=2,
        ensure_ascii=False
    )
)

print("\nGitHub image inventory:", inventory)
print("Final commit:", local_head)
print("Private release:", release["html_url"])

print("GitHub synchronized: True")
print("Manual saving required: NO")
print("New model training: NO")
print("GPU inference: NO")

section("STAGE 12C COMPLETE")