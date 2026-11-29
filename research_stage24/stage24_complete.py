# ================================================================
# STAGE 24 — FINAL BICL SUPERVISION LOCKING
# STEPS 345–354
# CPU ONLY | NO GOOGLE DRIVE | AUTOMATIC GITHUB BACKUP
# ================================================================

import os
import io
import re
import json
import time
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

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

START = time.time()
SEED = 42

WORK = Path("/kaggle/working")
INPUT = Path("/kaggle/input")

ROOT = WORK / "sentiment_research_stage24"

REC = ROOT / "recovered"
PRIVATE = ROOT / "private"
TABLES = ROOT / "tables"
AUDIT = ROOT / "audit"
FIGURES = ROOT / "figures"

for folder in [REC, PRIVATE, TABLES, AUDIT, FIGURES]:
    folder.mkdir(parents=True, exist_ok=True)

for fmt in ["png", "pdf", "svg"]:
    (FIGURES / fmt).mkdir(exist_ok=True)

OWNER = "ankita6876"
PUBLIC_REPO = "bangla-sentiment-research"
PRIVATE_REPO = "bangla-sentiment-research-artifacts"

BRANCH = "research/reconstruction-20261127-080232"

PREVIOUS_COMMIT = (
    "3755a9c0923f95b1fa9e4329e540bc4b0520358e"
)

OLD_TAG = "stage22b-bicl-human-audit-v1"
NEW_TAG = "stage24-bicl-locked-supervision-v1"

LABELS = ["Negative", "Neutral", "Positive"]

LABEL_MAP = {
    label: i for i, label in enumerate(LABELS)
}

RAW_SHA = (
    "4580950af06bbfbe5bd79e20957b63a2e"
    "d122af2a6a3e685b10576d3f70241c5"
)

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

def text_hash(text):
    return hashlib.sha256(
        str(text).encode("utf-8")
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

# ================================================================
# STEP 345 — GITHUB AUTHENTICATION AND RECOVERY
# ================================================================

section("STEP 345 — VERIFIED ARTIFACT RECOVERY")

TOKEN = getpass.getpass(
    "Enter your working GitHub token: "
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
            "GET",
            url,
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

def recover(tag, prefix, suffix):

    release = api(
        "GET",
        f"{PRIVAPI}/releases/tags/{tag}"
    ).json()

    assets = paginate(
        f"{PRIVAPI}/releases/"
        f"{release['id']}/assets"
    )

    matches = [
        a for a in assets
        if a["name"].startswith(prefix)
        and a["name"].endswith(suffix)
    ]

    require(
        len(matches) == 1,
        f"Missing or ambiguous asset: {prefix}"
    )

    asset = matches[0]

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
            timeout=600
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
        "Artifact size mismatch."
    )

    print("Recovered and verified:", path.name)

    return path

OLD_PAIRS_PATH = recover(
    OLD_TAG,
    "bicl_verified_weighted_pairs_",
    ".csv"
)

QUEUE_PATH = recover(
    OLD_TAG,
    "neutral_rewrite_queue_",
    ".csv"
)

OLD_AUDIT_PATH = recover(
    OLD_TAG,
    "aligned_human_annotation_audit_",
    ".csv"
)

PROTOCOL_PATH = recover(
    OLD_TAG,
    "bicl_pilot_protocol_",
    ".json"
)

BASE_PACKAGE = recover(
    "stage6b-locked-baselines-v1",
    "stage6b_reproducibility_package",
    ".zip"
)

OLD = pd.read_csv(OLD_PAIRS_PATH)
QUEUE = pd.read_csv(QUEUE_PATH)
OLD_AUDIT = pd.read_csv(OLD_AUDIT_PATH)

PROTOCOL = json.loads(
    PROTOCOL_PATH.read_text()
)

require(len(OLD) == 157, "Old pair count mismatch.")
require(len(QUEUE) == 104, "Rewrite queue mismatch.")
require(len(OLD_AUDIT) == 329, "Audit count mismatch.")

print("GitHub authentication: PASS")
print("Previous verified pairs:", len(OLD))

# ================================================================
# STEP 346 — HUMAN-REVIEWED CSV RECOVERY
# ================================================================

section("STEP 346 — REVIEWED NEUTRAL REWRITES")

paths = [
    p for p in INPUT.rglob("*.csv")
    if p.name.lower().startswith(
        "neutral_rewrite_reviewed"
    )
]

require(
    bool(paths),
    "Attach neutral_rewrite_reviewed(1).csv."
)

require(
    len({sha(p) for p in paths}) == 1,
    "Multiple different reviewed files found."
)

REVIEW_PATH = paths[0]

REVIEW = pd.read_csv(
    REVIEW_PATH,
    encoding="utf-8-sig",
    keep_default_na=False
)

required = [
    "review_id",
    "source_text",
    "failed_candidate",
    "rewritten_neutral_sentence",
    "rewrite_possible_yes_no"
]

require(
    set(required).issubset(REVIEW.columns),
    "Required rewrite columns missing."
)

require(len(REVIEW) == 104, "Expected 104 rows.")

require(
    REVIEW.review_id.is_unique,
    "Duplicate review IDs."
)

require(
    set(REVIEW.review_id) == set(QUEUE.review_id),
    "Rewrite review ID mismatch."
)

REVIEW = REVIEW.sort_values(
    "review_id"
).reset_index(drop=True)

QUEUE = QUEUE.sort_values(
    "review_id"
).reset_index(drop=True)

for column in ["source_text", "failed_candidate"]:

    require(
        np.array_equal(
            REVIEW[column].astype(str),
            QUEUE[column].astype(str)
        ),
        f"Original text modified: {column}"
    )

REVIEW["rewrite_possible_yes_no"] = (
    REVIEW.rewrite_possible_yes_no
    .astype(str)
    .str.strip()
    .str.title()
)

require(
    REVIEW.rewrite_possible_yes_no.isin(
        ["Yes", "No"]
    ).all(),
    "Invalid Yes/No values."
)

ACCEPTED = REVIEW[
    REVIEW.rewrite_possible_yes_no == "Yes"
].copy()

require(
    ACCEPTED.rewritten_neutral_sentence
    .str.strip().ne("").all(),
    "Accepted rewrite contains empty text."
)

shutil.copy2(
    REVIEW_PATH,
    PRIVATE / "neutral_rewrite_reviewed_original.csv"
)

print("Review ID integrity: PASS")
print("Original sentence integrity: PASS")
print("Total reviewed:", len(REVIEW))
print("Human-approved rewrites:", len(ACCEPTED))

# Provenance explicitly confirmed by the user.
PROVENANCE = {
    "generation": "AI-assisted neutral reconstruction",
    "rewrite_verification": "manual human review",
    "verification_confirmed_by_user": True,
    "independent_second_reviewer": False,
    "rewrite_review_file_sha256": sha(REVIEW_PATH),
    "new_grammar_scores_available": False,
    "annotation_scope": "neutrality, grammaticality, "
                        "context and factual preservation"
}

save_json(
    AUDIT / "annotation_provenance.json",
    PROVENANCE
)

# ================================================================
# STEP 347 — SOURCE ALIGNMENT AND RECONSTRUCTION
# ================================================================

section("STEP 347 — SOURCE ALIGNMENT")

require(
    OLD_AUDIT.review_id.is_unique,
    "Previous audit IDs not unique."
)

META_COLUMNS = [
    "review_id",
    "candidate_id",
    "source_id",
    "source_group_id",
    "source_sentiment",
    "source_agreement",
    "intervention"
]

NEW = ACCEPTED.merge(
    OLD_AUDIT[META_COLUMNS],
    on="review_id",
    validate="one_to_one"
)

require(
    len(NEW) == len(ACCEPTED),
    "Accepted rewrite alignment failed."
)

require(
    NEW.intervention.eq("evidence_removal").all(),
    "Unexpected intervention type."
)

require(
    NEW.source_agreement.astype(str)
    .str.lower().eq("true").all(),
    "Original source sentiment not verified."
)

require(
    NEW.source_sentiment.isin(
        ["Negative", "Positive"]
    ).all(),
    "Invalid original sentiment."
)

NEW["source_norm"] = (
    NEW.source_text.map(normalize)
)

NEW["candidate_text"] = (
    NEW.rewritten_neutral_sentence
    .astype(str).str.strip()
)

NEW["candidate_norm"] = (
    NEW.candidate_text.map(normalize)
)

NEW["candidate_text_hash"] = (
    NEW.candidate_norm.map(text_hash)
)

require(
    np.array_equal(
        NEW.source_norm.map(text_hash),
        NEW.source_id
    ),
    "Source identity hash mismatch."
)

NEW["candidate_sentiment"] = "Neutral"

NEW["human_source_label"] = (
    NEW.source_sentiment.map(LABEL_MAP)
)

NEW["human_target_label"] = 1

NEW["intervention"] = "neutral_reconstruction"

NEW["annotation_status"] = (
    "AI_assisted_single_human_verified"
)

# No numerical grammar rating was collected
# for the reconstructed sentences.
NEW["grammaticality_1_to_5"] = np.nan

NEW["generation_method"] = (
    "context_aware_neutral_reconstruction"
)

NEW["pair_id"] = NEW.apply(
    lambda r: text_hash(
        str(r.source_id) + "|" +
        str(r.candidate_text_hash)
    ),
    axis=1
)

NEW["identity_edit"] = (
    NEW.source_norm == NEW.candidate_norm
)

NEW["empty_edit"] = (
    NEW.candidate_norm.str.len() == 0
)

NEW["duplicate_rewrite"] = (
    NEW.sort_values("review_id")
    .duplicated(
        "candidate_text_hash",
        keep="first"
    )
)

print("Aligned approved rewrites:", len(NEW))
print("Identity edits:", int(NEW.identity_edit.sum()))
print("Empty edits:", int(NEW.empty_edit.sum()))
print(
    "Repeated normalized rewrites:",
    int(NEW.duplicate_rewrite.sum())
)

# ================================================================
# STEP 348 — EXACT TRAINING MEMBERSHIP RECOVERY
# ================================================================

section("STEP 348 — LOCKED PARTITION RECOVERY")

def zip_member(path, suffix):

    with zipfile.ZipFile(path) as z:

        matches = [
            name for name in z.namelist()
            if name.endswith(suffix)
        ]

        require(
            len(matches) == 1,
            f"Partition not found: {suffix}"
        )

        return z.read(matches[0])

PARTITIONS = {}

for split in ["train", "val", "test"]:

    PARTITIONS[split] = pd.read_csv(
        io.BytesIO(
            zip_member(
                BASE_PACKAGE,
                f"partitions/seed42_{split}.csv"
            )
        ),
        dtype={"sample_id": str}
    )

require(
    len(PARTITIONS["train"]) == 9204,
    "Training membership mismatch."
)

require(
    len(PARTITIONS["val"]) == 1840,
    "Validation membership mismatch."
)

require(
    len(PARTITIONS["test"]) == 1849,
    "Test membership mismatch."
)

TRAIN_IDS = set(
    PARTITIONS["train"].sample_id
)

HELDOUT_IDS = (
    set(PARTITIONS["val"].sample_id)
    | set(PARTITIONS["test"].sample_id)
)

require(
    not TRAIN_IDS.intersection(HELDOUT_IDS),
    "Partition overlap detected."
)

require(
    set(OLD.source_id).issubset(TRAIN_IDS),
    "Old pair source outside training partition."
)

require(
    set(NEW.source_id).issubset(TRAIN_IDS),
    "New pair source outside training partition."
)

raw_paths = [
    p for p in INPUT.rglob("BECS Dataset.csv")
    if sha(p) == RAW_SHA
]

require(
    bool(raw_paths),
    "Original verified BECS dataset not found."
)

RAW = pd.read_csv(raw_paths[0])

def recover_text(split):

    membership = PARTITIONS[split]

    texts = RAW.iloc[
        membership.raw_row_id.to_numpy(dtype=int)
    ].Bangla.map(normalize).reset_index(drop=True)

    require(
        np.array_equal(
            texts.map(text_hash),
            membership.sample_id.to_numpy()
        ),
        f"{split} text membership mismatch."
    )

    return texts

TRAIN_TEXT = recover_text("train")

# Held-out text is accessed solely to detect
# contamination. Held-out labels are not used.

HELDOUT_TEXT = pd.concat(
    [
        recover_text("val"),
        recover_text("test")
    ],
    ignore_index=True
)

TRAIN_LABELS = dict(zip(
    PARTITIONS["train"].sample_id,
    PARTITIONS["train"].Label
))

def label_id(value):

    if str(value).strip() in ["0", "1", "2"]:
        return int(value)

    if str(value).strip() in ["0.0", "1.0", "2.0"]:
        return int(float(value))

    return LABEL_MAP.get(
        str(value).strip().title(),
        -1
    )

TRAIN_LABELS = {
    key: label_id(value)
    for key, value in TRAIN_LABELS.items()
}

require(
    set(TRAIN_LABELS.values()).issubset({0, 1, 2}),
    "Unexpected training label encoding."
)

require(
    np.array_equal(
        NEW.source_id.map(TRAIN_LABELS),
        NEW.human_source_label
    ),
    "New source labels disagree with training labels."
)

require(
    np.array_equal(
        OLD.source_id.map(TRAIN_LABELS),
        OLD.human_source_label.astype(int)
    ),
    "Old source labels disagree with training labels."
)

print("Training samples:", len(TRAIN_IDS))
print("Held-out samples:", len(HELDOUT_IDS))
print("Training membership integrity: PASS")
print("Source label integrity: PASS")

# ================================================================
# STEP 349 — DUPLICATE AND CONTAMINATION AUDIT
# ================================================================

section("STEP 349 — CONTAMINATION SCREENING")

OLD["candidate_norm"] = (
    OLD.candidate_text.map(normalize)
)

OLD["source_norm"] = (
    OLD.source_text.map(normalize)
)

require(
    np.array_equal(
        OLD.candidate_norm.map(text_hash),
        OLD.candidate_text_hash
    ),
    "Previous candidate hash mismatch."
)

OLD_HASHES = set(OLD.candidate_text_hash)

NEW["exact_heldout_overlap"] = (
    NEW.candidate_text_hash.isin(HELDOUT_IDS)
)

NEW["exact_previous_overlap"] = (
    NEW.candidate_text_hash.isin(OLD_HASHES)
)

NEW["exact_training_overlap"] = (
    NEW.candidate_text_hash.isin(TRAIN_IDS)
)

# Exclude exact existing training sentences
# from newly generated supervision.

VECTORIZER = TfidfVectorizer(
    analyzer="char",
    ngram_range=(3, 5),
    min_df=2,
    max_features=100000,
    dtype=np.float32,
    norm="l2"
)

VECTORIZER.fit(TRAIN_TEXT.tolist())

H = VECTORIZER.transform(
    HELDOUT_TEXT.tolist()
)

NN = NearestNeighbors(
    n_neighbors=1,
    metric="cosine",
    algorithm="brute",
    n_jobs=-1
).fit(H)

def similarity_audit(texts):

    if not len(texts):
        return np.array([]), np.array([], dtype=bool)

    X = VECTORIZER.transform(
        list(texts)
    )

    distance, _ = NN.kneighbors(X)

    nonzero = np.asarray(
        X.getnnz(axis=1)
    ) > 0

    return (
        1 - distance[:, 0],
        nonzero
    )

NEW["heldout_max_similarity"], NEW[
    "nonzero_feature_pass"
] = similarity_audit(NEW.candidate_norm)

OLD["heldout_max_similarity"], OLD[
    "nonzero_feature_pass"
] = similarity_audit(OLD.candidate_norm)

NEW["near_duplicate_overlap"] = (
    NEW.heldout_max_similarity >= .90
)

NEW["eligible"] = (
    ~NEW.identity_edit
    & ~NEW.empty_edit
    & ~NEW.duplicate_rewrite
    & ~NEW.exact_heldout_overlap
    & ~NEW.exact_previous_overlap
    & ~NEW.exact_training_overlap
    & ~NEW.near_duplicate_overlap
    & NEW.nonzero_feature_pass
)

OLD["eligible"] = (
    ~OLD.candidate_text_hash.isin(HELDOUT_IDS)
    & (OLD.heldout_max_similarity < .90)
    & OLD.nonzero_feature_pass
)

NEW["exclusion_reason"] = NEW.apply(
    lambda row: "|".join([
        name for name, failed in [
            ("identity_edit", row.identity_edit),
            ("empty_edit", row.empty_edit),
            ("duplicate_rewrite", row.duplicate_rewrite),
            ("heldout_exact", row.exact_heldout_overlap),
            ("previous_exact", row.exact_previous_overlap),
            ("training_exact", row.exact_training_overlap),
            ("heldout_near", row.near_duplicate_overlap),
            ("zero_features", not row.nonzero_feature_pass)
        ]
        if failed
    ]),
    axis=1
)

NEW.to_csv(
    PRIVATE / "neutral_reconstruction_audit.csv",
    index=False
)

NEW_OK = NEW[NEW.eligible].copy()
OLD_OK = OLD[OLD.eligible].copy()

SCREEN = table(
    "24_01_rewrite_screening",
    [
        {"criterion": "Human-approved", "count": len(NEW)},
        {"criterion": "Repeated rewrite",
         "count": int(NEW.duplicate_rewrite.sum())},
        {"criterion": "Identity edit",
         "count": int(NEW.identity_edit.sum())},
        {"criterion": "Held-out exact",
         "count": int(NEW.exact_heldout_overlap.sum())},
        {"criterion": "Previous candidate exact",
         "count": int(NEW.exact_previous_overlap.sum())},
        {"criterion": "Existing training exact",
         "count": int(NEW.exact_training_overlap.sum())},
        {"criterion": "Held-out near duplicate",
         "count": int(NEW.near_duplicate_overlap.sum())},
        {"criterion": "Zero features",
         "count": int((~NEW.nonzero_feature_pass).sum())},
        {"criterion": "Eligible new rewrites",
         "count": len(NEW_OK)}
    ]
)

print(SCREEN.to_string(index=False))
print("Previous pairs retained:", len(OLD_OK))
print("New rewrites retained:", len(NEW_OK))

del RAW, H, HELDOUT_TEXT

# ================================================================
# STEP 350 — FINAL PAIR CONSTRUCTION
# ================================================================

section("STEP 350 — FINAL SUPERVISION CONSTRUCTION")

OLD_OK["generation_method"] = (
    "lexical_intervention"
)

OLD_OK["pair_id"] = OLD_OK.apply(
    lambda r: text_hash(
        str(r.source_id) + "|" +
        str(r.candidate_text_hash)
    ),
    axis=1
)

OLD_OK["quality_weight"] = (
    OLD_OK.grammaticality_1_to_5.astype(float) / 5
)

# Rewrites passed binary human review.
# Assign unit weight without fabricating a grammar score.

NEW_OK["quality_weight"] = 1.0

COLUMNS = [
    "pair_id",
    "review_id",
    "source_id",
    "source_group_id",
    "source_text",
    "candidate_text",
    "candidate_text_hash",
    "source_sentiment",
    "candidate_sentiment",
    "human_source_label",
    "human_target_label",
    "intervention",
    "generation_method",
    "annotation_status",
    "grammaticality_1_to_5",
    "quality_weight",
    "heldout_max_similarity"
]

PAIRS = pd.concat(
    [
        OLD_OK[COLUMNS],
        NEW_OK[COLUMNS]
    ],
    ignore_index=True
)

# Check for inconsistent labels assigned
# to identical generated sentences.

conflicts = (
    PAIRS.groupby("candidate_text_hash")
    .human_target_label.nunique()
)

CONFLICT_HASHES = set(
    conflicts[conflicts > 1].index
)

CONFLICT_ROWS = PAIRS[
    PAIRS.candidate_text_hash.isin(CONFLICT_HASHES)
].copy()

CONFLICT_ROWS.to_csv(
    PRIVATE / "conflicting_generated_pairs.csv",
    index=False
)

PAIRS = PAIRS[
    ~PAIRS.candidate_text_hash.isin(CONFLICT_HASHES)
].copy()

# Also exclude generated targets conflicting
# with labels of identical original training texts.

PAIRS["existing_training_label"] = (
    PAIRS.candidate_text_hash.map(TRAIN_LABELS)
)

existing_conflict = (
    PAIRS.existing_training_label.notna()
    & (
        PAIRS.existing_training_label
        != PAIRS.human_target_label
    )
)

PAIRS[
    existing_conflict
].to_csv(
    PRIVATE / "training_label_conflicts.csv",
    index=False
)

PAIRS = PAIRS[~existing_conflict].copy()

before_dedup = len(PAIRS)

PAIRS = (
    PAIRS.sort_values(
        ["quality_weight", "pair_id"],
        ascending=[False, True]
    )
    .drop_duplicates(
        "candidate_text_hash",
        keep="first"
    )
    .sort_values("pair_id")
    .reset_index(drop=True)
)

FINAL_DUPLICATES = before_dedup - len(PAIRS)

PAIRS["human_source_label"] = (
    PAIRS.human_source_label.astype(int)
)

PAIRS["human_target_label"] = (
    PAIRS.human_target_label.astype(int)
)

PAIRS["boundary_mask"] = (
    PAIRS.human_source_label
    != PAIRS.human_target_label
).astype(int)

PAIRS["consistency_mask"] = (
    1 - PAIRS.boundary_mask
)

require(
    PAIRS.pair_id.is_unique,
    "Final pair IDs not unique."
)

require(
    PAIRS.candidate_text_hash.is_unique,
    "Final generated targets not unique."
)

require(
    not set(PAIRS.candidate_text_hash)
    .intersection(HELDOUT_IDS),
    "Final exact held-out contamination."
)

require(
    PAIRS.heldout_max_similarity.lt(.90).all(),
    "Final near-duplicate audit failed."
)

require(
    set(PAIRS.source_id).issubset(TRAIN_IDS),
    "Final source membership failed."
)

print("Final unique pairs:", len(PAIRS))
print("Additional final duplicates removed:", FINAL_DUPLICATES)
print("Conflicting generated rows:", len(CONFLICT_ROWS))
print("Existing training label conflicts:", int(existing_conflict.sum()))
print("Final integrity checks: PASS")

# ================================================================
# STEP 351 — WEIGHTING AND SUPERVISION LOCK
# ================================================================

section("STEP 351 — SUPERVISION LOCK")

if len(PAIRS):

    counts = PAIRS.human_target_label.value_counts()

    reference = len(PAIRS) / 3

    PAIRS["class_balance_weight"] = (
        PAIRS.human_target_label.map(
            lambda label: float(
                np.clip(
                    reference / counts[label],
                    .5,
                    3.0
                )
            )
        )
    )

    PAIRS["combined_weight"] = (
        PAIRS.quality_weight
        * PAIRS.class_balance_weight
    )

    PAIRS["combined_weight"] /= (
        PAIRS.combined_weight.mean()
    )

else:

    PAIRS["class_balance_weight"] = pd.Series(
        dtype=float
    )

    PAIRS["combined_weight"] = pd.Series(
        dtype=float
    )

LOCKED_PAIRS = PRIVATE / "bicl_locked_training_pairs.csv"

PAIRS.to_csv(
    LOCKED_PAIRS,
    index=False,
    encoding="utf-8"
)

LOCKED_NPZ = PRIVATE / "bicl_locked_supervision.npz"

np.savez_compressed(
    LOCKED_NPZ,
    pair_id=PAIRS.pair_id.to_numpy(dtype=str),
    source_id=PAIRS.source_id.to_numpy(dtype=str),
    candidate_hash=PAIRS.candidate_text_hash.to_numpy(dtype=str),
    source_label=PAIRS.human_source_label.to_numpy(dtype=np.int64),
    target_label=PAIRS.human_target_label.to_numpy(dtype=np.int64),
    weight=PAIRS.combined_weight.to_numpy(dtype=np.float32),
    boundary_mask=PAIRS.boundary_mask.to_numpy(dtype=np.int64),
    consistency_mask=PAIRS.consistency_mask.to_numpy(dtype=np.int64)
)

CLASS_COUNTS = table(
    "24_02_locked_class_distribution",
    [
        {
            "class": label,
            "pairs": int(
                PAIRS.candidate_sentiment.eq(label).sum()
            )
        }
        for label in LABELS
    ]
)

TRANSITIONS = table(
    "24_03_locked_transitions",
    [
        {
            "source": source,
            "target": target,
            "pairs": int((
                PAIRS.source_sentiment.eq(source)
                & PAIRS.candidate_sentiment.eq(target)
            ).sum())
        }
        for source in LABELS
        for target in LABELS
    ]
)

INTERVENTIONS = table(
    "24_04_locked_interventions",
    PAIRS.groupby("intervention")
    .size()
    .rename("pairs")
    .reset_index()
)

N_TOTAL = len(PAIRS)

N_NEUTRAL = int(
    PAIRS.human_target_label.eq(1).sum()
)

N_REVERSAL = int(
    PAIRS.intervention.eq("polarity_reversal").sum()
)

N_PRESERVATION = int(
    PAIRS.consistency_mask.sum()
)

N_BOUNDARY = int(
    PAIRS.boundary_mask.sum()
)

GATES = table(
    "24_05_pilot_quantity_gates",
    [
        {
            "criterion": "Total pairs",
            "observed": N_TOTAL,
            "minimum": PROTOCOL["pilot_minimum_pairs"]
        },
        {
            "criterion": "Neutral targets",
            "observed": N_NEUTRAL,
            "minimum": PROTOCOL["pilot_minimum_neutral_targets"]
        },
        {
            "criterion": "Polarity reversals",
            "observed": N_REVERSAL,
            "minimum": PROTOCOL["pilot_minimum_reversals"]
        },
        {
            "criterion": "Preservation pairs",
            "observed": N_PRESERVATION,
            "minimum": PROTOCOL["pilot_minimum_preservation"]
        }
    ]
)

GATES["pass"] = (
    GATES.observed >= GATES.minimum
)

GATES = table(
    "24_05_pilot_quantity_gates",
    GATES
)

PILOT_READY = bool(GATES["pass"].all())

print(CLASS_COUNTS.to_string(index=False))
print(INTERVENTIONS.to_string(index=False))
print(GATES.to_string(index=False))

print("Boundary supervision pairs:", N_BOUNDARY)
print("Consistency supervision pairs:", N_PRESERVATION)
print("Unique source sentences:", PAIRS.source_id.nunique())
print("Unique source groups:", PAIRS.source_group_id.nunique())
print("Locked CSV SHA256:", sha(LOCKED_PAIRS))
print("Locked NPZ SHA256:", sha(LOCKED_NPZ))

# ================================================================
# STEP 352 — LOCKED EXPERIMENTAL PROTOCOL
# ================================================================

section("STEP 352 — BICL EXPERIMENTAL PROTOCOL")

FINAL_PROTOCOL = {
    "method": "Boundary Intervention and Consistency Learning",
    "working_name": "BICL-Net",
    "backbone": "csebuetnlp/banglabert",
    "architecture_type": (
        "shared sentiment encoder with intervention-aware "
        "training objectives"
    ),
    "inference": "single sentence, no counterfactual required",
    "training_partition": "reconstructed_seed42",
    "training_samples": 9204,
    "validation_samples": 1840,
    "test_samples": 1849,
    "locked_pairs": N_TOTAL,
    "locked_pairs_sha256": sha(LOCKED_PAIRS),
    "locked_supervision_sha256": sha(LOCKED_NPZ),
    "neutral_targets": N_NEUTRAL,
    "boundary_pairs": N_BOUNDARY,
    "preservation_pairs": N_PRESERVATION,
    "unique_source_groups": int(
        PAIRS.source_group_id.nunique()
    ),
    "annotation_provenance": PROVENANCE,
    "weighting": {
        "original_pairs": "grammar rating divided by five",
        "neutral_rewrites": "unit quality weight",
        "class_weight": "inverse target frequency, clipped 0.5 to 3",
        "normalization": "mean pair weight equals one",
        "interpretation": "heuristic, not calibrated reliability"
    },
    "loss": {
        "original": "cross entropy",
        "counterfactual": "weighted cross entropy",
        "boundary": (
            "relu(m-z_a(x)+z_b(x)) + "
            "relu(m+z_a(x_prime)-z_b(x_prime))"
        ),
        "consistency": "Jensen-Shannon divergence",
        "alpha": 1.0,
        "lambda_boundary": 0.2,
        "lambda_consistency": 0.1,
        "margin": 0.5,
        "empty_subset_policy": "zero loss"
    },
    "experiments": {
        "E1": {
            "name": "Standard BanglaBERT",
            "counterfactual": False,
            "boundary": False,
            "consistency": False
        },
        "E2": {
            "name": "Original-source replay control",
            "counterfactual": False,
            "boundary": False,
            "consistency": False
        },
        "E3": {
            "name": "Counterfactual CE",
            "counterfactual": True,
            "boundary": False,
            "consistency": False
        },
        "E4": {
            "name": "Counterfactual CE + boundary",
            "counterfactual": True,
            "boundary": True,
            "consistency": False
        },
        "E5": {
            "name": "Counterfactual CE + consistency",
            "counterfactual": True,
            "boundary": False,
            "consistency": True
        },
        "E6": {
            "name": "Full BICL",
            "counterfactual": True,
            "boundary": True,
            "consistency": True
        }
    },
    "controls": {
        "same_pretrained_backbone": True,
        "same_training_partition": True,
        "same_optimizer_update_budget": True,
        "same_original_batch_schedule": True,
        "same_auxiliary_pair_schedule_E2_to_E6": True,
        "same_pair_weights_E2_to_E6": True,
        "same_checkpoint_selection_metric": True,
        "same_counterfactual_pairs_E3_to_E6": True,
        "historical_evaluations_are_development_evidence": True,
        "independent_confirmation_required": True
    },
    "training_config": {
        "max_length": 96,
        "epochs": 4,
        "microbatch": 16,
        "gradient_accumulation": 2,
        "effective_original_batch": 32,
        "auxiliary_pairs_per_microbatch": 4,
        "encoder_lr": 2e-5,
        "weight_decay": 0.01,
        "warmup_ratio": 0.10,
        "gradient_clip": 1.0,
        "screening_seed": 42,
        "confirmation_seeds": [123, 2026],
        "selection_metric": "validation_macro_f1"
    },
    "primary_comparison": "E6 versus E3",
    "secondary_comparisons": [
        "E6 versus E1",
        "E6 versus E2",
        "E6 versus E4",
        "E6 versus E5"
    ],
    "screening_minimum_gain": 0.01,
    "statistical_analysis": {
        "paired_group_bootstrap_replicates": 5000,
        "confidence_level": 0.95,
        "multiple_comparison_adjustment": "Holm"
    },
    "pilot_quantity_gate_pass": PILOT_READY,
    "novelty_verified": False,
    "superiority_established": False,
    "training_performed": False
}

PROTOCOL_FILE = AUDIT / "bicl_locked_protocol.json"

save_json(PROTOCOL_FILE, FINAL_PROTOCOL)

print("Protocol SHA256:", sha(PROTOCOL_FILE))
print("Pilot quantity gate:", PILOT_READY)

print(
    "Decision:",
    "READY FOR CONTROLLED PILOT"
    if PILOT_READY
    else "ADDITIONAL VERIFIED SUPERVISION REQUIRED"
)

# ================================================================
# STEP 353 — PUBLICATION FIGURES
# ================================================================

section("STEP 353 — PUBLICATION FIGURES")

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

# Figure 1 — Rewrite screening funnel

fig, ax = plt.subplots(figsize=(7, 4))

bars = ax.bar(
    [
        "Rewrite queue",
        "Human approved",
        "Eligible rewrites"
    ],
    [len(REVIEW), len(NEW), len(NEW_OK)]
)

ax.bar_label(bars)
ax.set_ylabel("Sentence pairs")

figure(
    fig,
    "24_01_rewrite_screening",
    "Human review and contamination screening "
    "of reconstructed neutral sentences."
)

# Figure 2 — Class distribution before and after

fig, ax = plt.subplots(figsize=(7, 4))

x = np.arange(3)

before = [
    int(OLD.candidate_sentiment.eq(label).sum())
    for label in LABELS
]

after = CLASS_COUNTS.pairs.to_numpy()

ax.bar(
    x-.18, before, .36,
    label="Before reconstruction"
)

ax.bar(
    x+.18, after, .36,
    label="Final locked pool"
)

ax.set_xticks(x, LABELS)
ax.set_ylabel("Target sentence pairs")
ax.legend(frameon=False)

figure(
    fig,
    "24_02_class_coverage",
    "Target-class coverage before and after "
    "neutral reconstruction."
)

# Figure 3 — Intervention distribution

fig, ax = plt.subplots(figsize=(8, 4))

sub = INTERVENTIONS.sort_values("pairs")

bars = ax.barh(
    sub.intervention.str.replace("_", " "),
    sub.pairs
)

ax.bar_label(bars)
ax.set_xlabel("Locked sentence pairs")

figure(
    fig,
    "24_03_intervention_coverage",
    "Distribution of locked intervention types."
)

# Figure 4 — Transition matrix

fig, ax = plt.subplots(figsize=(5.5, 4.5))

matrix = (
    TRANSITIONS.pivot(
        index="source",
        columns="target",
        values="pairs"
    )
    .reindex(index=LABELS, columns=LABELS)
    .fillna(0)
    .to_numpy()
)

im = ax.imshow(matrix, cmap="Blues")

for i in range(3):
    for j in range(3):

        ax.text(
            j, i, str(int(matrix[i, j])),
            ha="center",
            va="center",
            color=(
                "white"
                if matrix[i, j] > matrix.max()/2
                else "black"
            )
        )

ax.set_xticks(range(3), LABELS)
ax.set_yticks(range(3), LABELS)

ax.set_xlabel("Target sentiment")
ax.set_ylabel("Source sentiment")

fig.colorbar(im, ax=ax)

figure(
    fig,
    "24_04_transition_matrix",
    "Sentiment transition coverage of the "
    "locked counterfactual supervision."
)

# Figure 5 — Pilot gate coverage

fig, ax = plt.subplots(figsize=(7, 4))

ratio = GATES.observed / GATES.minimum

ax.barh(GATES.criterion, ratio)

ax.axvline(
    1.0,
    linestyle="--",
    label="Minimum requirement"
)

ax.set_xlabel("Observed / minimum")
ax.legend(frameon=False)

figure(
    fig,
    "24_05_pilot_gate_coverage",
    "Coverage of previously specified pilot "
    "quantity requirements."
)

# Figure 6 — Boundary versus consistency

fig, ax = plt.subplots(figsize=(6, 4))

bars = ax.bar(
    ["Boundary-changing", "Sentiment-preserving"],
    [N_BOUNDARY, N_PRESERVATION]
)

ax.bar_label(bars)
ax.set_ylabel("Locked sentence pairs")

figure(
    fig,
    "24_06_loss_supervision",
    "Available supervision for boundary and "
    "consistency objectives."
)

# Figure 7 — Held-out similarity

fig, ax = plt.subplots(figsize=(7, 4))

ax.hist(
    PAIRS.heldout_max_similarity,
    bins=np.linspace(0, 1, 21)
)

ax.axvline(
    .90,
    linestyle="--",
    label="Exclusion threshold"
)

ax.set_xlabel("Maximum held-out character TF-IDF similarity")
ax.set_ylabel("Locked pairs")
ax.legend(frameon=False)

figure(
    fig,
    "24_07_contamination_audit",
    "Lexical near-duplicate screening of "
    "locked training pairs."
)

# Figure 8 — Pair weight distribution

fig, ax = plt.subplots(figsize=(6, 4))

if len(PAIRS):

    ax.hist(
        PAIRS.combined_weight,
        bins=15
    )

ax.set_xlabel("Normalized training pair weight")
ax.set_ylabel("Sentence pairs")

figure(
    fig,
    "24_08_pair_weight_distribution",
    "Distribution of provisional quality "
    "and class-balancing weights."
)

table(
    "24_06_figure_manifest",
    FIGURE_RECORDS
)

# ================================================================
# STEP 354 — PERMANENT GITHUB BACKUP
# ================================================================

section("STEP 354 — PERMANENT GITHUB BACKUP")

SUMMARY = {
    "stage": 24,
    "rewrite_queue": len(REVIEW),
    "human_approved_rewrites": len(NEW),
    "eligible_new_rewrites_before_final_merge": len(NEW_OK),
    "previous_pairs_retained_before_final_merge": len(OLD_OK),
    "final_locked_pairs": N_TOTAL,
    "final_neutral_targets": N_NEUTRAL,
    "final_polarity_reversals": N_REVERSAL,
    "final_preservation_pairs": N_PRESERVATION,
    "final_boundary_pairs": N_BOUNDARY,
    "unique_source_sentences": int(
        PAIRS.source_id.nunique()
    ),
    "unique_source_groups": int(
        PAIRS.source_group_id.nunique()
    ),
    "final_duplicate_targets_removed": FINAL_DUPLICATES,
    "conflicting_generated_rows": len(CONFLICT_ROWS),
    "training_label_conflicts": int(existing_conflict.sum()),
    "heldout_exact_overlap": 0,
    "heldout_similarity_threshold": .90,
    "heldout_near_duplicate_audit_pass": True,
    "heldout_text_used_for_exclusion_only": True,
    "heldout_labels_used_for_selection": False,
    "external_data_used": False,
    "independent_second_reviewer": False,
    "new_training": False,
    "novelty_verified": False,
    "superiority_established": False,
    "pilot_quantity_gate_pass": PILOT_READY,
    "locked_pairs_sha256": sha(LOCKED_PAIRS),
    "locked_supervision_sha256": sha(LOCKED_NPZ),
    "locked_protocol_sha256": sha(PROTOCOL_FILE),
    "new_figures": len(FIGURE_RECORDS)//3,
    "new_figure_files": len(FIGURE_RECORDS),
    "decision": (
        "READY FOR CONTROLLED BICL PILOT"
        if PILOT_READY else
        "PILOT QUANTITY GATE NOT MET"
    )
}

save_json(
    AUDIT / "stage24_summary.json",
    SUMMARY
)

# Recover the complete executed source.

history = get_ipython().user_ns.get("In", [])

source_candidates = [
    cell for cell in history
    if "STAGE 24 — FINAL BICL SUPERVISION LOCKING" in cell
    and "STEP 354" in cell
    and len(cell) > 10000
]

require(
    bool(source_candidates),
    "Executed source recovery failed."
)

SOURCE = ROOT / "stage24_complete.py"

SOURCE.write_text(
    source_candidates[-1],
    encoding="utf-8"
)

require(
    TOKEN not in SOURCE.read_text(),
    "Credential detected in source."
)

# Create or recover private release.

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
            "name": "Stage 24 BICL Locked Supervision",
            "draft": False,
            "prerelease": False
        }
    ).json()

else:

    response.raise_for_status()
    RELEASE = response.json()

REMOTE_RECORDS = []

def upload(path):

    digest = sha(path)

    name = (
        f"{path.stem}_{digest[:12]}"
        f"{path.suffix}"
    )

    existing = paginate(
        f"{PRIVAPI}/releases/"
        f"{RELEASE['id']}/assets"
    )

    matches = [
        a for a in existing
        if a["name"] == name
    ]

    if matches:

        asset = matches[0]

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
                timeout=1200
            )

        response.raise_for_status()
        asset = response.json()

    remote = api(
        "GET",
        f"{PRIVAPI}/releases/assets/{asset['id']}"
    ).json()

    require(
        remote["size"] == path.stat().st_size,
        "Remote size mismatch."
    )

    require(
        remote.get("digest") == "sha256:" + digest,
        "Remote SHA256 mismatch."
    )

    REMOTE_RECORDS.append({
        "name": name,
        "asset_id": remote["id"],
        "sha256": digest,
        "size_bytes": remote["size"]
    })

    print("Remote verified:", name)

ARCHIVE = WORK / "stage24_private_archive.zip"

with zipfile.ZipFile(
    ARCHIVE,
    "w",
    compression=zipfile.ZIP_DEFLATED
) as z:

    for folder in [
        PRIVATE, TABLES, AUDIT, FIGURES
    ]:

        for path in folder.rglob("*"):

            if path.is_file():

                z.write(
                    path,
                    path.relative_to(ROOT)
                )

    z.write(SOURCE, SOURCE.name)

with zipfile.ZipFile(ARCHIVE) as z:

    require(
        z.testzip() is None,
        "Private archive integrity failed."
    )

for path in [
    ARCHIVE,
    SOURCE,
    LOCKED_PAIRS,
    LOCKED_NPZ,
    PROTOCOL_FILE,
    PRIVATE / "neutral_rewrite_reviewed_original.csv",
    PRIVATE / "neutral_reconstruction_audit.csv"
]:

    upload(path)

# Public GitHub backup: aggregate evidence only.

REPO = WORK / "sentiment_stage24_github"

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

        message = (
            result.stdout + result.stderr
        ).replace(
            TOKEN, "[REDACTED]"
        ).replace(
            AUTH, "[REDACTED]"
        )

        raise RuntimeError(message[:1500])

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

BACKUP = REPO / "research_stage24"

BACKUP.mkdir(exist_ok=True)

for folder in [TABLES, FIGURES, AUDIT]:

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
    "add", "research_stage24",
    cwd=REPO
)

if git(
    "status",
    "--porcelain",
    "--",
    "research_stage24",
    cwd=REPO
):

    git(
        "commit",
        "-m",
        "Stage 24: lock human-reviewed BICL supervision "
        "and experimental protocol",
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
    "manual_saving_required": False,
    "google_drive_used": False,
    "runtime_minutes": (time.time()-START)/60
})

FINAL_SUMMARY = AUDIT / "stage24_final_summary.json"

save_json(FINAL_SUMMARY, SUMMARY)

upload(FINAL_SUMMARY)

MANIFEST = AUDIT / "stage24_remote_manifest.json"

save_json(MANIFEST, REMOTE_RECORDS)

upload(MANIFEST)

# ================================================================
# FINAL RESEARCH REPORT
# ================================================================

section("FINAL STAGE 24 RESEARCH REPORT")

print("\nREWRITE SCREENING")
print(SCREEN.to_string(index=False))

print("\nFINAL CLASS DISTRIBUTION")
print(CLASS_COUNTS.to_string(index=False))

print("\nFINAL INTERVENTIONS")
print(INTERVENTIONS.to_string(index=False))

print("\nFINAL TRANSITIONS")
print(
    TRANSITIONS[
        TRANSITIONS.pairs > 0
    ].to_string(index=False)
)

print("\nPILOT REQUIREMENTS")
print(GATES.to_string(index=False))

print("\nFINAL SUMMARY")
print(json.dumps(SUMMARY, indent=2))

print("\nDecision:", SUMMARY["decision"])
print("Final public commit:", LOCAL)
print("Private release:", RELEASE["html_url"])
print("Private assets verified:", len(REMOTE_RECORDS))
print("GitHub figures:", IMAGE_INVENTORY)
print("GitHub synchronized: True")
print("New GPU training: NO")
print("Google Drive used: NO")

if PILOT_READY:

    section("STAGE 24 COMPLETE — READY FOR GPU PILOT")

else:

    section("STAGE 24 COMPLETE — QUANTITY GATE NOT MET")