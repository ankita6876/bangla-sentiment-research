# ================================================================
# STAGE 22B — HUMAN ANNOTATION AUDIT AND VERIFIED SUPERVISION
# STEPS 335–344
# CPU ONLY | AUTOMATIC GITHUB BACKUP
# ================================================================

import os
import io
import re
import json
import time
import base64
import hashlib
import zipfile
import shutil
import getpass
import subprocess
import unicodedata

from pathlib import Path

import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import confusion_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

START = time.time()
SEED = 42

WORK = Path("/kaggle/working")
INPUT = Path("/kaggle/input")

ROOT = WORK / "sentiment_research_stage22b"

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
    "4383c7008edcf6ff1bdd82939cc450f4178af862"
)

OLD_TAG = "stage20-21-bicl-counterfactual-v1"
NEW_TAG = "stage22b-bicl-human-audit-v1"

LABELS = ["Negative", "Neutral", "Positive"]
ALL_LABELS = LABELS + ["Ambiguous"]

LABEL_MAP = {
    label: i for i, label in enumerate(LABELS)
}

TYPES = [
    "polarity_reversal",
    "evidence_removal",
    "sentiment_preservation"
]

DISPLAY = {
    "polarity_reversal": "Polarity reversal",
    "evidence_removal": "Evidence removal",
    "sentiment_preservation": "Sentiment preservation"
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
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()

def text_hash(text):
    return hashlib.sha256(
        str(text).encode("utf-8")
    ).hexdigest()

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

def save_json(path, obj):
    path.write_text(
        json.dumps(
            obj,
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
# STEP 335 — AUTHENTICATION AND ARTIFACT RECOVERY
# ================================================================

section("STEP 335 — VERIFIED ARTIFACT RECOVERY")

TOKEN = getpass.getpass(
    "Enter your working GitHub token: "
).strip()

require(bool(TOKEN), "Empty token.")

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
    "Artifact vault must be private."
)

api(
    "GET",
    f"{PUBAPI}/commits/{PREVIOUS_COMMIT}"
)

def paginate(url):
    output = []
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

        output.extend(batch)

        if len(batch) < 100:
            break

        page += 1

    return output

def assets(tag):
    release = api(
        "GET",
        f"{PRIVAPI}/releases/tags/{tag}"
    ).json()

    return paginate(
        f"{PRIVAPI}/releases/"
        f"{release['id']}/assets"
    )

def recover(tag, prefix, suffix):

    matches = [
        a for a in assets(tag)
        if a["name"].startswith(prefix)
        and a["name"].endswith(suffix)
    ]

    require(
        len(matches) == 1,
        f"Missing or ambiguous asset: {prefix}"
    )

    asset = matches[0]

    path = REC / asset["name"]

    expected = asset.get("digest", "")

    require(
        expected.startswith("sha256:"),
        "Remote digest unavailable."
    )

    expected = expected.split(":", 1)[1]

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
            for chunk in response.iter_content(1048576):
                if chunk:
                    f.write(chunk)

    require(
        sha(path) == expected,
        "Recovered artifact hash mismatch."
    )

    require(
        path.stat().st_size == asset["size"],
        "Recovered artifact size mismatch."
    )

    print("Recovered and verified:", path.name)

    return path

BLIND_PATH = recover(
    OLD_TAG, "reviewer_1_blinded_", ".csv"
)

KEY_PATH = recover(
    OLD_TAG, "annotation_answer_key_", ".csv"
)

POOL_PATH = recover(
    OLD_TAG, "unverified_candidate_pool_", ".csv"
)

BASE_PACKAGE = recover(
    "stage6b-locked-baselines-v1",
    "stage6b_reproducibility_package",
    ".zip"
)

BLIND = pd.read_csv(BLIND_PATH)
KEY = pd.read_csv(KEY_PATH)
POOL = pd.read_csv(POOL_PATH)

require(len(BLIND) == 329, "Blinded count mismatch.")
require(len(KEY) == 329, "Answer key count mismatch.")
require(len(POOL) == 1816, "Candidate pool mismatch.")

# ================================================================
# STEP 336 — COMPLETED ANNOTATION RECOVERY
# ================================================================

section("STEP 336 — COMPLETED HUMAN ANNOTATIONS")

paths = [
    p for p in INPUT.rglob("*.csv")
    if p.name.lower().startswith(
        "reviewer_1_completed"
    )
]

require(
    bool(paths),
    "Attach reviewer_1_completed(1).csv "
    "as a private Kaggle dataset."
)

unique_hashes = {
    sha(p) for p in paths
}

require(
    len(unique_hashes) == 1,
    "Multiple different completed CSV files found."
)

ANNOTATION_PATH = paths[0]

ANN = pd.read_csv(
    ANNOTATION_PATH,
    encoding="utf-8-sig"
)

REQUIRED_COLUMNS = [
    "review_id",
    "source_text",
    "candidate_text",
    "source_sentiment",
    "candidate_sentiment",
    "grammaticality_1_to_5",
    "context_preserved_yes_no",
    "sentiment_ambiguous_yes_no",
    "comments"
]

require(
    set(REQUIRED_COLUMNS).issubset(ANN.columns),
    "Required annotation columns missing."
)

require(
    len(ANN) == 329,
    "Completed annotation count mismatch."
)

require(
    ANN.review_id.is_unique,
    "Duplicate review IDs."
)

require(
    set(ANN.review_id) == set(BLIND.review_id),
    "Review ID mismatch."
)

for column in [
    "source_sentiment",
    "candidate_sentiment"
]:
    ANN[column] = (
        ANN[column].astype(str)
        .str.strip().str.title()
    )

    require(
        ANN[column].isin(ALL_LABELS).all(),
        f"Invalid sentiment labels: {column}"
    )

for column in [
    "context_preserved_yes_no",
    "sentiment_ambiguous_yes_no"
]:
    ANN[column] = (
        ANN[column].astype(str)
        .str.strip().str.title()
    )

    require(
        ANN[column].isin(["Yes", "No"]).all(),
        f"Invalid annotation values: {column}"
    )

ANN["grammaticality_1_to_5"] = pd.to_numeric(
    ANN.grammaticality_1_to_5,
    errors="raise"
)

require(
    ANN.grammaticality_1_to_5.isin(
        [1, 2, 3, 4, 5]
    ).all(),
    "Invalid grammaticality scores."
)

ANN = ANN.sort_values(
    "review_id"
).reset_index(drop=True)

BLIND = BLIND.sort_values(
    "review_id"
).reset_index(drop=True)

for column in [
    "source_text",
    "candidate_text"
]:
    require(
        np.array_equal(
            ANN[column].astype(str).to_numpy(),
            BLIND[column].astype(str).to_numpy()
        ),
        f"Original blinded text modified: {column}"
    )

shutil.copy2(
    ANNOTATION_PATH,
    PRIVATE / "reviewer_1_completed_original.csv"
)

print("Completed annotations:", len(ANN))
print("Review ID integrity: PASS")
print("Original sentence integrity: PASS")
print("Modified sentence integrity: PASS")
print("Annotation field validation: PASS")
print("Independent reviewers: 1")

# ================================================================
# STEP 337 — ANSWER KEY ALIGNMENT
# ================================================================

section("STEP 337 — INTENDED LABEL AGREEMENT")

require(KEY.review_id.is_unique, "Duplicate answer key.")
require(POOL.candidate_id.is_unique, "Duplicate candidates.")

D = ANN.merge(
    KEY,
    on="review_id",
    validate="one_to_one"
)

POOL_FIELDS = [
    "candidate_id",
    "source_group_id",
    "candidate_text_hash",
    "lexical_similarity"
]

D = D.merge(
    POOL[POOL_FIELDS],
    on="candidate_id",
    validate="one_to_one"
)

require(len(D) == 329, "Annotation alignment failed.")

require(
    np.array_equal(
        D.source_text.map(normalize).map(text_hash),
        D.source_id
    ),
    "Source text hash mismatch."
)

require(
    np.array_equal(
        D.candidate_text.map(normalize).map(text_hash),
        D.candidate_text_hash
    ),
    "Candidate text hash mismatch."
)

D["intended_source"] = D.source_label.map(
    dict(enumerate(LABELS))
)

D["intended_target"] = D.provisional_label.map(
    dict(enumerate(LABELS))
)

require(
    D.intended_source.notna().all()
    and D.intended_target.notna().all(),
    "Invalid answer key labels."
)

D["source_agreement"] = (
    D.source_sentiment == D.intended_source
)

D["target_agreement"] = (
    D.candidate_sentiment == D.intended_target
)

D["grammar_pass"] = (
    D.grammaticality_1_to_5 >= 4
)

D["context_pass"] = (
    D.context_preserved_yes_no == "Yes"
)

D["clarity_pass"] = (
    (D.sentiment_ambiguous_yes_no == "No")
    & D.candidate_sentiment.isin(LABELS)
)

D["preliminary_quality_pass"] = (
    D.grammar_pass
    & D.context_pass
    & D.clarity_pass
)

D["strict_human_pass"] = (
    D.preliminary_quality_pass
    & D.source_agreement
    & D.target_agreement
)

D["reviewer_count"] = 1

D["independently_confirmed"] = False

D["failure_reasons"] = D.apply(
    lambda row: "|".join([
        name for name, failed in [
            ("source_label_disagreement",
             not row.source_agreement),
            ("target_label_disagreement",
             not row.target_agreement),
            ("grammaticality",
             not row.grammar_pass),
            ("context_change",
             not row.context_pass),
            ("ambiguous_sentiment",
             not row.clarity_pass)
        ]
        if failed
    ]),
    axis=1
)

D.to_csv(
    PRIVATE / "aligned_human_annotation_audit.csv",
    index=False
)

print("Source agreement:", int(D.source_agreement.sum()))
print("Target agreement:", int(D.target_agreement.sum()))
print(
    "Preliminary quality pass:",
    int(D.preliminary_quality_pass.sum())
)
print(
    "Strict single-reviewer pass:",
    int(D.strict_human_pass.sum())
)

# ================================================================
# STEP 338 — INTERVENTION-SPECIFIC QUALITY
# ================================================================

section("STEP 338 — INTERVENTION QUALITY ANALYSIS")

def wilson(k, n, z=1.95996398454):

    if n == 0:
        return np.nan, np.nan

    p = k / n
    denominator = 1 + z*z/n

    center = (
        p + z*z/(2*n)
    ) / denominator

    margin = (
        z * np.sqrt(
            p*(1-p)/n + z*z/(4*n*n)
        ) / denominator
    )

    return (
        max(0, center-margin),
        min(1, center+margin)
    )

QUALITY = []

for intervention in TYPES:

    sub = D[D.intervention == intervention]

    n = len(sub)
    k = int(sub.strict_human_pass.sum())

    lo, hi = wilson(k, n)

    QUALITY.append({
        "intervention": intervention,
        "reviewed": n,
        "source_agreement": int(
            sub.source_agreement.sum()
        ),
        "target_agreement": int(
            sub.target_agreement.sum()
        ),
        "grammar_pass": int(
            sub.grammar_pass.sum()
        ),
        "context_pass": int(
            sub.context_pass.sum()
        ),
        "clarity_pass": int(
            sub.clarity_pass.sum()
        ),
        "preliminary_pass": int(
            sub.preliminary_quality_pass.sum()
        ),
        "strict_pass": k,
        "strict_pass_rate": k / max(n, 1),
        "wilson_lower": lo,
        "wilson_upper": hi,
        "mean_grammar": (
            sub.grammaticality_1_to_5.mean()
        )
    })

QUALITY = table(
    "22_01_intervention_quality",
    QUALITY
)

STRATA = []

for (intervention, source), sub in D.groupby(
    ["intervention", "intended_source"]
):

    n = len(sub)
    k = int(sub.strict_human_pass.sum())

    lo, hi = wilson(k, n)

    STRATA.append({
        "intervention": intervention,
        "source_class": source,
        "reviewed": n,
        "strict_pass": k,
        "strict_pass_rate": k / n,
        "wilson_lower": lo,
        "wilson_upper": hi
    })

STRATA = table(
    "22_02_transition_quality",
    STRATA
)

FAILURES = table(
    "22_03_quality_failures",
    [
        {
            "criterion": name,
            "failed": int((~D[column]).sum())
        }
        for name, column in [
            ("Source label agreement", "source_agreement"),
            ("Target label agreement", "target_agreement"),
            ("Grammar", "grammar_pass"),
            ("Context preservation", "context_pass"),
            ("Sentiment clarity", "clarity_pass")
        ]
    ]
)

MATRIX = confusion_matrix(
    D.intended_target,
    D.candidate_sentiment,
    labels=ALL_LABELS
)

table(
    "22_04_intended_human_confusion",
    pd.DataFrame(
        MATRIX,
        index=ALL_LABELS,
        columns=ALL_LABELS
    ).rename_axis(
        "intended_label"
    ).reset_index()
)

print(QUALITY.to_string(index=False))
print(STRATA.to_string(index=False))

# ================================================================
# STEP 339 — TRAINING MEMBERSHIP AND NEAR-DUPLICATE AUDIT
# ================================================================

section("STEP 339 — MEMBERSHIP AND DUPLICATE AUDIT")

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

TRAIN_IDS = set(
    PARTITIONS["train"].sample_id
)

HELDOUT_IDS = (
    set(PARTITIONS["val"].sample_id)
    | set(PARTITIONS["test"].sample_id)
)

require(
    set(D.source_id).issubset(TRAIN_IDS),
    "Nontraining source detected."
)

require(
    not (
        set(D.candidate_text_hash)
        & HELDOUT_IDS
    ),
    "Held-out exact duplicate detected."
)

RAW_SHA = (
    "4580950af06bbfbe5bd79e20957b63a2e"
    "d122af2a6a3e685b10576d3f70241c5"
)

raw_paths = [
    p for p in INPUT.rglob("BECS Dataset.csv")
    if sha(p) == RAW_SHA
]

require(
    bool(raw_paths),
    "Attach the original BECS dataset."
)

RAW = pd.read_csv(raw_paths[0])

def recover_texts(split):

    member = PARTITIONS[split]

    texts = RAW.iloc[
        member.raw_row_id.to_numpy(dtype=int)
    ].Bangla.map(normalize).reset_index(drop=True)

    require(
        np.array_equal(
            texts.map(text_hash),
            member.sample_id.to_numpy()
        ),
        f"{split} membership mismatch."
    )

    return texts

TRAIN_TEXT = recover_texts("train")

# Held-out texts are used only for duplicate exclusion.
# No held-out labels or model predictions are used.

HELDOUT_TEXT = pd.concat(
    [
        recover_texts("val"),
        recover_texts("test")
    ],
    ignore_index=True
)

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

C = VECTORIZER.transform(
    D.candidate_text.map(normalize).tolist()
)

NN = NearestNeighbors(
    n_neighbors=1,
    metric="cosine",
    algorithm="brute",
    n_jobs=-1
).fit(H)

distance, _ = NN.kneighbors(C)

D["heldout_max_similarity"] = (
    1 - distance[:, 0]
)

D["near_duplicate_pass"] = (
    D.heldout_max_similarity < 0.90
)

D["nonzero_feature_pass"] = (
    np.asarray(C.getnnz(axis=1)) > 0
)

D["verified_for_pilot"] = (
    D.strict_human_pass
    & D.near_duplicate_pass
    & D.nonzero_feature_pass
)

D.to_csv(
    PRIVATE / "aligned_human_annotation_audit.csv",
    index=False
)

print("Training membership: PASS")
print("Held-out exact matches: 0")
print(
    "Held-out near-duplicate exclusions:",
    int((~D.near_duplicate_pass).sum())
)
print(
    "Zero-feature exclusions:",
    int((~D.nonzero_feature_pass).sum())
)
print(
    "Eligible single-reviewer pilot pairs:",
    int(D.verified_for_pilot.sum())
)

del RAW, H, C, HELDOUT_TEXT

# ================================================================
# STEP 340 — VERIFIED TRAINING PAIR CONSTRUCTION
# ================================================================

section("STEP 340 — VERIFIED PILOT SUPERVISION")

VERIFIED = D[
    D.verified_for_pilot
].copy().reset_index(drop=True)

VERIFIED["human_source_label"] = (
    VERIFIED.source_sentiment.map(LABEL_MAP)
)

VERIFIED["human_target_label"] = (
    VERIFIED.candidate_sentiment.map(LABEL_MAP)
)

# Provisional quality weight.
# This is not a calibrated probability of correctness.

VERIFIED["quality_weight"] = (
    VERIFIED.grammaticality_1_to_5 / 5.0
)

VERIFIED["annotation_status"] = (
    "single_human_review"
)

VERIFIED.to_csv(
    PRIVATE / "bicl_verified_pilot_pairs.csv",
    index=False
)

# Human-approved but unintended transitions are preserved
# separately. They are not silently relabeled or included
# in the strict intervention pool.

UNINTENDED = D[
    D.preliminary_quality_pass
    & D.source_agreement
    & ~D.target_agreement
    & D.near_duplicate_pass
    & D.nonzero_feature_pass
].copy()

UNINTENDED.to_csv(
    PRIVATE / "human_valid_unintended_transitions.csv",
    index=False
)

# Preserve every rejected sample for failure analysis.

D[
    ~D.verified_for_pilot
].to_csv(
    PRIVATE / "rejected_or_unverified_pairs.csv",
    index=False
)

TRANSITIONS = []

for intervention in TYPES:

    for source in LABELS:

        for target in LABELS:

            count = int((
                (VERIFIED.intervention == intervention)
                & (VERIFIED.source_sentiment == source)
                & (VERIFIED.candidate_sentiment == target)
            ).sum())

            TRANSITIONS.append({
                "intervention": intervention,
                "source": source,
                "target": target,
                "verified_pairs": count
            })

TRANSITIONS = table(
    "22_05_verified_transitions",
    TRANSITIONS
)

CLASS_COUNTS = table(
    "22_06_verified_class_distribution",
    [
        {
            "class": label,
            "verified_pairs": int(
                (
                    VERIFIED.candidate_sentiment
                    == label
                ).sum()
            )
        }
        for label in LABELS
    ]
)

print(CLASS_COUNTS.to_string(index=False))

print(
    "Valid but unintended transitions:",
    len(UNINTENDED)
)

# ================================================================
# STEP 341 — BALANCING AND NEUTRAL REWRITE QUEUE
# ================================================================

section("STEP 341 — BALANCED SUPERVISION")

# Retain all valid pairs.
# Use bounded weights instead of discarding most
# examples to match the smallest class.

if len(VERIFIED):

    counts = VERIFIED.candidate_sentiment.value_counts()

    reference = float(counts.mean())

    VERIFIED["class_balance_weight"] = (
        VERIFIED.candidate_sentiment.map(
            lambda label: np.clip(
                reference / counts[label],
                0.5,
                3.0
            )
        )
    )

    VERIFIED["combined_weight"] = (
        VERIFIED.quality_weight
        * VERIFIED.class_balance_weight
    )

    VERIFIED["combined_weight"] /= (
        VERIFIED.combined_weight.mean()
    )

else:

    VERIFIED["class_balance_weight"] = (
        pd.Series(dtype=float)
    )

    VERIFIED["combined_weight"] = (
        pd.Series(dtype=float)
    )

VERIFIED.to_csv(
    PRIVATE / "bicl_verified_weighted_pairs.csv",
    index=False
)

# Identify failed evidence-removal candidates
# that can potentially be rewritten into complete,
# meaningful neutral sentences.

REWRITE = D[
    (D.intervention == "evidence_removal")
    & D.source_agreement
    & ~D.verified_for_pilot
].copy()

REWRITE = REWRITE[
    [
        "review_id",
        "source_text",
        "candidate_text",
        "comments"
    ]
].rename(columns={
    "candidate_text": "failed_candidate"
})

REWRITE["rewritten_neutral_sentence"] = ""
REWRITE["rewrite_possible_yes_no"] = ""

REWRITE.to_csv(
    PRIVATE / "neutral_rewrite_queue.csv",
    index=False,
    encoding="utf-8-sig"
)

NEUTRAL_COUNT = int(
    (
        VERIFIED.candidate_sentiment == "Neutral"
    ).sum()
)

REVERSAL_COUNT = int(
    (
        VERIFIED.intervention == "polarity_reversal"
    ).sum()
)

PRESERVATION_COUNT = int(
    (
        VERIFIED.intervention == "sentiment_preservation"
    ).sum()
)

print("Verified pilot pairs:", len(VERIFIED))
print("Verified neutral targets:", NEUTRAL_COUNT)
print("Verified polarity reversals:", REVERSAL_COUNT)
print("Verified preservation pairs:", PRESERVATION_COUNT)
print("Potential neutral rewrite sources:", len(REWRITE))

# ================================================================
# STEP 342 — BICL OBJECTIVE AND PILOT PROTOCOL
# ================================================================

section("STEP 342 — PROVISIONAL BICL LEARNING OBJECTIVE")

PROTOCOL = {
    "method": (
        "Boundary Intervention and Consistency Learning"
    ),
    "working_name": "BICL-Net",
    "backbone": "csebuetnlp/banglabert",
    "annotation_policy": "single_human_review",
    "novelty_verified": False,
    "independent_second_review": False,
    "verified_pairs": len(VERIFIED),
    "neutral_targets": NEUTRAL_COUNT,
    "loss": {
        "original_classification": (
            "CrossEntropy(logits_original, y_original)"
        ),
        "counterfactual_classification": (
            "WeightedCrossEntropy("
            "logits_counterfactual, y_counterfactual)"
        ),
        "boundary_intervention": (
            "Weighted mean of two directional "
            "margin-ranking hinge losses "
            "for verified label-changing pairs"
        ),
        "consistency": (
            "Weighted Jensen-Shannon divergence "
            "for verified label-preserving pairs"
        ),
        "total": (
            "L_original + alpha*L_counterfactual "
            "+ lambda_b*L_boundary "
            "+ lambda_c*L_consistency"
        ),
        "alpha": 1.0,
        "lambda_b": 0.2,
        "lambda_c": 0.1,
        "margin": 0.5,
        "status": "provisional_not_optimized"
    },
    "experiments": {
        "E1": "Standard BanglaBERT",
        "E2": "Conventional augmentation",
        "E3": "Verified counterfactual CE",
        "E4": "Counterfactual CE plus boundary",
        "E5": "Counterfactual CE plus consistency",
        "E6": "Full BICL"
    },
    "controls": {
        "same_backbone": True,
        "matched_optimizer_updates": True,
        "same_verified_pairs_E3_to_E6": True,
        "same_pair_weights_E3_to_E6": True,
        "external_label_selection": False
    },
    "pilot_minimum_pairs": 100,
    "pilot_minimum_neutral_targets": 30,
    "pilot_minimum_reversals": 30,
    "pilot_minimum_preservation": 30,
    "screening_seed": 42,
    "confirmation_seeds": [123, 2026],
    "screening_target_gain": 0.01,
    "new_training": False
}

PILOT_READY = (
    len(VERIFIED) >= 100
    and NEUTRAL_COUNT >= 30
    and REVERSAL_COUNT >= 30
    and PRESERVATION_COUNT >= 30
)

PROTOCOL["pilot_quantity_gate_pass"] = (
    bool(PILOT_READY)
)

save_json(
    AUDIT / "bicl_pilot_protocol.json",
    PROTOCOL
)

print(json.dumps(PROTOCOL, indent=2))

# ================================================================
# STEP 343 — PUBLICATION FIGURES
# ================================================================

section("STEP 343 — PUBLICATION FIGURES")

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
            "name": name,
            "format": fmt,
            "path": str(path.relative_to(ROOT)),
            "sha256": sha(path),
            "caption": caption
        })

    plt.show()
    plt.close(fig)

# Figure 1 — Annotation quality funnel

fig, ax = plt.subplots(figsize=(8, 4.5))

names = [
    "Reviewed",
    "Preliminary\nquality",
    "Strict label\nagreement",
    "Pilot eligible"
]

values = [
    len(D),
    int(D.preliminary_quality_pass.sum()),
    int(D.strict_human_pass.sum()),
    len(VERIFIED)
]

bars = ax.bar(names, values)
ax.bar_label(bars)
ax.set_ylabel("Sentence pairs")

figure(
    fig,
    "22_01_annotation_funnel",
    "Human annotation and duplicate-screening funnel."
)

# Figure 2 — Intervention success

fig, ax = plt.subplots(figsize=(7.5, 4.5))

x = np.arange(len(TYPES))

rates = QUALITY.strict_pass_rate.to_numpy()

lower = rates - QUALITY.wilson_lower.to_numpy()
upper = QUALITY.wilson_upper.to_numpy() - rates

ax.bar(
    x,
    rates,
    yerr=np.vstack([lower, upper]),
    capsize=4
)

ax.set_xticks(
    x,
    [DISPLAY[t] for t in TYPES],
    rotation=15,
    ha="right"
)

ax.set_ylim(0, 1.08)
ax.set_ylabel("Strict single-reviewer pass rate")

figure(
    fig,
    "22_02_intervention_success",
    "Strict intervention success rates with descriptive "
    "Wilson intervals; repeated source sentences may "
    "violate independent-binomial assumptions."
)

# Figure 3 — Failure criteria

fig, ax = plt.subplots(figsize=(7, 4.5))

sub = FAILURES.sort_values("failed")

ax.barh(sub.criterion, sub.failed)
ax.set_xlabel("Failed annotations")

figure(
    fig,
    "22_03_failure_criteria",
    "Nonexclusive human annotation failure criteria."
)

# Figure 4 — Grammar distribution

fig, ax = plt.subplots(figsize=(6, 4))

grammar_counts = (
    D.grammaticality_1_to_5.value_counts()
    .reindex(range(1, 6), fill_value=0)
)

ax.bar(range(1, 6), grammar_counts)
ax.set_xticks(range(1, 6))
ax.set_xlabel("Grammaticality rating")
ax.set_ylabel("Sentence pairs")

figure(
    fig,
    "22_04_grammar_distribution",
    "Distribution of human grammaticality ratings."
)

# Figure 5 — Intended versus observed labels

fig, ax = plt.subplots(figsize=(6.5, 5))

matrix = MATRIX[:3, :]

im = ax.imshow(matrix, cmap="Blues")

for i in range(matrix.shape[0]):
    for j in range(matrix.shape[1]):

        ax.text(
            j, i, str(matrix[i, j]),
            ha="center", va="center",
            color=(
                "white"
                if matrix[i, j] > matrix.max()/2
                else "black"
            )
        )

ax.set_xticks(
    range(4),
    ALL_LABELS,
    rotation=20
)

ax.set_yticks(range(3), LABELS)

ax.set_xlabel("Human-assigned sentiment")
ax.set_ylabel("Intended sentiment")

fig.colorbar(im, ax=ax)

figure(
    fig,
    "22_05_intended_human_confusion",
    "Agreement between intended counterfactual labels "
    "and single-reviewer sentiment judgments."
)

# Figure 6 — Verified class distribution

fig, ax = plt.subplots(figsize=(6, 4))

bars = ax.bar(
    CLASS_COUNTS["class"],
    CLASS_COUNTS.verified_pairs
)

ax.bar_label(bars)
ax.set_ylabel("Verified pilot pairs")

figure(
    fig,
    "22_06_verified_classes",
    "Target sentiment distribution of eligible "
    "single-reviewer pilot pairs."
)

# Figure 7 — Held-out similarity

fig, ax = plt.subplots(figsize=(6.5, 4))

ax.hist(
    D.heldout_max_similarity,
    bins=np.linspace(0, 1, 21)
)

ax.axvline(
    .90,
    linestyle="--",
    label="Exclusion threshold"
)

ax.set_xlabel("Maximum held-out lexical similarity")
ax.set_ylabel("Reviewed candidates")
ax.legend(frameon=False)

figure(
    fig,
    "22_07_duplicate_audit",
    "Maximum character TF-IDF similarity to held-out "
    "texts, used solely for contamination exclusion."
)

# Figure 8 — Evidence removal outcomes

fig, ax = plt.subplots(figsize=(6.5, 4))

removal = D[
    D.intervention == "evidence_removal"
]

counts = (
    removal.candidate_sentiment.value_counts()
    .reindex(ALL_LABELS, fill_value=0)
)

bars = ax.bar(ALL_LABELS, counts)
ax.bar_label(bars)
ax.set_ylabel("Evidence-removal candidates")

figure(
    fig,
    "22_08_evidence_removal_outcomes",
    "Human-assigned sentiment following lexical "
    "evidence removal."
)

# Figure 9 — Verified transition matrix

fig, ax = plt.subplots(figsize=(5.5, 4.5))

matrix = confusion_matrix(
    VERIFIED.source_sentiment,
    VERIFIED.candidate_sentiment,
    labels=LABELS
)

im = ax.imshow(matrix, cmap="Blues")

for i in range(3):
    for j in range(3):

        ax.text(
            j, i, str(matrix[i, j]),
            ha="center", va="center"
        )

ax.set_xticks(range(3), LABELS)
ax.set_yticks(range(3), LABELS)
ax.set_xlabel("Verified target")
ax.set_ylabel("Verified source")

fig.colorbar(im, ax=ax)

figure(
    fig,
    "22_09_verified_transition_matrix",
    "Sentiment transitions in the eligible pilot pool."
)

# Figure 10 — Training pair weights

fig, ax = plt.subplots(figsize=(6.5, 4))

if len(VERIFIED):

    ax.hist(
        VERIFIED.combined_weight,
        bins=15
    )

ax.set_xlabel("Provisional normalized pair weight")
ax.set_ylabel("Verified pairs")

figure(
    fig,
    "22_10_pair_weights",
    "Provisional bounded class-balancing and "
    "grammaticality weights."
)

table(
    "22_07_figure_manifest",
    FIGURE_RECORDS
)

# ================================================================
# STEP 344 — PERMANENT GITHUB BACKUP
# ================================================================

section("STEP 344 — PERMANENT GITHUB BACKUP")

SUMMARY = {
    "stage": "22B",
    "reviewed": len(D),
    "reviewers": 1,
    "source_label_agreement": int(
        D.source_agreement.sum()
    ),
    "target_label_agreement": int(
        D.target_agreement.sum()
    ),
    "preliminary_quality_pass": int(
        D.preliminary_quality_pass.sum()
    ),
    "strict_human_pass": int(
        D.strict_human_pass.sum()
    ),
    "pilot_eligible_pairs": len(VERIFIED),
    "neutral_targets": NEUTRAL_COUNT,
    "polarity_reversals": REVERSAL_COUNT,
    "preservation_pairs": PRESERVATION_COUNT,
    "unintended_valid_transitions": len(UNINTENDED),
    "neutral_rewrite_candidates": len(REWRITE),
    "heldout_exact_overlap": 0,
    "heldout_near_duplicate_audit": True,
    "heldout_text_used_for_exclusion_only": True,
    "heldout_labels_used": False,
    "external_access": False,
    "new_training": False,
    "novelty_verified": False,
    "independent_annotation": False,
    "new_figures": len(FIGURE_RECORDS)//3,
    "new_figure_files": len(FIGURE_RECORDS),
    "pilot_quantity_gate_pass": bool(PILOT_READY),
    "decision": (
        "PILOT QUANTITY GATE PASSED — "
        "FINALIZE PROTOCOL BEFORE TRAINING"
        if PILOT_READY else
        "INSUFFICIENT VERIFIED INTERVENTION COVERAGE — "
        "TARGETED DATA REFINEMENT REQUIRED"
    )
}

save_json(
    AUDIT / "stage22b_summary.json",
    SUMMARY
)

history = get_ipython().user_ns.get("In", [])

source_candidates = [
    cell for cell in history
    if "STAGE 22B — HUMAN ANNOTATION AUDIT" in cell
    and "STEP 344" in cell
    and len(cell) > 10000
]

require(
    bool(source_candidates),
    "Executed source recovery failed."
)

SOURCE = ROOT / "stage22b_complete.py"

SOURCE.write_text(
    source_candidates[-1],
    encoding="utf-8"
)

require(
    TOKEN not in SOURCE.read_text(),
    "Token detected in source."
)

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
            "name": "BICL Human Annotation Audit",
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

ARCHIVE = WORK / "stage22b_private_archive.zip"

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
        "Private archive integrity failure."
    )

upload(ARCHIVE)
upload(SOURCE)

for filename in [
    "reviewer_1_completed_original.csv",
    "aligned_human_annotation_audit.csv",
    "bicl_verified_weighted_pairs.csv",
    "neutral_rewrite_queue.csv"
]:

    upload(PRIVATE / filename)

upload(
    AUDIT / "bicl_pilot_protocol.json"
)

# Public repository contains aggregate results only.

REPO = WORK / "sentiment_stage22b_github"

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

BACKUP = REPO / "research_stage22b"
BACKUP.mkdir(exist_ok=True)

for folder in [
    TABLES, FIGURES, AUDIT
]:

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
    "add",
    "research_stage22b",
    cwd=REPO
)

if git(
    "status",
    "--porcelain",
    "--",
    "research_stage22b",
    cwd=REPO
):

    git(
        "commit",
        "-m",
        "Stage 22B: human counterfactual audit "
        "and verified pilot supervision",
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

FINAL_SUMMARY = (
    AUDIT / "stage22b_final_summary.json"
)

save_json(FINAL_SUMMARY, SUMMARY)

upload(FINAL_SUMMARY)

MANIFEST = (
    AUDIT / "stage22b_remote_manifest.json"
)

save_json(MANIFEST, REMOTE_RECORDS)

upload(MANIFEST)

# ================================================================
# FINAL REPORT
# ================================================================

section("FINAL STAGE 22B RESEARCH REPORT")

print("\nINTERVENTION QUALITY")
print(QUALITY.to_string(index=False))

print("\nTRANSITION QUALITY")
print(STRATA.to_string(index=False))

print("\nVERIFIED CLASS DISTRIBUTION")
print(CLASS_COUNTS.to_string(index=False))

print("\nVERIFIED TRANSITIONS")

print(
    TRANSITIONS[
        TRANSITIONS.verified_pairs > 0
    ].to_string(index=False)
)

print("\nFINAL SUMMARY")
print(json.dumps(SUMMARY, indent=2))

print("\nDecision:", SUMMARY["decision"])
print("Final commit:", LOCAL)
print("Private release:", RELEASE["html_url"])
print("Private assets verified:", len(REMOTE_RECORDS))
print("GitHub figures:", IMAGE_INVENTORY)
print("GitHub synchronized: True")
print("New GPU training: NO")
print("Google Drive used: NO")

section("STAGE 22B COMPLETE")