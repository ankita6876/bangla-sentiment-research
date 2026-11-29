# =====================================================================
# STAGE 20–21 — BICL COUNTERFACTUAL DATA CONSTRUCTION
# STEPS 321–334
# CPU ONLY | TRAINING DATA ONLY | AUTOMATIC GITHUB BACKUP
# =====================================================================

import os
import re
import io
import gc
import json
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
from collections import Counter

import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer

START = time.time()
SEED = 42

random.seed(SEED)
np.random.seed(SEED)

WORK = Path("/kaggle/working")
INPUT = Path("/kaggle/input")

ROOT = WORK / "sentiment_research_stage20_21"

REC = ROOT / "recovered"
PRIVATE = ROOT / "private"
TABLES = ROOT / "tables"
AUDIT = ROOT / "audit"
FIGURES = ROOT / "figures"

for folder in [
    REC, PRIVATE, TABLES, AUDIT, FIGURES
]:
    folder.mkdir(parents=True, exist_ok=True)

for fmt in ["png", "pdf", "svg"]:
    (FIGURES / fmt).mkdir(exist_ok=True)

OWNER = "ankita6876"

PUBLIC_REPO = "bangla-sentiment-research"
PRIVATE_REPO = "bangla-sentiment-research-artifacts"

BRANCH = "research/reconstruction-20261127-080232"

MINIMUM_COMMIT = (
    "b4da35711078874a34ec26963094c7d43647ff33"
)

TAG = "stage20-21-bicl-counterfactual-v1"

RAW_SHA = (
    "4580950af06bbfbe5bd79e20957b63a2e"
    "d122af2a6a3e685b10576d3f70241c5"
)

LABELS = ["Negative", "Neutral", "Positive"]

LABEL_MAP = {
    label: i
    for i, label in enumerate(LABELS)
}

CONFIG = {
    "seed": SEED,
    "minimum_words": 3,
    "maximum_words": 60,
    "minimum_context_words": 2,
    "minimum_lexical_similarity": 0.35,
    "maximum_lexical_similarity": 0.995,
    "minimum_preservation_similarity": 0.45,
    "review_samples_per_intervention": 120,
    "human_verification_required": True,
    "automatic_training_authorization": False,
    "test_access": False,
    "external_access": False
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
            lambda: f.read(1024 * 1024), b""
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

    text = re.sub(
        r"\s+", " ", text
    )

    return text.strip().casefold()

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

save_json(
    AUDIT / "stage20_config.json",
    CONFIG
)

# =====================================================================
# STEP 321 — VERIFIED GITHUB CONNECTION
# =====================================================================

section("STEP 321 — VERIFIED GITHUB CONNECTION")

TOKEN = getpass.getpass(
    "Enter your working GitHub token: "
).strip()

require(
    bool(TOKEN),
    "GitHub token is empty."
)

SESSION = requests.Session()

SESSION.headers.update({
    "Authorization": f"Bearer {TOKEN}",
    "Accept": "application/vnd.github+json",
    "X-GitHub-Api-Version": "2022-11-28"
})

API = "https://api.github.com"

PUBAPI = (
    f"{API}/repos/{OWNER}/{PUBLIC_REPO}"
)

PRIVAPI = (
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

        message = response.text[:500].replace(
            TOKEN, "[REDACTED]"
        )

        raise RuntimeError(
            f"GitHub HTTP {response.status_code}: "
            + message
        )

    return response

api("GET", f"{API}/user")

require(
    api("GET", PRIVAPI).json()["private"],
    "Artifact repository must be private."
)

api(
    "GET",
    f"{PUBAPI}/commits/{MINIMUM_COMMIT}"
)

print("Authentication: PASS")
print("Private artifact vault: VERIFIED")
print("Previous research commit: VERIFIED")

# =====================================================================
# STEP 322 — RESEARCH REPOSITORY RECOVERY
# =====================================================================

section("STEP 322 — RESEARCH REPOSITORY RECOVERY")

REPO = WORK / "sentiment_stage20_github"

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

        raise RuntimeError(message[:2000])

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
        "Unexpected repository branch."
    )

    git(
        "pull",
        "--ff-only",
        cwd=REPO
    )

git(
    "merge-base",
    "--is-ancestor",
    MINIMUM_COMMIT,
    "HEAD",
    cwd=REPO
)

RECOVERED_HEAD = git(
    "rev-parse", "HEAD", cwd=REPO
)

print("Recovered HEAD:", RECOVERED_HEAD)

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

def release_assets(tag):

    release = api(
        "GET",
        f"{PRIVAPI}/releases/tags/{tag}"
    ).json()

    return paginate(
        f"{PRIVAPI}/releases/"
        f"{release['id']}/assets"
    )

def find_asset(tag, prefix, suffix):

    matches = [
        a for a in release_assets(tag)
        if a["name"].startswith(prefix)
        and a["name"].endswith(suffix)
    ]

    require(
        len(matches) == 1,
        f"Missing/ambiguous asset: {tag}/{prefix}"
    )

    return matches[0]

def download(asset):

    path = REC / asset["name"]

    digest = asset.get("digest", "")

    require(
        digest.startswith("sha256:"),
        "Remote SHA256 unavailable."
    )

    expected = digest.split(":", 1)[1]

    if (
        path.exists()
        and path.stat().st_size == asset["size"]
        and sha(path) == expected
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

    temp = path.with_suffix(
        path.suffix + ".part"
    )

    with open(temp, "wb") as f:

        for chunk in response.iter_content(
            1024 * 1024
        ):

            if chunk:
                f.write(chunk)

    require(
        temp.stat().st_size == asset["size"],
        "Asset size mismatch."
    )

    require(
        sha(temp) == expected,
        "Asset SHA256 mismatch."
    )

    temp.replace(path)

    print("Recovered:", path.name)

    return path

def zip_member(path, suffix):

    with zipfile.ZipFile(path) as z:

        matches = [
            name for name in z.namelist()
            if name.endswith(suffix)
        ]

        require(
            len(matches) == 1,
            f"Missing ZIP member: {suffix}"
        )

        return z.read(matches[0])

# =====================================================================
# STEP 323 — LOCKED TRAINING DATA RECOVERY
# =====================================================================

section("STEP 323 — LOCKED TRAINING DATA RECOVERY")

raw_candidates = list(
    INPUT.rglob("BECS Dataset.csv")
)

require(
    bool(raw_candidates),
    "Attach the original BECS Kaggle dataset."
)

raw_matches = [
    path for path in raw_candidates
    if sha(path) == RAW_SHA
]

require(
    bool(raw_matches),
    "Original BECS dataset SHA256 mismatch."
)

RAW_PATH = raw_matches[0]

RAW = pd.read_csv(RAW_PATH)

require(
    len(RAW) == 15584,
    "Unexpected raw dataset size."
)

PACKAGE = download(
    find_asset(
        "stage6b-locked-baselines-v1",
        "stage6b_reproducibility_package",
        ".zip"
    )
)

membership = pd.read_csv(
    io.BytesIO(
        zip_member(
            PACKAGE,
            "partitions/seed42_train.csv"
        )
    ),
    dtype={"sample_id": str}
).sort_values(
    "partition_order"
).reset_index(drop=True)

require(
    len(membership) == 9204,
    "Training membership mismatch."
)

TRAIN = RAW.iloc[
    membership.raw_row_id.to_numpy(dtype=int)
].copy().reset_index(drop=True)

TRAIN["text_norm"] = (
    TRAIN["Bangla"].map(normalize)
)

TRAIN["sample_id"] = (
    TRAIN.text_norm.map(text_hash)
)

TRAIN["Label"] = (
    TRAIN.Label.astype(str)
    .str.strip()
    .str.title()
)

require(
    np.array_equal(
        TRAIN.sample_id.to_numpy(dtype=str),
        membership.sample_id.to_numpy(dtype=str)
    ),
    "Training sample identity mismatch."
)

require(
    np.array_equal(
        TRAIN.Label.to_numpy(dtype=str),
        membership.Label.astype(str)
        .str.strip().str.title().to_numpy()
    ),
    "Training label mismatch."
)

TRAIN["group_id"] = (
    membership.group_id.astype(str)
)

TRAIN["label_id"] = (
    TRAIN.Label.map(LABEL_MAP)
)

TRAIN["word_count"] = (
    TRAIN.text_norm.str.split().str.len()
)

require(
    TRAIN.label_id.notna().all(),
    "Unknown training labels."
)

# Recover only held-out membership hashes.
# No held-out text or labels are used for generation.

HELDOUT_IDS = set()

for split in ["val", "test"]:

    heldout = pd.read_csv(
        io.BytesIO(
            zip_member(
                PACKAGE,
                f"partitions/seed42_{split}.csv"
            )
        ),
        usecols=["sample_id"],
        dtype={"sample_id": str}
    )

    HELDOUT_IDS.update(
        heldout.sample_id
    )

require(
    not (
        set(TRAIN.sample_id)
        & HELDOUT_IDS
    ),
    "Training/held-out identity overlap."
)

del RAW
gc.collect()

print("Training samples:", len(TRAIN))
print("Training membership: PASS")
print("Held-out text loaded: NO")
print("Held-out labels loaded: NO")

print(
    TRAIN.Label.value_counts().to_string()
)

# =====================================================================
# STEP 324 — SENTIMENT INTERVENTION LEXICON
# =====================================================================

section("STEP 324 — INTERVENTION LEXICON")

# Provisional manually authored lexicon.
# These pairs are hypotheses, not verified labels.
# Do not assume substitutions work in every context.

POLARITY_PAIRS = [
    ("ভালো", "খারাপ"),
    ("সুন্দর", "অসুন্দর"),
    ("চমৎকার", "জঘন্য"),
    ("অসাধারণ", "বাজে"),
    ("দারুণ", "বিরক্তিকর"),
    ("সন্তুষ্ট", "অসন্তুষ্ট"),
    ("সফল", "ব্যর্থ"),
    ("সুখী", "দুঃখী"),
    ("আনন্দিত", "হতাশ"),
    ("উপকারী", "ক্ষতিকর"),
    ("কার্যকর", "অকার্যকর"),
    ("সহজ", "কঠিন"),
    ("পরিষ্কার", "নোংরা"),
    ("নিরাপদ", "অনিরাপদ"),
    ("বিশ্বাসযোগ্য", "অবিশ্বাসযোগ্য"),
    ("সুবিধাজনক", "অসুবিধাজনক"),
    ("পছন্দ", "অপছন্দ"),
    ("প্রশংসনীয়", "নিন্দনীয়"),
    ("ইতিবাচক", "নেতিবাচক"),
    ("আশাবাদী", "নিরাশ"),
    ("সুস্বাদু", "বিস্বাদ"),
    ("আরামদায়ক", "অস্বস্তিকর"),
    ("গ্রহণযোগ্য", "অগ্রহণযোগ্য"),
    ("মনোরম", "অপ্রীতিকর")
]

PRESERVATION_PAIRS = [
    ("খুব", "অনেক"),
    ("অত্যন্ত", "ভীষণ"),
    ("সত্যিই", "আসলেই"),
    ("খুবই", "বেশ"),
    ("অবশ্যই", "নিশ্চয়ই"),
    ("সাধারণত", "সচরাচর")
]

NEGATION = {
    "না", "নয়", "নয়", "নেই",
    "নাই", "নাহ", "কখনোই", "নাকো"
}

CONTRAST = {
    "কিন্তু", "তবে", "যদিও",
    "অথচ", "তবুও", "বরং"
}

INTENSIFIERS = {
    "খুব", "অনেক", "অত্যন্ত",
    "ভীষণ", "খুবই", "বেশ",
    "সত্যিই", "আসলেই"
}

POLARITY = {}
REVERSE = {}

for positive, negative in POLARITY_PAIRS:

    positive = normalize(positive)
    negative = normalize(negative)

    POLARITY[positive] = 2
    POLARITY[negative] = 0

    REVERSE[positive] = negative
    REVERSE[negative] = positive

PRESERVE = {}

for first, second in PRESERVATION_PAIRS:

    PRESERVE[normalize(first)] = normalize(second)
    PRESERVE[normalize(second)] = normalize(first)

# Unicode-aware token cleanup without splitting
# Bengali combining marks.

PUNCTUATION = (
    "।॥,!?;:…\"'“”‘’()[]{}"
    "-—–"
)

def clean_token(token):

    return token.strip(PUNCTUATION)

def words(text):

    return [
        clean_token(token)
        for token in str(text).split()
    ]

LEXICON = {
    "polarity_pairs": POLARITY_PAIRS,
    "preservation_pairs": PRESERVATION_PAIRS,
    "negation": sorted(NEGATION),
    "contrast": sorted(CONTRAST),
    "intensifiers": sorted(INTENSIFIERS),
    "status": "provisional_unverified"
}

save_json(
    AUDIT / "intervention_lexicon.json",
    LEXICON
)

print("Polarity pairs:", len(POLARITY_PAIRS))
print("Preservation pairs:", len(PRESERVATION_PAIRS))

# =====================================================================
# STEP 325 — TRAINING-ONLY ELIGIBILITY AUDIT
# =====================================================================

section("STEP 325 — ELIGIBILITY AUDIT")

ELIGIBILITY = []
ELIGIBLE = []

for row in TRAIN.itertuples(index=False):

    tokens = words(row.text_norm)

    evidence = [
        (i, token, POLARITY[token])
        for i, token in enumerate(tokens)
        if token in POLARITY
    ]

    reasons = []

    if row.label_id not in [0, 2]:

        reasons.append("neutral_source")

    if not (
        CONFIG["minimum_words"]
        <= len(tokens)
        <= CONFIG["maximum_words"]
    ):

        reasons.append("length")

    if set(tokens) & NEGATION:

        reasons.append("explicit_negation")

    if set(tokens) & CONTRAST:

        reasons.append("contrast_clause")

    if len(evidence) != 1:

        reasons.append("not_single_evidence")

    elif evidence[0][2] != row.label_id:

        reasons.append("lexicon_label_disagreement")

    accepted = not reasons

    ELIGIBILITY.append({
        "sample_id": row.sample_id,
        "class": row.Label,
        "eligible": accepted,
        "reasons": "|".join(reasons)
    })

    if accepted:

        ELIGIBLE.append({
            "sample_id": row.sample_id,
            "group_id": row.group_id,
            "text": row.text_norm,
            "label": int(row.label_id),
            "evidence_index": evidence[0][0],
            "evidence": evidence[0][1]
        })

ELIGIBILITY_DF = pd.DataFrame(ELIGIBILITY)

ELIGIBILITY_DF.to_csv(
    PRIVATE / "training_eligibility.csv",
    index=False
)

ELIGIBILITY_SUMMARY = table(
    "20_01_eligibility_summary",
    ELIGIBILITY_DF.groupby("class").agg(
        samples=("eligible", "size"),
        eligible=("eligible", "sum")
    ).reset_index()
)

REASONS = Counter()

for reason_string in ELIGIBILITY_DF.reasons:

    REASONS.update(
        reason for reason in reason_string.split("|")
        if reason
    )

REASON_DF = table(
    "20_02_eligibility_exclusions",
    [
        {"reason": reason, "count": count}
        for reason, count in REASONS.most_common()
    ]
)

print(ELIGIBILITY_SUMMARY.to_string(index=False))
print(REASON_DF.to_string(index=False))
print("Eligible polar source samples:", len(ELIGIBLE))

# =====================================================================
# STEP 326 — CONTROLLED INTERVENTION GENERATION
# =====================================================================

section("STEP 326 — COUNTERFACTUAL GENERATION")

CANDIDATES = []

def add_candidate(
    source,
    modified,
    intervention,
    target,
    edit_description
):

    modified = normalize(modified)

    if not modified:
        return

    candidate_id = text_hash(
        source["sample_id"]
        + "|" + intervention
        + "|" + modified
    )

    CANDIDATES.append({
        "candidate_id": candidate_id,
        "source_id": source["sample_id"],
        "source_group_id": source["group_id"],
        "source_text": source["text"],
        "source_label": source["label"],
        "candidate_text": modified,
        "candidate_text_hash": text_hash(modified),
        "provisional_label": int(target),
        "intervention": intervention,
        "edit_description": edit_description,
        "human_verified": False
    })

def replace_token(token, old, new):

    if clean_token(token) != old:

        raise ValueError(
            "Replacement token mismatch."
        )

    return token.replace(old, new, 1)

for source in ELIGIBLE:

    tokens = source["text"].split()

    index = source["evidence_index"]
    evidence = source["evidence"]

    # A. Polarity reversal

    modified = tokens.copy()

    modified[index] = replace_token(
        modified[index],
        evidence,
        REVERSE[evidence]
    )

    add_candidate(
        source,
        " ".join(modified),
        "polarity_reversal",
        2 - source["label"],
        f"{evidence} -> {REVERSE[evidence]}"
    )

    # B. Evidence removal
    # A candidate is NOT automatically neutral.

    remove_indices = {index}

    if (
        index > 0
        and clean_token(tokens[index - 1])
        in INTENSIFIERS
    ):

        remove_indices.add(index - 1)

    modified = [
        token for i, token in enumerate(tokens)
        if i not in remove_indices
    ]

    add_candidate(
        source,
        " ".join(modified),
        "evidence_removal",
        1,
        "Remove evidence and adjacent intensifier"
    )

    # C. Sentiment preservation

    for i, token in enumerate(tokens):

        clean = clean_token(token)

        if clean not in PRESERVE:
            continue

        modified = tokens.copy()

        modified[i] = replace_token(
            token,
            clean,
            PRESERVE[clean]
        )

        add_candidate(
            source,
            " ".join(modified),
            "sentiment_preservation",
            source["label"],
            f"{clean} -> {PRESERVE[clean]}"
        )

        # Maximum one preservation edit per source.
        break

COLUMNS = [
    "candidate_id",
    "source_id",
    "source_group_id",
    "source_text",
    "source_label",
    "candidate_text",
    "candidate_text_hash",
    "provisional_label",
    "intervention",
    "edit_description",
    "human_verified"
]

CANDIDATE_DF = pd.DataFrame(
    CANDIDATES,
    columns=COLUMNS
)

CANDIDATE_DF.to_csv(
    PRIVATE / "all_generated_candidates.csv",
    index=False
)

print("Generated candidates:", len(CANDIDATE_DF))

print(
    CANDIDATE_DF.intervention
    .value_counts().to_string()
)

# =====================================================================
# STEP 327 — STRUCTURAL AND LEAKAGE SCREENING
# =====================================================================

section("STEP 327 — STRUCTURAL QUALITY SCREENING")

TRAIN_IDS = set(TRAIN.sample_id)

SCREENED = []

for row in CANDIDATE_DF.to_dict("records"):

    reasons = []

    source_tokens = words(
        row["source_text"]
    )

    candidate_tokens = words(
        row["candidate_text"]
    )

    candidate_id = row[
        "candidate_text_hash"
    ]

    if candidate_id == row["source_id"]:

        reasons.append("unchanged")

    if candidate_id in TRAIN_IDS:

        reasons.append("existing_training_text")

    if candidate_id in HELDOUT_IDS:

        reasons.append("heldout_exact_match")

    if (
        len(candidate_tokens)
        < CONFIG["minimum_words"]
    ):

        reasons.append("too_short")

    if (
        len(candidate_tokens)
        > CONFIG["maximum_words"]
    ):

        reasons.append("too_long")

    if set(candidate_tokens) & NEGATION:

        reasons.append("negation_present")

    if set(candidate_tokens) & CONTRAST:

        reasons.append("contrast_present")

    source_context = Counter(
        token for token in source_tokens
        if token not in POLARITY
        and token not in INTENSIFIERS
        and token not in PRESERVE
    )

    candidate_context = Counter(
        token for token in candidate_tokens
        if token not in POLARITY
        and token not in INTENSIFIERS
        and token not in PRESERVE
    )

    shared_context = sum(
        (source_context & candidate_context)
        .values()
    )

    if (
        shared_context
        < CONFIG["minimum_context_words"]
    ):

        reasons.append("insufficient_shared_context")

    remaining_polarity = [
        POLARITY[token]
        for token in candidate_tokens
        if token in POLARITY
    ]

    if row["intervention"] == "evidence_removal":

        if remaining_polarity:

            reasons.append(
                "remaining_lexicon_evidence"
            )

    else:

        if remaining_polarity != [
            row["provisional_label"]
        ]:

            reasons.append(
                "unexpected_lexicon_evidence"
            )

    row["shared_context_words"] = shared_context

    row["structural_pass"] = not reasons

    row["structural_reasons"] = "|".join(
        reasons
    )

    SCREENED.append(row)

SCREENED_DF = pd.DataFrame(
    SCREENED,
    columns=COLUMNS + [
        "shared_context_words",
        "structural_pass",
        "structural_reasons"
    ]
)

# Remove duplicate generated text.
# Exclude all conflicting provisional labels.

if len(SCREENED_DF):

    conflicts = (
        SCREENED_DF.groupby(
            "candidate_text_hash"
        ).provisional_label.nunique()
    )

    conflict_hashes = set(
        conflicts[conflicts > 1].index
    )

    conflict_mask = (
        SCREENED_DF.candidate_text_hash
        .isin(conflict_hashes)
    )

    SCREENED_DF.loc[
        conflict_mask,
        "structural_pass"
    ] = False

    SCREENED_DF.loc[
        conflict_mask,
        "structural_reasons"
    ] += "|conflicting_candidate_labels"

    SCREENED_DF = SCREENED_DF.sort_values(
        ["structural_pass", "candidate_id"],
        ascending=[False, True]
    )

    duplicate_mask = (
        SCREENED_DF.candidate_text_hash
        .duplicated()
    )

    SCREENED_DF.loc[
        duplicate_mask,
        "structural_pass"
    ] = False

    SCREENED_DF.loc[
        duplicate_mask,
        "structural_reasons"
    ] += "|duplicate_candidate"

else:

    conflict_hashes = set()

SCREENED_DF = SCREENED_DF.reset_index(drop=True)

print(
    "Structural pass:",
    int(SCREENED_DF.structural_pass.sum())
)

print(
    "Conflicting candidate hashes:",
    len(conflict_hashes)
)

# =====================================================================
# STEP 328 — TRAINING-ONLY LEXICAL SIMILARITY
# =====================================================================

section("STEP 328 — LEXICAL SIMILARITY SCREENING")

# Character TF-IDF is fitted exclusively on
# the original training cohort.
# It is not a semantic or grammatical validator.

VECTORIZER = TfidfVectorizer(
    analyzer="char",
    ngram_range=(2, 5),
    min_df=2,
    max_features=100000,
    dtype=np.float32,
    sublinear_tf=True,
    norm="l2"
)

VECTORIZER.fit(
    TRAIN.text_norm.tolist()
)

SCREENED_DF["lexical_similarity"] = np.nan

SCREENED_DF["lexical_pass"] = False

valid_indices = SCREENED_DF.index[
    SCREENED_DF.structural_pass.astype(bool)
].to_numpy()

for start in range(
    0, len(valid_indices), 256
):

    indices = valid_indices[
        start:start + 256
    ]

    batch = SCREENED_DF.loc[indices]

    original = VECTORIZER.transform(
        batch.source_text.tolist()
    )

    modified = VECTORIZER.transform(
        batch.candidate_text.tolist()
    )

    similarities = np.asarray(
        original.multiply(modified)
        .sum(axis=1)
    ).ravel()

    minimums = np.where(
        batch.intervention.to_numpy()
        == "sentiment_preservation",
        CONFIG["minimum_preservation_similarity"],
        CONFIG["minimum_lexical_similarity"]
    )

    passed = (
        (similarities >= minimums)
        & (
            similarities
            <= CONFIG["maximum_lexical_similarity"]
        )
    )

    SCREENED_DF.loc[
        indices,
        "lexical_similarity"
    ] = similarities

    SCREENED_DF.loc[
        indices,
        "lexical_pass"
    ] = passed

SCREENED_DF["automatic_screen_pass"] = (
    SCREENED_DF.structural_pass.astype(bool)
    & SCREENED_DF.lexical_pass.astype(bool)
)

SCREENED_DF["authorized_for_training"] = False

SCREENED_DF.to_csv(
    PRIVATE / "screened_candidates.csv",
    index=False
)

ACCEPTED = SCREENED_DF[
    SCREENED_DF.automatic_screen_pass
].copy().reset_index(drop=True)

ACCEPTED.to_csv(
    PRIVATE / "unverified_candidate_pool.csv",
    index=False
)

print("Automatically screened:", len(ACCEPTED))
print("Human-verified candidates: 0")
print("Authorized training candidates: 0")

# =====================================================================
# STEP 329 — CANDIDATE DISTRIBUTION AUDIT
# =====================================================================

section("STEP 329 — CANDIDATE DISTRIBUTION")

TYPES = [
    "polarity_reversal",
    "evidence_removal",
    "sentiment_preservation"
]

DISTRIBUTION = []

for intervention in TYPES:

    raw = SCREENED_DF[
        SCREENED_DF.intervention
        == intervention
    ]

    passed = ACCEPTED[
        ACCEPTED.intervention
        == intervention
    ]

    DISTRIBUTION.append({
        "intervention": intervention,
        "generated": len(raw),
        "structural_pass": int(
            raw.structural_pass.sum()
        ),
        "automatic_pass": len(passed),
        "acceptance_fraction": (
            len(passed) / max(len(raw), 1)
        ),
        "unique_source_samples": (
            passed.source_id.nunique()
        ),
        "mean_lexical_similarity": (
            passed.lexical_similarity.mean()
        ),
        "human_verified": 0
    })

DIST = table(
    "20_03_candidate_distribution",
    DISTRIBUTION
)

TRANSITIONS = []

for intervention in TYPES:

    for source_label in [0, 2]:

        for target_label in [0, 1, 2]:

            count = int(
                (
                    (ACCEPTED.intervention == intervention)
                    & (ACCEPTED.source_label == source_label)
                    & (
                        ACCEPTED.provisional_label
                        == target_label
                    )
                ).sum()
            )

            TRANSITIONS.append({
                "intervention": intervention,
                "source_class": LABELS[source_label],
                "provisional_target": LABELS[target_label],
                "candidates": count
            })

TRANSITION_DF = table(
    "20_04_label_transitions",
    TRANSITIONS
)

print(DIST.to_string(index=False))

print(
    TRANSITION_DF[
        TRANSITION_DF.candidates > 0
    ].to_string(index=False)
)

# =====================================================================
# STEP 330 — BLINDED HUMAN ANNOTATION PACKAGE
# =====================================================================

section("STEP 330 — BLINDED ANNOTATION PREPARATION")

REVIEW_PARTS = []

for intervention in TYPES:

    subset = ACCEPTED[
        ACCEPTED.intervention
        == intervention
    ]

    per_class = (
        CONFIG["review_samples_per_intervention"]
        // 2
    )

    for source_label in [0, 2]:

        group = subset[
            subset.source_label == source_label
        ]

        if len(group):

            REVIEW_PARTS.append(
                group.sample(
                    n=min(per_class, len(group)),
                    random_state=SEED
                )
            )

if REVIEW_PARTS:

    REVIEW = pd.concat(
        REVIEW_PARTS,
        ignore_index=True
    ).sample(
        frac=1,
        random_state=SEED
    ).reset_index(drop=True)

else:

    REVIEW = ACCEPTED.iloc[:0].copy()

REVIEW["review_id"] = [
    f"BICL-{i + 1:05d}"
    for i in range(len(REVIEW))
]

# The reviewer does not see expected labels,
# intervention type or model predictions.

BLINDED = REVIEW[
    [
        "review_id",
        "source_text",
        "candidate_text"
    ]
].copy()

BLINDED["source_sentiment"] = ""
BLINDED["candidate_sentiment"] = ""
BLINDED["grammaticality_1_to_5"] = ""
BLINDED["context_preserved_yes_no"] = ""
BLINDED["sentiment_ambiguous_yes_no"] = ""
BLINDED["comments"] = ""

for reviewer in [1, 2]:

    BLINDED.to_csv(
        PRIVATE / f"reviewer_{reviewer}_blinded.csv",
        index=False,
        encoding="utf-8-sig"
    )

REVIEW[
    [
        "review_id",
        "candidate_id",
        "source_id",
        "source_label",
        "provisional_label",
        "intervention"
    ]
].to_csv(
    PRIVATE / "annotation_answer_key.csv",
    index=False
)

INSTRUCTIONS = """
BICL COUNTERFACTUAL ANNOTATION PROTOCOL

Annotate the original and modified sentences independently.

Allowed sentiment labels:
Negative
Neutral
Positive
Ambiguous

Neutral means the text expresses no clear positive
or negative sentiment under the chosen annotation policy.

Do not label an incomplete or meaningless fragment
as neutral simply because no sentiment word remains.

Grammaticality:
1 = Unintelligible
2 = Major grammatical problems
3 = Understandable but awkward
4 = Mostly natural
5 = Fully natural

Context preservation:
Yes = Original topic/entity and relevant non-sentiment
meaning remain substantially preserved.
No = Topic/entity or other essential meaning changed.

Annotators must work independently.

Do not use model predictions or expected labels.

Proposed acceptance requirements:
- Both reviewers agree on source sentiment.
- Both reviewers agree on candidate sentiment.
- Agreed source sentiment matches the original label.
- Agreed candidate sentiment matches intended intervention.
- Both grammaticality ratings are at least 4.
- Both reviewers confirm context preservation.
- Neither reviewer marks the candidate ambiguous.

Disagreements require independent adjudication.

The reviewed subset estimates candidate quality.
Unreviewed samples must not be called human-verified.
"""

(
    PRIVATE / "annotation_instructions.txt"
).write_text(
    INSTRUCTIONS,
    encoding="utf-8"
)

REVIEW_SUMMARY = table(
    "20_05_review_sampling",
    [
        {
            "intervention": intervention,
            "review_candidates": int(
                (REVIEW.intervention == intervention).sum()
            ),
            "completed_annotations": 0
        }
        for intervention in TYPES
    ]
)

print("Blinded review candidates:", len(REVIEW))
print("Independent reviewer sheets: 2")
print("Human annotation completed: NO")

# =====================================================================
# STEP 331 — LOCKED FUTURE EXPERIMENTAL PROTOCOL
# =====================================================================

section("STEP 331 — FUTURE EXPERIMENTAL PROTOCOL")

PROTOCOL = {
    "working_method": (
        "Boundary Intervention and Consistency Learning"
    ),
    "working_name": "BICL-Net",
    "novelty_verified": False,
    "backbone": "csebuetnlp/banglabert",
    "primary_metric": "macro_f1",
    "secondary_metrics": [
        "neutral_f1",
        "negative_f1",
        "positive_f1",
        "accuracy",
        "ece",
        "nll",
        "brier"
    ],
    "experiments": {
        "E1": "Standard classification",
        "E2": "Conventional augmentation control",
        "E3": "Counterfactual augmentation with CE",
        "E4": "Counterfactual CE plus boundary loss",
        "E5": "Counterfactual CE plus consistency loss",
        "E6": "Full proposed BICL framework"
    },
    "controls": [
        "Identical backbone initialization policy",
        "Matched optimizer update budgets",
        "Identical counterfactual pool for E3-E6",
        "Comparable augmentation exposure",
        "Training-only intervention generation",
        "No external-label model selection"
    ],
    "screening_seed": 42,
    "confirmation_seeds": [123, 2026],
    "target_absolute_macro_f1_gain": 0.01,
    "aspirational_macro_f1": [0.84, 0.88],
    "confirmation_requires": [
        "Human annotation quality gate",
        "Verified literature distinction",
        "Advantage over augmentation-only control",
        "Multi-seed confirmation",
        "Fresh independent evaluation"
    ],
    "training_authorized": False
}

save_json(
    AUDIT / "bicl_experimental_protocol.json",
    PROTOCOL
)

print(
    json.dumps(PROTOCOL, indent=2)
)

# =====================================================================
# STEP 332 — PUBLICATION FIGURES
# =====================================================================

section("STEP 332 — PUBLICATION FIGURES")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "svg.fonttype": "none"
})

FIGURE_RECORDS = []

DISPLAY = {
    "polarity_reversal": "Polarity reversal",
    "evidence_removal": "Evidence removal",
    "sentiment_preservation": "Sentiment preservation"
}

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

# Figure 1 — Training class distribution

fig, ax = plt.subplots(figsize=(6, 4))

counts = TRAIN.Label.value_counts().reindex(
    LABELS
)

ax.bar(LABELS, counts)

ax.set_ylabel("Training samples")

figure(
    fig,
    "20_01_training_distribution",
    "Class distribution of the locked training cohort."
)

# Figure 2 — Eligibility

fig, ax = plt.subplots(figsize=(6, 4))

sub = ELIGIBILITY_SUMMARY.set_index(
    "class"
).reindex(LABELS)

ax.bar(
    LABELS,
    sub.samples,
    label="All training samples"
)

ax.bar(
    LABELS,
    sub.eligible,
    label="Eligible intervention sources"
)

ax.set_ylabel("Samples")
ax.legend(frameon=False)

figure(
    fig,
    "20_02_source_eligibility",
    "Training-source eligibility under conservative "
    "lexical intervention rules."
)

# Figure 3 — Screening exclusions

fig, ax = plt.subplots(figsize=(7, 4.5))

if len(REASON_DF):

    sub = REASON_DF.sort_values("count")

    ax.barh(
        sub.reason.str.replace("_", " "),
        sub["count"]
    )

ax.set_xlabel("Training samples")

figure(
    fig,
    "20_03_eligibility_exclusions",
    "Nonexclusive reasons for source exclusion."
)

# Figure 4 — Candidate screening funnel

fig, ax = plt.subplots(figsize=(8, 4.5))

x = np.arange(len(TYPES))
width = 0.25

for i, (column, label) in enumerate([
    ("generated", "Generated"),
    ("structural_pass", "Structural pass"),
    ("automatic_pass", "Lexical pass")
]):

    ax.bar(
        x + (i - 1) * width,
        DIST[column],
        width,
        label=label
    )

ax.set_xticks(
    x,
    [DISPLAY[t] for t in TYPES],
    rotation=15,
    ha="right"
)

ax.set_ylabel("Candidates")
ax.legend(frameon=False)

figure(
    fig,
    "20_04_screening_funnel",
    "Candidate retention through automatic screening. "
    "Retained candidates are not human-verified."
)

# Figure 5 — Acceptance fractions

fig, ax = plt.subplots(figsize=(7, 4))

ax.bar(
    [DISPLAY[t] for t in TYPES],
    DIST.acceptance_fraction
)

ax.set_ylim(0, 1)
ax.set_ylabel("Automatic screening pass fraction")

ax.tick_params(
    axis="x",
    labelrotation=15
)

figure(
    fig,
    "20_05_screening_pass_fraction",
    "Automatic screening retention by intervention."
)

# Figure 6 — Lexical similarity

fig, ax = plt.subplots(figsize=(7, 4.5))

for intervention in TYPES:

    values = ACCEPTED.loc[
        ACCEPTED.intervention == intervention,
        "lexical_similarity"
    ]

    if len(values):

        ax.hist(
            values,
            bins=np.linspace(0, 1, 21),
            alpha=.45,
            label=DISPLAY[intervention]
        )

ax.set_xlabel("Character TF-IDF cosine similarity")
ax.set_ylabel("Candidates")

if ax.get_legend_handles_labels()[0]:
    ax.legend(frameon=False)

figure(
    fig,
    "20_06_lexical_similarity",
    "Lexical similarity distributions; these are not "
    "semantic-validity measurements."
)

# Figure 7 — Provisional label transitions

fig, ax = plt.subplots(figsize=(5.5, 4.5))

matrix = np.zeros((3, 3), dtype=int)

for row in ACCEPTED.itertuples(index=False):

    matrix[
        int(row.source_label),
        int(row.provisional_label)
    ] += 1

image = ax.imshow(
    matrix,
    cmap="Blues"
)

for i in range(3):

    for j in range(3):

        ax.text(
            j, i,
            str(matrix[i, j]),
            ha="center",
            va="center",
            color=(
                "white"
                if matrix[i, j] > matrix.max() / 2
                else "black"
            )
        )

ax.set_xticks(range(3), LABELS)
ax.set_yticks(range(3), LABELS)

ax.set_xlabel("Provisional target label")
ax.set_ylabel("Source label")

fig.colorbar(image, ax=ax)

figure(
    fig,
    "20_07_provisional_label_transitions",
    "Intended sentiment transitions among "
    "automatically screened candidates."
)

# Figure 8 — Human review sampling

fig, ax = plt.subplots(figsize=(7, 4))

ax.bar(
    [DISPLAY[t] for t in TYPES],
    REVIEW_SUMMARY.review_candidates
)

ax.set_ylabel("Candidates selected for review")

ax.tick_params(
    axis="x",
    labelrotation=15
)

figure(
    fig,
    "20_08_annotation_sampling",
    "Blinded annotation sample allocation. "
    "No annotations have yet been completed."
)

table(
    "20_06_figure_manifest",
    FIGURE_RECORDS
)

# =====================================================================
# STEP 333 — QUALITY GATE AND RESEARCH DECISION
# =====================================================================

section("STEP 333 — QUALITY GATE")

require(
    set(ACCEPTED.source_id).issubset(TRAIN_IDS),
    "Nontraining source detected."
)

require(
    not (
        set(ACCEPTED.candidate_text_hash)
        & HELDOUT_IDS
    ),
    "Held-out exact match detected."
)

require(
    ACCEPTED.candidate_text_hash.is_unique,
    "Duplicate accepted candidates."
)

require(
    not ACCEPTED.authorized_for_training.any(),
    "Unauthorized candidate training."
)

SUMMARY = {
    "stage": "20-21",
    "working_method": "BICL-Net",
    "training_samples": len(TRAIN),
    "eligible_source_samples": len(ELIGIBLE),
    "generated_candidates": len(CANDIDATE_DF),
    "structural_pass": int(
        SCREENED_DF.structural_pass.sum()
    ),
    "automatically_screened_candidates": len(ACCEPTED),
    "unique_candidate_sources": int(
        ACCEPTED.source_id.nunique()
    ),
    "review_candidates": len(REVIEW),
    "human_verified_candidates": 0,
    "authorized_training_candidates": 0,
    "heldout_exact_overlap": 0,
    "heldout_near_duplicate_audit": False,
    "heldout_text_access": False,
    "heldout_label_access": False,
    "external_access": False,
    "new_training": False,
    "novelty_verified": False,
    "new_figures": len(FIGURE_RECORDS) // 3,
    "new_figure_files": len(FIGURE_RECORDS),
    "decision": (
        "CANDIDATE CONSTRUCTION COMPLETE — "
        "QUALITY VERIFICATION REQUIRED"
        if len(ACCEPTED)
        else "INSUFFICIENT RULE-BASED CANDIDATES"
    ),
    "limitations": [
        "Hand-authored lexicon is provisional.",
        "Lexical substitutions can alter meaning "
        "beyond sentiment.",
        "Evidence removal does not guarantee neutrality.",
        "Preservation edits can change intensity.",
        "Lexical similarity is not semantic validation.",
        "No independent human annotation completed.",
        "Exact held-out identity exclusion is not "
        "a near-duplicate audit.",
        "Architecture and objective novelty remain unverified."
    ]
}

save_json(
    AUDIT / "stage20_21_summary.json",
    SUMMARY
)

print(json.dumps(SUMMARY, indent=2))

# =====================================================================
# STEP 334 — PERMANENT GITHUB BACKUP
# =====================================================================

section("STEP 334 — PERMANENT GITHUB BACKUP")

history = get_ipython().user_ns.get(
    "In", []
)

source_candidates = [
    cell for cell in history
    if "STAGE 20–21 — BICL COUNTERFACTUAL" in cell
    and "STEP 334" in cell
    and len(cell) > 10000
]

require(
    bool(source_candidates),
    "Executed source recovery failed."
)

SOURCE = ROOT / "stage20_21_complete.py"

SOURCE.write_text(
    source_candidates[-1],
    encoding="utf-8"
)

require(
    TOKEN not in SOURCE.read_text(),
    "Token detected in source."
)

response = SESSION.get(
    f"{PRIVAPI}/releases/tags/{TAG}",
    timeout=60
)

if response.status_code == 404:

    RELEASE = api(
        "POST",
        f"{PRIVAPI}/releases",
        json={
            "tag_name": TAG,
            "name": (
                "BICL Counterfactual Construction "
                "and Annotation Preparation"
            ),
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
        asset for asset in existing
        if asset["name"] == name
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
        "Remote asset size mismatch."
    )

    require(
        remote.get("digest")
        == "sha256:" + digest,
        "Remote asset digest mismatch."
    )

    REMOTE_RECORDS.append({
        "name": name,
        "asset_id": remote["id"],
        "sha256": digest,
        "size_bytes": remote["size"]
    })

    print("Remote verified:", name)

# All text-bearing candidate files remain private.

ARCHIVE = WORK / "stage20_21_private_package.zip"

with zipfile.ZipFile(
    ARCHIVE,
    "w",
    compression=zipfile.ZIP_DEFLATED
) as z:

    for folder in [
        PRIVATE,
        TABLES,
        AUDIT,
        FIGURES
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
        "Archive integrity failure."
    )

upload(ARCHIVE)
upload(SOURCE)

upload(
    PRIVATE / "unverified_candidate_pool.csv"
)

upload(
    PRIVATE / "reviewer_1_blinded.csv"
)

upload(
    PRIVATE / "reviewer_2_blinded.csv"
)

upload(
    PRIVATE / "annotation_answer_key.csv"
)

upload(
    PRIVATE / "annotation_instructions.txt"
)

upload(
    AUDIT / "bicl_experimental_protocol.json"
)

MANIFEST = AUDIT / "stage20_21_remote_manifest.json"

save_json(
    MANIFEST,
    REMOTE_RECORDS
)

upload(MANIFEST)

# Public repository:
# aggregate tables, figures, source and protocol only.

BACKUP = REPO / "research_stage20_21"

BACKUP.mkdir(exist_ok=True)

for folder in [
    TABLES,
    FIGURES,
    AUDIT
]:

    shutil.copytree(
        folder,
        BACKUP / folder.name,
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns(
            "stage20_21_remote_manifest.json"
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
    "research_stage20_21",
    cwd=REPO
)

if git(
    "status",
    "--porcelain",
    "--",
    "research_stage20_21",
    cwd=REPO
):

    git(
        "commit",
        "-m",
        "Stage 20-21: BICL intervention candidates "
        "and blinded quality verification protocol",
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
        "Figure backup integrity failure."
    )

TRACKED = git(
    "ls-files", cwd=REPO
).splitlines()

IMAGE_INVENTORY = {
    fmt: sum(
        path.lower().endswith("." + fmt)
        for path in TRACKED
    )
    for fmt in ["png", "pdf", "svg"]
}

SUMMARY.update({
    "github_synchronized": True,
    "final_public_commit": LOCAL,
    "private_release": RELEASE["html_url"],
    "private_assets_verified": len(REMOTE_RECORDS),
    "github_image_inventory": IMAGE_INVENTORY,
    "manual_saving_required": False,
    "google_drive_used": False,
    "runtime_minutes": (time.time() - START) / 60
})

save_json(
    AUDIT / "stage20_21_final_summary.json",
    SUMMARY
)

upload(
    AUDIT / "stage20_21_final_summary.json"
)

# =====================================================================
# FINAL RESEARCH REPORT
# =====================================================================

section("FINAL STAGE 20–21 RESEARCH REPORT")

print("\nSOURCE ELIGIBILITY")
print(ELIGIBILITY_SUMMARY.to_string(index=False))

print("\nCANDIDATE DISTRIBUTION")
print(DIST.to_string(index=False))

print("\nLABEL TRANSITIONS")

print(
    TRANSITION_DF[
        TRANSITION_DF.candidates > 0
    ].to_string(index=False)
)

print("\nBLINDED REVIEW SAMPLING")
print(REVIEW_SUMMARY.to_string(index=False))

print("\nFINAL SUMMARY")
print(json.dumps(SUMMARY, indent=2))

print("\nDecision:", SUMMARY["decision"])
print("Final commit:", LOCAL)
print("Private release:", RELEASE["html_url"])
print("GitHub figures:", IMAGE_INVENTORY)
print("GitHub synchronized: True")
print("Manual saving required: NO")
print("New GPU training: NO")
print("Human verification completed: NO")

section("STAGE 20–21 AUTOMATED CONSTRUCTION COMPLETE")