# =====================================================================
# STAGE 16 — FINAL SCIENTIFIC SYNTHESIS
# STEPS 306–320
# CPU ONLY | NO TRAINING | AUTOMATIC GITHUB BACKUP
# =====================================================================

import os
import re
import io
import gc
import json
import time
import shutil
import hashlib
import zipfile
import getpass
import base64
import subprocess
from pathlib import Path

import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    log_loss,
    confusion_matrix
)

START = time.time()

WORK = Path("/kaggle/working")

ROOT = WORK / "sentiment_research_stage16"
REC = ROOT / "recovered"
TABLES = ROOT / "tables"
AUDIT = ROOT / "audit"
FIGURES = ROOT / "figures"
REPORTS = ROOT / "reports"

for folder in [
    REC, TABLES, AUDIT, FIGURES, REPORTS
]:
    folder.mkdir(parents=True, exist_ok=True)

for fmt in ["png", "pdf", "svg"]:
    (FIGURES / fmt).mkdir(exist_ok=True)

OWNER = "ankita6876"
PUBLIC_REPO = "bangla-sentiment-research"
PRIVATE_REPO = "bangla-sentiment-research-artifacts"

BRANCH = "research/reconstruction-20261127-080232"

PREVIOUS_COMMIT = (
    "b4da35711078874a34ec26963094c7d43647ff33"
)

TAG = "stage16-final-scientific-synthesis-v1"

LABELS = ["Negative", "Neutral", "Positive"]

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

# =====================================================================
# STEP 306 — AUTHENTICATION
# =====================================================================

section("STEP 306 — VERIFIED GITHUB CONNECTION")

TOKEN = getpass.getpass(
    "Enter your working GitHub token: "
).strip()

require(bool(TOKEN), "Token is empty.")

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
    "Artifact vault must remain private."
)

api(
    "GET",
    f"{PUBAPI}/commits/{PREVIOUS_COMMIT}"
)

print("Authentication: PASS")
print("Private artifact vault: VERIFIED")
print("Previous commit: VERIFIED")

# =====================================================================
# STEP 307 — RESEARCH REPOSITORY RECOVERY
# =====================================================================

section("STEP 307 — REPOSITORY RECOVERY")

REPO = WORK / "sentiment_stage16_github"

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
        f"https://github.com/{OWNER}/{PUBLIC_REPO}.git",
        str(REPO)
    )

else:

    require(
        git("branch", "--show-current", cwd=REPO)
        == BRANCH,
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

HEAD = git("rev-parse", "HEAD", cwd=REPO)

TRACKED = git(
    "ls-files",
    cwd=REPO
).splitlines()

INVENTORY = []

for name in TRACKED:

    path = REPO / name

    if path.is_file():

        INVENTORY.append({
            "path": name,
            "extension": path.suffix.lower(),
            "size_bytes": path.stat().st_size,
            "sha256": sha(path)
        })

INVENTORY_DF = table(
    "16_01_repository_inventory",
    INVENTORY
)

print("Recovered HEAD:", HEAD)
print("Tracked files:", len(TRACKED))

print(
    INVENTORY_DF.extension
    .value_counts()
    .to_string()
)

# =====================================================================
# STEP 308 — PRIVATE ARTIFACT VAULT INVENTORY
# =====================================================================

section("STEP 308 — PRIVATE ARTIFACT INVENTORY")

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

RELEASES = paginate(
    f"{PRIVAPI}/releases"
)

ASSETS = {}

ASSET_ROWS = []

for release in RELEASES:

    tag = release["tag_name"]

    release_assets = paginate(
        f"{PRIVAPI}/releases/"
        f"{release['id']}/assets"
    )

    ASSETS[tag] = release_assets

    for asset in release_assets:

        ASSET_ROWS.append({
            "release": tag,
            "name": asset["name"],
            "asset_id": asset["id"],
            "size_bytes": asset["size"],
            "digest": asset.get("digest"),
            "remote_sha256_available":
                str(asset.get("digest", ""))
                .startswith("sha256:")
        })

ASSET_DF = pd.DataFrame(ASSET_ROWS)

# Detailed private inventory remains private.

ASSET_DF.to_csv(
    AUDIT / "private_asset_inventory.csv",
    index=False
)

RELEASE_SUMMARY = table(
    "16_02_release_inventory",
    ASSET_DF.groupby("release").agg(
        assets=("name", "count"),
        total_bytes=("size_bytes", "sum"),
        sha256_available=(
            "remote_sha256_available", "sum"
        )
    ).reset_index()
)

print(RELEASE_SUMMARY.to_string(index=False))

print("Private releases:", len(RELEASES))
print("Private assets:", len(ASSET_DF))

print(
    "Remote storage, GiB:",
    ASSET_DF.size_bytes.sum() / 1024**3
)

def find_asset(tag, prefix, suffix):

    require(
        tag in ASSETS,
        f"Missing release: {tag}"
    )

    matches = [
        asset
        for asset in ASSETS[tag]
        if asset["name"].startswith(prefix)
        and asset["name"].endswith(suffix)
    ]

    require(
        len(matches) == 1,
        f"Missing or ambiguous asset: {tag}/{prefix}"
    )

    return matches[0]

def download(asset):

    path = REC / asset["name"]

    digest = asset.get("digest", "")

    require(
        digest.startswith("sha256:"),
        "Remote SHA256 missing."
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

    print("Recovered and verified:", path.name)

    return path

def zip_member(path, suffix):

    with zipfile.ZipFile(path) as z:

        matches = [
            name for name in z.namelist()
            if name.endswith(suffix)
        ]

        require(
            len(matches) == 1,
            f"Missing/ambiguous ZIP member: {suffix}"
        )

        return z.read(matches[0])

# =====================================================================
# STEP 309 — EXTERNAL LABEL DOCUMENTATION
# =====================================================================

section("STEP 309 — EXTERNAL DATASET DOCUMENTATION")

SOURCES = [
    {
        "dataset": "SentNoB",
        "publication": "Islam et al., 2021",
        "url": (
            "https://aclanthology.org/"
            "2021.findings-emnlp.278/"
        ),
        "dataset_documentation": (
            "https://github.com/"
            "KhondokerIslam/SentNoB"
        ),
        "expected_mapping": {
            "0": "Neutral",
            "1": "Positive",
            "2": "Negative"
        },
        "original_samples": 15728
    },
    {
        "dataset": "SentiGOLD",
        "publication": "Islam et al., 2023",
        "url": "https://arxiv.org/abs/2306.06147",
        "dataset_documentation": (
            "https://huggingface.co/"
            "datasets/SayedShaun/sentigold"
        ),
        "expected_mapping": {
            "SN": "Negative",
            "WN": "Negative",
            "NU": "Neutral",
            "WP": "Positive",
            "SP": "Positive"
        },
        "original_samples": 70000
    }
]

DOCUMENTATION = []

PUBLIC_URLS = {
    "SentNoB": (
        "https://huggingface.co/datasets/"
        "khondoker/SentNoB/raw/main/README.md"
    ),
    "SentiGOLD": (
        "https://huggingface.co/datasets/"
        "SayedShaun/sentigold/raw/main/README.md"
    )
}

for item in SOURCES:

    name = item["dataset"]

    try:

        # Public request without GitHub credentials.

        response = requests.get(
            PUBLIC_URLS[name],
            timeout=60
        )

        response.raise_for_status()

        content = response.text

        path = (
            AUDIT / f"{name}_dataset_card.txt"
        )

        path.write_text(
            content,
            encoding="utf-8"
        )

        DOCUMENTATION.append({
            "dataset": name,
            "source_url": PUBLIC_URLS[name],
            "document_retrieved": True,
            "document_sha256": sha(path),
            "mapping": json.dumps(
                item["expected_mapping"]
            ),
            "review_status": (
                "Document retrieved; semantic "
                "review still required"
            )
        })

    except Exception as exc:

        DOCUMENTATION.append({
            "dataset": name,
            "source_url": PUBLIC_URLS[name],
            "document_retrieved": False,
            "error": str(exc),
            "review_status": "Pending"
        })

DOC_DF = table(
    "16_03_external_documentation",
    DOCUMENTATION
)

save_json(
    AUDIT / "dataset_source_references.json",
    SOURCES
)

print(DOC_DF.to_string(index=False))

# =====================================================================
# STEP 310 — EXTERNAL MEMBERSHIP AND MAPPING AUDIT
# =====================================================================

section("STEP 310 — EXTERNAL MEMBERSHIP AUDIT")

external_package = download(
    find_asset(
        "stage10b-external-data-audit-v1",
        "stage10b_external_membership_",
        ".zip"
    )
)

MEMBERSHIPS = {}

MEMBERSHIP_ROWS = []

EXPECTED_COUNTS = {
    "SentNoB": 13408,
    "SentiGOLD": 69983
}

with zipfile.ZipFile(external_package) as archive:

    members = archive.namelist()

    for source in SOURCES:

        name = source["dataset"]

        matches = [
            path for path in members
            if name.lower() in path.lower()
            and "membership" in Path(path).name.lower()
            and path.lower().endswith(".csv")
        ]

        require(
            len(matches) == 1,
            f"Membership file missing: {name}; "
            f"matches={matches}"
        )

        member = matches[0]

        frame = pd.read_csv(
            io.BytesIO(archive.read(member)),
            dtype={"sample_id": str}
        )

        required_columns = {
            "sample_id",
            "label_id",
            "original_label"
        }

        require(
            required_columns.issubset(frame.columns),
            f"Membership columns missing: {name}"
        )

        require(
            len(frame) == EXPECTED_COUNTS[name],
            f"Unexpected cohort size: {name}"
        )

        require(
            frame.sample_id.is_unique,
            f"Duplicate membership IDs: {name}"
        )

        original = (
            frame.original_label
            .astype(str).str.strip().str.upper()
        )

        if name == "SentNoB":

            original = original.str.replace(
                r"\.0$", "", regex=True
            )

        expected_class = original.map(
            source["expected_mapping"]
        )

        expected_id = expected_class.map({
            label: i
            for i, label in enumerate(LABELS)
        })

        require(
            expected_id.notna().all(),
            f"Unknown external labels: {name}"
        )

        require(
            np.array_equal(
                expected_id.to_numpy(dtype=int),
                frame.label_id.to_numpy(dtype=int)
            ),
            f"External label mismatch: {name}"
        )

        MEMBERSHIPS[name] = frame

        for c in range(3):

            count = int(
                (frame.label_id == c).sum()
            )

            MEMBERSHIP_ROWS.append({
                "dataset": name,
                "samples": len(frame),
                "class": LABELS[c],
                "class_samples": count,
                "class_fraction": count / len(frame),
                "mapping_consistency": True
            })

        print(
            name,
            "| samples:", len(frame),
            "| mapping consistency: PASS"
        )

require(
    not (
        set(MEMBERSHIPS["SentNoB"].sample_id)
        & set(MEMBERSHIPS["SentiGOLD"].sample_id)
    ),
    "Cross-external exact sample overlap."
)

MEMBERSHIP_DF = table(
    "16_04_external_class_distribution",
    MEMBERSHIP_ROWS
)

print(MEMBERSHIP_DF.to_string(index=False))

# =====================================================================
# STEP 311 — RECOVER INTERNAL TEST PREDICTIONS
# =====================================================================

section("STEP 311 — INTERNAL TEST EVIDENCE")

TEST_PATH = download(
    find_asset(
        "stage9d10a-final-evaluation-v1",
        "internal_test_all_systems_",
        ".npz"
    )
)

# Legacy archive may use object identifiers.
# Load numeric data without pickle.

with np.load(
    TEST_PATH,
    allow_pickle=False
) as z:

    print("Internal archive keys:", list(z.files))

    INTERNAL_LABELS = z["labels"].astype(int)

    INTERNAL_NAMES = (
        z["model_names"].astype(str)
    )

    INTERNAL_PROBS = (
        z["probabilities"].astype(np.float64)
    )

require(
    len(INTERNAL_LABELS) == 1849,
    "Internal test sample count mismatch."
)

require(
    INTERNAL_PROBS.shape
    == (
        len(INTERNAL_NAMES),
        len(INTERNAL_LABELS),
        3
    ),
    "Internal prediction shape mismatch."
)

ALIASES = {
    "locked_banglabert": "BanglaBERT",
    "xlm_roberta": "XLM-RoBERTa",
    "mbert": "mBERT",
    "prototype_family":
        "proposed_prototype_family",
    "three_member_standard_control":
        "three_member_standard",
    "base_large_standard_ensemble":
        "base_large_standard",
    "base_large_pasnet_ensemble":
        "base_large_pasnet"
}

COHORTS = {
    "BECS_internal_test": {
        "labels": INTERNAL_LABELS,
        "probabilities": {
            ALIASES.get(name, name): p
            for name, p in zip(
                INTERNAL_NAMES, INTERNAL_PROBS
            )
        }
    }
}

def validate_probabilities(p, y):

    require(
        p.shape == (len(y), 3),
        "Probability dimensions mismatch."
    )

    require(
        np.isfinite(p).all()
        and (p >= 0).all(),
        "Invalid probability values."
    )

    require(
        np.allclose(
            p.sum(1), 1, atol=1e-5
        ),
        "Probability normalization mismatch."
    )

for p in COHORTS[
    "BECS_internal_test"
]["probabilities"].values():

    validate_probabilities(
        p, INTERNAL_LABELS
    )

print(
    "Internal systems recovered:",
    list(
        COHORTS[
            "BECS_internal_test"
        ]["probabilities"]
    )
)

# =====================================================================
# STEP 312 — RECOVER EXTERNAL PREDICTIONS
# =====================================================================

section("STEP 312 — EXTERNAL EVALUATION RECOVERY")

EXTERNAL_TAG = (
    "stage11b12a-external-evaluation-v1"
)

SINGLE_MODELS = [
    "BanglaBERT",
    "XLM-RoBERTa",
    "mBERT",
    "base_standard",
    "base_supcon",
    "base_prototype",
    "base_pasnet",
    "large_standard",
    "large_pasnet"
]

ENSEMBLES = {
    "proposed_prototype_family": [
        "base_prototype",
        "base_pasnet",
        "large_pasnet"
    ],
    "three_member_standard": [
        "BanglaBERT",
        "base_standard",
        "large_standard"
    ],
    "base_large_standard": [
        "base_standard",
        "large_standard"
    ],
    "base_large_pasnet": [
        "base_pasnet",
        "large_pasnet"
    ],
    "all_nine_models": SINGLE_MODELS
}

for dataset in [
    "SentNoB", "SentiGOLD"
]:

    membership = MEMBERSHIPS[dataset]

    ids = membership.sample_id.to_numpy(
        dtype=str
    )

    y = membership.label_id.to_numpy(
        dtype=int
    )

    recovered = {}

    for model in SINGLE_MODELS:

        asset_list = [
            asset
            for asset in ASSETS[EXTERNAL_TAG]
            if asset["name"].lower().startswith(
                f"{dataset}_{model}_".lower()
            )
            and asset["name"].endswith(".npz")
            and re.search(
                r"_[0-9a-f]{12}\.npz$",
                asset["name"]
            )
        ]

        require(
            len(asset_list) == 1,
            f"Missing/ambiguous external asset: "
            f"{dataset}/{model}"
        )

        prediction_path = download(
            asset_list[0]
        )

        with np.load(
            prediction_path,
            allow_pickle=False
        ) as z:

            pids = z["sample_id"].astype(str)

            py = z["labels"].astype(int)

            p = z["probabilities"].astype(
                np.float64
            )

        require(
            len(np.unique(pids)) == len(ids),
            "External sample identity failure."
        )

        lookup = {
            sid: index
            for index, sid in enumerate(pids)
        }

        require(
            set(lookup) == set(ids),
            "External prediction membership mismatch."
        )

        order = np.asarray([
            lookup[sid] for sid in ids
        ])

        require(
            np.array_equal(py[order], y),
            "External prediction label mismatch."
        )

        p = p[order]

        validate_probabilities(p, y)

        recovered[model] = p

    for name, models in ENSEMBLES.items():

        recovered[name] = np.mean(
            [recovered[model] for model in models],
            axis=0
        )

    COHORTS[dataset] = {
        "labels": y,
        "probabilities": recovered
    }

    print(
        dataset,
        "| samples:", len(y),
        "| systems:", len(recovered)
    )

# =====================================================================
# STEP 313 — RECALCULATE COMPARATIVE METRICS
# =====================================================================

section("STEP 313 — LOCKED EVALUATION METRICS")

def evaluate(y, p):

    validate_probabilities(p, y)

    pred = p.argmax(1)
    confidence = p.max(1)
    correct = pred == y

    ece = 0.0

    for lo, hi in zip(
        np.linspace(0, 1, 16)[:-1],
        np.linspace(0, 1, 16)[1:]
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
        "accuracy": accuracy_score(y, pred),
        "macro_f1": f1_score(
            y, pred,
            labels=[0, 1, 2],
            average="macro",
            zero_division=0
        ),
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
            y, p, labels=[0, 1, 2]
        ),
        "brier": np.mean(
            np.sum(
                (p - np.eye(3)[y])**2,
                axis=1
            )
        ),
        "ece": ece
    }

RESULT_ROWS = []

for dataset, cohort in COHORTS.items():

    y = cohort["labels"]

    for model, p in cohort[
        "probabilities"
    ].items():

        RESULT_ROWS.append({
            "dataset": dataset,
            "system": model,
            "samples": len(y),
            **evaluate(y, p)
        })

RESULTS = table(
    "16_05_final_cross_dataset_metrics",
    pd.DataFrame(RESULT_ROWS).sort_values(
        ["dataset", "macro_f1"],
        ascending=[True, False]
    )
)

print(RESULTS.to_string(index=False))

# Known archived metrics must reproduce.

EXPECTED = {
    (
        "BECS_internal_test",
        "proposed_prototype_family"
    ): .8042098751016079,
    (
        "BECS_internal_test",
        "three_member_standard"
    ): .8109095717368587,
    (
        "SentNoB",
        "proposed_prototype_family"
    ): .6018879453,
    (
        "SentNoB",
        "three_member_standard"
    ): .6018052209,
    (
        "SentiGOLD",
        "proposed_prototype_family"
    ): .6007477647,
    (
        "SentiGOLD",
        "three_member_standard"
    ): .6157338002
}

CHECKS = []

for (dataset, model), expected in EXPECTED.items():

    rows = RESULTS[
        (RESULTS.dataset == dataset)
        & (RESULTS.system == model)
    ]

    require(
        len(rows) == 1,
        "Reference metric missing."
    )

    actual = float(
        rows.iloc[0].macro_f1
    )

    require(
        abs(actual - expected) < 1e-5,
        f"Archived metric mismatch: "
        f"{dataset}/{model}/{actual}/{expected}"
    )

    CHECKS.append({
        "dataset": dataset,
        "system": model,
        "archived_f1": expected,
        "recomputed_f1": actual,
        "verified": True
    })

table(
    "16_06_metric_reproduction_audit",
    CHECKS
)

print("Archived metric reproduction: PASS")

# =====================================================================
# STEP 314 — NEUTRAL-BOUNDARY FAILURE ANALYSIS
# =====================================================================

section("STEP 314 — ERROR MECHANISM SYNTHESIS")

ERROR_ROWS = []
CLASS_ROWS = []
BOUNDARY_ROWS = []

for dataset, cohort in COHORTS.items():

    y = cohort["labels"]

    for model, p in cohort[
        "probabilities"
    ].items():

        pred = p.argmax(1)

        errors = int((pred != y).sum())

        false_neutral = int(
            ((y != 1) & (pred == 1)).sum()
        )

        missed_neutral = int(
            ((y == 1) & (pred != 1)).sum()
        )

        reversal = int(
            (
                ((y == 0) & (pred == 2))
                | ((y == 2) & (pred == 0))
            ).sum()
        )

        require(
            false_neutral
            + missed_neutral
            + reversal == errors,
            "Error decomposition mismatch."
        )

        ERROR_ROWS.append({
            "dataset": dataset,
            "system": model,
            "samples": len(y),
            "errors": errors,
            "false_neutral": false_neutral,
            "missed_neutral": missed_neutral,
            "polarity_reversal": reversal,
            "neutral_related_error_fraction": (
                (false_neutral + missed_neutral)
                / max(errors, 1)
            ),
            "true_neutral_fraction": (
                (y == 1).mean()
            ),
            "predicted_neutral_fraction": (
                (pred == 1).mean()
            ),
            "false_neutral_rate_among_polar": (
                false_neutral
                / max((y != 1).sum(), 1)
            ),
            "missed_neutral_rate": (
                missed_neutral
                / max((y == 1).sum(), 1)
            )
        })

        cm = confusion_matrix(
            y, pred, labels=[0, 1, 2]
        )

        class_f1 = f1_score(
            y, pred,
            labels=[0, 1, 2],
            average=None,
            zero_division=0
        )

        for c in range(3):

            CLASS_ROWS.append({
                "dataset": dataset,
                "system": model,
                "class": LABELS[c],
                "support": int(cm[c].sum()),
                "f1": class_f1[c],
                "recall": (
                    cm[c, c]
                    / max(cm[c].sum(), 1)
                ),
                "precision": (
                    cm[c, c]
                    / max(cm[:, c].sum(), 1)
                )
            })

        neutral_y = (y == 1).astype(int)

        neutral_pred = (
            pred == 1
        ).astype(int)

        polar = y != 1

        forced_polarity = np.where(
            p[polar, 0] >= p[polar, 2],
            0, 2
        )

        BOUNDARY_ROWS.append({
            "dataset": dataset,
            "system": model,
            "neutral_boundary_macro_f1":
                f1_score(
                    neutral_y,
                    neutral_pred,
                    labels=[0, 1],
                    average="macro"
                ),
            "forced_polarity_macro_f1":
                f1_score(
                    y[polar],
                    forced_polarity,
                    labels=[0, 2],
                    average="macro"
                ),
            "forced_polarity_accuracy":
                accuracy_score(
                    y[polar],
                    forced_polarity
                ),
            "forced_polarity_samples":
                int(polar.sum())
        })

ERRORS = table(
    "16_07_neutral_error_synthesis",
    ERROR_ROWS
)

CLASSES = table(
    "16_08_classwise_synthesis",
    CLASS_ROWS
)

BOUNDARIES = table(
    "16_09_boundary_vs_polarity",
    BOUNDARY_ROWS
)

print(
    ERRORS[
        ERRORS.system
        == "proposed_prototype_family"
    ].to_string(index=False)
)

print(
    BOUNDARIES[
        BOUNDARIES.system
        == "proposed_prototype_family"
    ].to_string(index=False)
)

# =====================================================================
# STEP 315 — ARCHITECTURE DEVELOPMENT HISTORY
# =====================================================================

section("STEP 315 — ARCHITECTURE EXPERIMENT INVENTORY")

STAGE_SUMMARIES = []

ALL_TABLES = []

for path in REPO.rglob("*.csv"):

    if ".git" in path.parts:
        continue

    relative = str(path.relative_to(REPO))

    if not relative.startswith("research"):
        continue

    try:

        frame = pd.read_csv(path)

        ALL_TABLES.append({
            "path": relative,
            "rows": len(frame),
            "columns": "|".join(
                map(str, frame.columns)
            ),
            "sha256": sha(path)
        })

    except Exception:

        ALL_TABLES.append({
            "path": relative,
            "rows": None,
            "columns": None,
            "sha256": sha(path)
        })

for path in REPO.rglob("*.json"):

    relative = str(path.relative_to(REPO))

    if not relative.startswith("research"):
        continue

    if "summary" not in path.name.lower():
        continue

    try:

        data = json.loads(
            path.read_text(encoding="utf-8")
        )

        if not isinstance(data, dict):
            continue

        STAGE_SUMMARIES.append({
            "path": relative,
            "stage": data.get("stage"),
            "decision": data.get("decision"),
            "keys": "|".join(data.keys()),
            "sha256": sha(path)
        })

    except Exception:
        pass

table(
    "16_10_research_table_index",
    ALL_TABLES
)

table(
    "16_11_research_summary_index",
    STAGE_SUMMARIES
)

# Recover final architecture evidence directly.

stage15 = download(
    find_asset(
        "stage15-rasnet-development-v1",
        "stage15_summary_",
        ".json"
    )
)

RAS = json.loads(
    stage15.read_text()
)

require(
    abs(
        RAS["candidate_macro_f1"]
        - .8066074548684196
    ) < 1e-9,
    "RAS-Net archival metric mismatch."
)

stage14 = download(
    find_asset(
        "stage14-csenet-final-development-v1",
        "sentiment_stage14_private_",
        ".zip"
    )
)

with zipfile.ZipFile(stage14) as z:

    summaries = [
        member for member in z.namelist()
        if "summary" in Path(member).name.lower()
        and member.endswith(".json")
    ]

    CSE = None

    for member in summaries:

        content = json.loads(z.read(member))

        if (
            isinstance(content, dict)
            and "csenet_ensemble_macro_f1" in content
        ):

            CSE = content
            break

require(
    CSE is not None,
    "CSE-Net summary not found."
)

ARCHITECTURE_ROWS = [
    {
        "architecture": "CSE-Net",
        "candidate_f1":
            CSE["csenet_ensemble_macro_f1"],
        "control_f1":
            CSE["matched_control_macro_f1"],
        "delta":
            CSE["delta_vs_control"],
        "ci_low":
            CSE["primary_ci"][0],
        "ci_high":
            CSE["primary_ci"][1],
        "evaluation": "Repeated development",
        "superiority_established": False
    },
    {
        "architecture": "RAS-Net",
        "candidate_f1":
            RAS["candidate_macro_f1"],
        "control_f1":
            RAS["matched_control_macro_f1"],
        "delta":
            RAS["delta_vs_control"],
        "ci_low":
            RAS["primary_ci"][0],
        "ci_high":
            RAS["primary_ci"][1],
        "evaluation": "Single-seed screening",
        "superiority_established": False
    }
]

ARCHITECTURES = table(
    "16_12_final_architecture_controls",
    ARCHITECTURE_ROWS
)

print("Indexed CSV files:", len(ALL_TABLES))
print("Indexed summaries:", len(STAGE_SUMMARIES))

print(ARCHITECTURES.to_string(index=False))

# =====================================================================
# STEP 316 — GENERALIZATION AND MODEL SELECTION
# =====================================================================

section("STEP 316 — CROSS-DATASET GENERALIZATION")

COMMON = sorted(
    set.intersection(
        *[
            set(
                cohort["probabilities"]
            )
            for cohort in COHORTS.values()
        ]
    )
)

FOCUS = [
    "BanglaBERT",
    "XLM-RoBERTa",
    "mBERT",
    "proposed_prototype_family",
    "three_member_standard",
    "base_large_standard"
]

require(
    set(FOCUS).issubset(COMMON),
    "Required model comparison unavailable."
)

PIVOT = RESULTS[
    RESULTS.system.isin(COMMON)
].pivot(
    index="system",
    columns="dataset",
    values="macro_f1"
)

PIVOT["SentNoB_minus_internal"] = (
    PIVOT["SentNoB"]
    - PIVOT["BECS_internal_test"]
)

PIVOT["SentiGOLD_minus_internal"] = (
    PIVOT["SentiGOLD"]
    - PIVOT["BECS_internal_test"]
)

GENERALIZATION = table(
    "16_13_generalization_gap",
    PIVOT.reset_index()
)

print(
    GENERALIZATION.to_string(index=False)
)

BEST = (
    RESULTS.sort_values(
        "macro_f1",
        ascending=False
    )
    .groupby("dataset")
    .head(1)
)

table(
    "16_14_descriptive_cohort_rankings",
    BEST
)

print(
    "\nDescriptive best evaluated systems "
    "(not independent model selection):"
)

print(BEST.to_string(index=False))

# =====================================================================
# STEP 317 — LITERATURE AND CONTRIBUTION MATRIX
# =====================================================================

section("STEP 317 — PUBLICATION CONTRIBUTION AUDIT")

LITERATURE = [
    {
        "reference": "SentNoB",
        "year": 2021,
        "venue": "Findings of EMNLP",
        "url": (
            "https://aclanthology.org/"
            "2021.findings-emnlp.278/"
        ),
        "established_contribution":
            "Noisy Bangla sentiment benchmark",
        "overlap":
            "Bangla polarity classification"
    },
    {
        "reference": "SentiGOLD",
        "year": 2023,
        "venue": "ACM SIGKDD",
        "url": "https://arxiv.org/abs/2306.06147",
        "established_contribution":
            "Multi-domain sentiment dataset and "
            "cross-dataset evaluation",
        "overlap":
            "Cross-dataset transfer evaluation"
    },
    {
        "reference": (
            "Sentiment analysis in Bangla: "
            "A three-class dataset and comparative "
            "evaluation"
        ),
        "year": 2026,
        "venue": "PLOS ONE",
        "url": (
            "https://doi.org/"
            "10.1371/journal.pone.0360952"
        ),
        "established_contribution":
            "Classical, neural and transformer "
            "sentiment comparison",
        "overlap":
            "Transformer benchmarking and "
            "classwise limitations"
    }
]

table(
    "16_15_preliminary_literature_matrix",
    LITERATURE
)

CONTRIBUTIONS = [
    {
        "proposed_claim":
            "Leakage-aware source dataset reconstruction",
        "evidence_status": "Supported",
        "novelty_status": "Not established",
        "required_action":
            "Document exact split procedure and "
            "verify source dataset provenance."
    },
    {
        "proposed_claim":
            "Cross-dataset discrimination degradation",
        "evidence_status": "Supported descriptively",
        "novelty_status":
            "Cross-dataset evaluation already exists",
        "required_action":
            "Position around reliability and "
            "controlled failure investigation."
    },
    {
        "proposed_claim":
            "Neutral-related errors dominate",
        "evidence_status": "Supported descriptively",
        "novelty_status": "Requires literature review",
        "required_action":
            "Distinguish observed errors from "
            "causal annotation ambiguity."
    },
    {
        "proposed_claim":
            "Architectural improvements fail to "
            "consistently exceed matched controls",
        "evidence_status": "Supported for tested models",
        "novelty_status": "Requires literature review",
        "required_action":
            "Report all relevant ablations and "
            "confidence intervals."
    },
    {
        "proposed_claim":
            "Proposed architecture achieves SOTA",
        "evidence_status": "Not supported",
        "novelty_status": "Not established",
        "required_action": "Do not claim."
    },
    {
        "proposed_claim":
            "Label ambiguity causes model failures",
        "evidence_status":
            "Hypothesis only",
        "novelty_status": "Not established",
        "required_action":
            "Blinded independent annotation "
            "and agreement analysis."
    }
]

CONTRIBUTION_DF = table(
    "16_16_claim_evidence_matrix",
    CONTRIBUTIONS
)

print(
    CONTRIBUTION_DF.to_string(index=False)
)

# =====================================================================
# STEP 318 — FINAL PUBLICATION FIGURES
# =====================================================================

section("STEP 318 — PUBLICATION FIGURES")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "svg.fonttype": "none"
})

FIGURE_RECORDS = []

DATASETS = [
    "BECS_internal_test",
    "SentNoB",
    "SentiGOLD"
]

DISPLAY = {
    "BECS_internal_test": "BECS",
    "SentNoB": "SentNoB",
    "SentiGOLD": "SentiGOLD",
    "BanglaBERT": "BanglaBERT",
    "XLM-RoBERTa": "XLM-R",
    "mBERT": "mBERT",
    "proposed_prototype_family":
        "Prototype ensemble",
    "three_member_standard":
        "Matched ensemble",
    "base_large_standard":
        "Standard ensemble"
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
            "path": str(
                path.relative_to(ROOT)
            ),
            "sha256": sha(path),
            "caption": caption
        })

    plt.show()
    plt.close(fig)

# Figure 1: Cross-dataset macro-F1

fig, ax = plt.subplots(
    figsize=(10, 5)
)

x = np.arange(len(FOCUS))
width = .25

for i, dataset in enumerate(DATASETS):

    values = (
        RESULTS[RESULTS.dataset == dataset]
        .set_index("system")
        .loc[FOCUS, "macro_f1"]
    )

    ax.bar(
        x + (i - 1) * width,
        values,
        width,
        label=DISPLAY[dataset]
    )

ax.set_xticks(
    x,
    [DISPLAY[m] for m in FOCUS],
    rotation=20,
    ha="right"
)

ax.set_ylim(0, 1)
ax.set_ylabel("Macro-F1")
ax.legend(frameon=False)

figure(
    fig,
    "16_01_cross_dataset_macro_f1",
    "Performance of identical evaluated "
    "systems across the three cohorts."
)

# Figure 2: Generalization gap

fig, ax = plt.subplots(
    figsize=(9, 5)
)

for i, dataset in enumerate(
    ["SentNoB", "SentiGOLD"]
):

    values = (
        PIVOT.loc[FOCUS, dataset]
        - PIVOT.loc[
            FOCUS, "BECS_internal_test"
        ]
    ) * 100

    ax.barh(
        x + (i - .5) * .35,
        values,
        .35,
        label=dataset
    )

ax.set_yticks(
    x,
    [DISPLAY[m] for m in FOCUS]
)

ax.axvline(0, color="gray")
ax.set_xlabel("Macro-F1 change (percentage points)")
ax.legend(frameon=False)

figure(
    fig,
    "16_02_generalization_gap",
    "External performance change relative "
    "to the internal test cohort."
)

# Figure 3: Calibration degradation

fig, ax = plt.subplots(
    figsize=(10, 5)
)

for i, dataset in enumerate(DATASETS):

    values = (
        RESULTS[RESULTS.dataset == dataset]
        .set_index("system")
        .loc[FOCUS, "ece"]
    )

    ax.bar(
        x + (i - 1) * width,
        values,
        width,
        label=DISPLAY[dataset]
    )

ax.set_xticks(
    x,
    [DISPLAY[m] for m in FOCUS],
    rotation=20,
    ha="right"
)

ax.set_ylabel("Expected calibration error")
ax.legend(frameon=False)

figure(
    fig,
    "16_03_calibration_degradation",
    "Expected calibration error under "
    "source-to-external dataset transfer."
)

# Figure 4: Neutral class proportions

model = "proposed_prototype_family"

subset = (
    ERRORS[ERRORS.system == model]
    .set_index("dataset")
    .loc[DATASETS]
)

fig, ax = plt.subplots(
    figsize=(7, 4.5)
)

x3 = np.arange(3)

ax.bar(
    x3 - .18,
    subset.true_neutral_fraction,
    .36,
    label="Observed neutral"
)

ax.bar(
    x3 + .18,
    subset.predicted_neutral_fraction,
    .36,
    label="Predicted neutral"
)

ax.set_xticks(
    x3,
    [DISPLAY[d] for d in DATASETS]
)

ax.set_ylim(0, .65)
ax.set_ylabel("Neutral fraction")
ax.legend(frameon=False)

figure(
    fig,
    "16_04_neutral_prior_mismatch",
    "Observed and predicted neutral "
    "fractions for the prototype ensemble."
)

# Figure 5: Error decomposition

fig, ax = plt.subplots(
    figsize=(7, 4.5)
)

bottom = np.zeros(3)

for column, label in [
    ("false_neutral", "False neutral"),
    ("missed_neutral", "Missed neutral"),
    ("polarity_reversal", "Polarity reversal")
]:

    value = (
        subset[column]
        / subset.errors
    ).to_numpy()

    ax.bar(
        x3, value,
        bottom=bottom,
        label=label
    )

    bottom += value

ax.set_xticks(
    x3,
    [DISPLAY[d] for d in DATASETS]
)

ax.set_ylim(0, 1)
ax.set_ylabel("Fraction of classification errors")
ax.legend(frameon=False)

figure(
    fig,
    "16_05_error_decomposition",
    "Relative distribution of neutral-boundary "
    "errors and polarity reversals."
)

# Figure 6: Boundary vs forced polarity

fig, ax = plt.subplots(
    figsize=(7, 4.5)
)

sub = (
    BOUNDARIES[
        BOUNDARIES.system == model
    ].set_index("dataset")
    .loc[DATASETS]
)

ax.bar(
    x3 - .18,
    sub.neutral_boundary_macro_f1,
    .36,
    label="Neutral vs polar"
)

ax.bar(
    x3 + .18,
    sub.forced_polarity_macro_f1,
    .36,
    label="Forced polarity"
)

ax.set_xticks(
    x3,
    [DISPLAY[d] for d in DATASETS]
)

ax.set_ylim(0, 1)
ax.set_ylabel("Binary macro-F1")
ax.legend(frameon=False)

figure(
    fig,
    "16_06_boundary_vs_polarity",
    "Diagnostic comparison of neutral-boundary "
    "classification and polarity classification "
    "conditioned on known polar labels."
)

# Figures 7–9: Confusion matrices

for i, dataset in enumerate(
    DATASETS, start=7
):

    cohort = COHORTS[dataset]

    y = cohort["labels"]

    p = cohort["probabilities"][model]

    cm = confusion_matrix(
        y, p.argmax(1),
        labels=[0, 1, 2]
    )

    cm = cm / np.maximum(
        cm.sum(1, keepdims=True), 1
    )

    fig, ax = plt.subplots(
        figsize=(5.5, 4.5)
    )

    image = ax.imshow(
        cm,
        vmin=0,
        vmax=1,
        cmap="Blues"
    )

    for row in range(3):

        for col in range(3):

            ax.text(
                col, row,
                f"{cm[row, col]:.1%}",
                ha="center",
                va="center",
                color=(
                    "white"
                    if cm[row, col] > .55
                    else "black"
                )
            )

    ax.set_xticks(range(3), LABELS)
    ax.set_yticks(range(3), LABELS)

    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Observed class")

    fig.colorbar(image, ax=ax)

    figure(
        fig,
        f"16_{i:02d}_{dataset}_confusion",
        f"Row-normalized confusion matrix "
        f"for {dataset}."
    )

# Figure 10: Architectural effects

fig, ax = plt.subplots(
    figsize=(7, 3.5)
)

for i, row in ARCHITECTURES.iterrows():

    ax.plot(
        [
            100 * row.ci_low,
            100 * row.ci_high
        ],
        [i, i],
        linewidth=2
    )

    ax.scatter(
        100 * row.delta,
        i,
        zorder=3
    )

ax.axvline(
    0,
    linestyle="--",
    color="gray"
)

ax.set_yticks(
    range(len(ARCHITECTURES)),
    ARCHITECTURES.architecture
)

ax.set_xlabel(
    "Macro-F1 change vs matched control (pp)"
)

figure(
    fig,
    "16_10_architecture_effect_sizes",
    "Development-set architectural effect sizes "
    "with paired group-bootstrap intervals."
)

# Figure 11: Class-specific degradation

fig, ax = plt.subplots(
    figsize=(8, 4.5)
)

for i, dataset in enumerate(DATASETS):

    sub = (
        CLASSES[
            (CLASSES.system == model)
            & (CLASSES.dataset == dataset)
        ]
        .set_index("class")
        .loc[LABELS]
    )

    ax.bar(
        x3 + (i - 1) * width,
        sub.f1,
        width,
        label=DISPLAY[dataset]
    )

ax.set_xticks(x3, LABELS)
ax.set_ylim(0, 1)
ax.set_ylabel("Class F1")
ax.legend(frameon=False)

figure(
    fig,
    "16_11_classwise_generalization",
    "Class-specific performance across "
    "internal and external cohorts."
)

# Figure 12: Reliability diagrams

fig, ax = plt.subplots(
    figsize=(6, 5)
)

ax.plot(
    [0, 1], [0, 1],
    "--",
    color="gray"
)

for dataset in DATASETS:

    cohort = COHORTS[dataset]

    y = cohort["labels"]

    p = cohort["probabilities"][model]

    confidence = p.max(1)
    correct = p.argmax(1) == y

    points = []

    edges = np.linspace(0, 1, 11)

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

            points.append([
                confidence[mask].mean(),
                correct[mask].mean()
            ])

    points = np.asarray(points)

    ax.plot(
        points[:, 0],
        points[:, 1],
        marker="o",
        label=DISPLAY[dataset]
    )

ax.set_xlim(0, 1)
ax.set_ylim(0, 1)

ax.set_xlabel("Mean confidence")
ax.set_ylabel("Observed accuracy")

ax.legend(frameon=False)

figure(
    fig,
    "16_12_cross_dataset_reliability",
    "Prototype ensemble probability reliability "
    "across evaluation cohorts."
)

table(
    "16_17_figure_manifest",
    FIGURE_RECORDS
)

# =====================================================================
# STEP 319 — RESEARCH REPORT AND MANUSCRIPT OUTLINE
# =====================================================================

section("STEP 319 — MANUSCRIPT EVIDENCE PACKAGE")

TITLE = (
    "Beyond In-Domain Performance: "
    "Investigating Neutral-Sentiment Failures "
    "and Cross-Dataset Reliability in Bangla "
    "Sentiment Classification"
)

FOCUS_RESULTS = RESULTS[
    RESULTS.system.isin(FOCUS)
]

PROPOSED_RESULTS = RESULTS[
    RESULTS.system == model
]

PROPOSED_ERRORS = ERRORS[
    ERRORS.system == model
]

rows = []

rows.append(f"# {TITLE}\n")

rows.append(
    "## Status\n\n"
    "Preliminary manuscript evidence package. "
    "Not a submission-ready manuscript."
)

rows.append(
    "## Research questions\n\n"
    "1. How does performance change when "
    "BECS-trained sentiment models are evaluated "
    "on external datasets?\n"
    "2. Which sentiment boundaries account "
    "for the largest proportion of errors?\n"
    "3. Do additional architectural components "
    "consistently improve performance relative "
    "to capacity-matched controls?\n"
    "4. How does probability calibration "
    "change under dataset transfer?"
)

rows.append(
    "## Cohorts\n\n"
    "BECS reconstructed development training: "
    "9,204 samples.\n\n"
    "BECS development validation: "
    "1,840 samples.\n\n"
    "BECS internal test: 1,849 samples.\n\n"
    "Audited SentNoB external cohort: "
    "13,408 samples.\n\n"
    "Audited SentiGOLD external cohort: "
    "69,983 samples."
)

rows.append(
    "## Principal comparative results\n\n"
    "```\n"
    + FOCUS_RESULTS.to_string(index=False)
    + "\n```"
)

rows.append(
    "## Prototype ensemble results\n\n"
    "```\n"
    + PROPOSED_RESULTS.to_string(index=False)
    + "\n```"
)

rows.append(
    "## Neutral-related error evidence\n\n"
    "```\n"
    + PROPOSED_ERRORS.to_string(index=False)
    + "\n```"
)

rows.append(
    "## Architectural experiments\n\n"
    "The investigated architecture families "
    "did not establish consistent superiority "
    "on independent evaluation. CSE-Net and "
    "RAS-Net did not meet their development "
    "advantage criteria. Report the tested "
    "architectures as experimental approaches "
    "rather than state-of-the-art solutions.\n\n"
    "```\n"
    + ARCHITECTURES.to_string(index=False)
    + "\n```"
)

rows.append(
    "## Proposed manuscript organization\n\n"
    "1. Introduction and motivation.\n"
    "2. Related work on Bangla sentiment, "
    "cross-dataset transfer and calibration.\n"
    "3. Dataset construction and overlap control.\n"
    "4. Transformer baselines and experimental "
    "architecture families.\n"
    "5. Evaluation protocol and statistical methods.\n"
    "6. Internal and external discrimination results.\n"
    "7. Neutral-boundary and polarity error analysis.\n"
    "8. Calibration and architectural ablation results.\n"
    "9. Limitations and implications.\n"
    "10. Conclusion."
)

rows.append(
    "## Limitations\n\n"
    "- External datasets were examined during "
    "earlier stages. They are not new prospective "
    "confirmation cohorts.\n"
    "- SentNoB is an audited pooled external "
    "cohort, not its official test split alone.\n"
    "- SentiGOLD five-class annotations were "
    "collapsed to three classes.\n"
    "- Annotation conventions can differ across "
    "datasets.\n"
    "- No human-verified label-noise rate "
    "has been established.\n"
    "- Neutral-related error proportions are "
    "descriptive and depend on class distributions.\n"
    "- Forced polarity uses known non-neutral "
    "membership and is a diagnostic, not a "
    "deployable classification score.\n"
    "- Repeated development experiments create "
    "selection and multiplicity concerns.\n"
    "- Pretraining contamination is not excluded.\n"
    "- Publication novelty and architectural "
    "superiority remain unestablished.\n"
    "- Cross-dataset evaluation alone is not novel."
)

rows.append(
    "## Remaining submission blockers\n\n"
    "1. Verify original BECS source, license, "
    "annotation procedure and preprocessing.\n"
    "2. Complete literature review beyond "
    "the three preliminary references.\n"
    "3. Verify original external data provenance "
    "and permissible usage.\n"
    "4. Consider independently annotated "
    "neutral-boundary evaluation.\n"
    "5. Recover official SentNoB test-split "
    "metrics from archived predictions.\n"
    "6. Select only claims supported by "
    "archived evidence."
)

REPORT_PATH = (
    REPORTS / "stage16_scientific_synthesis.md"
)

REPORT_PATH.write_text(
    "\n\n".join(rows),
    encoding="utf-8"
)

# Official SentNoB split recovery.
# Uses existing predictions only.

official_rows = []

sent_membership = MEMBERSHIPS["SentNoB"]

if "original_split" in sent_membership.columns:

    split_values = (
        sent_membership.original_split
        .astype(str).str.lower()
        .str.strip()
    )

    for split in sorted(split_values.unique()):

        mask = (
            split_values.to_numpy() == split
        )

        if not mask.any():
            continue

        cohort = COHORTS["SentNoB"]

        for name, p in cohort[
            "probabilities"
        ].items():

            official_rows.append({
                "original_split": split,
                "system": name,
                "samples": int(mask.sum()),
                **evaluate(
                    cohort["labels"][mask],
                    p[mask]
                )
            })

    OFFICIAL = table(
        "16_18_sentnob_original_split_metrics",
        official_rows
    )

    print(
        OFFICIAL[
            OFFICIAL.system.isin(FOCUS)
        ].to_string(index=False)
    )

    with open(
        REPORT_PATH, "a", encoding="utf-8"
    ) as f:

        f.write(
            "\n\n## SentNoB original-split "
            "diagnostics\n\n```\n"
            + OFFICIAL[
                OFFICIAL.system.isin(FOCUS)
            ].to_string(index=False)
            + "\n```\n"
        )

else:

    print(
        "Original split metadata unavailable; "
        "official-split recovery remains pending."
    )

SUMMARY = {
    "stage": 16,
    "working_title": TITLE,
    "previous_commit": PREVIOUS_COMMIT,
    "recovered_head": HEAD,
    "cohorts": {
        name: len(cohort["labels"])
        for name, cohort in COHORTS.items()
    },
    "evaluation_records": len(RESULTS),
    "common_evaluated_systems": COMMON,
    "external_membership_mapping_consistency":
        True,
    "archived_metrics_reproduced": True,
    "indexed_research_tables": len(ALL_TABLES),
    "indexed_stage_summaries": len(
        STAGE_SUMMARIES
    ),
    "existing_private_releases": len(RELEASES),
    "existing_private_assets": len(ASSET_DF),
    "new_figures": len(FIGURE_RECORDS) // 3,
    "new_figure_files": len(FIGURE_RECORDS),
    "original_split_metrics_recovered":
        bool(official_rows),
    "new_training": False,
    "new_model_selection": False,
    "new_external_inference": False,
    "independent_confirmation": False,
    "architectural_superiority": False,
    "publication_novelty_verified": False,
    "decision":
        "RELIABILITY-FOCUSED MANUSCRIPT CANDIDATE",
    "submission_ready": False
}

save_json(
    AUDIT / "stage16_summary.json",
    SUMMARY
)

print(REPORT_PATH.read_text()[:12000])

# =====================================================================
# STEP 320 — PERMANENT GITHUB BACKUP
# =====================================================================

section("STEP 320 — PERMANENT BACKUP")

history = get_ipython().user_ns.get(
    "In", []
)

source_candidates = [
    cell for cell in history
    if "STAGE 16 — FINAL SCIENTIFIC SYNTHESIS" in cell
    and "STEP 320" in cell
    and len(cell) > 10000
]

require(
    bool(source_candidates),
    "Executed source recovery failed."
)

SOURCE_PATH = ROOT / "stage16_complete.py"

SOURCE_PATH.write_text(
    source_candidates[-1],
    encoding="utf-8"
)

require(
    TOKEN not in SOURCE_PATH.read_text(),
    "Token unexpectedly present in source."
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
            "name":
                "Stage 16 Final Scientific Synthesis",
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

        url = RELEASE[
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
        "Remote size mismatch."
    )

    require(
        remote.get("digest")
        == "sha256:" + digest,
        "Remote digest mismatch."
    )

    REMOTE_RECORDS.append({
        "name": name,
        "asset_id": remote["id"],
        "sha256": digest,
        "size_bytes": remote["size"]
    })

    print("Remote verified:", name)

ARCHIVE = WORK / "stage16_scientific_synthesis.zip"

with zipfile.ZipFile(
    ARCHIVE,
    "w",
    compression=zipfile.ZIP_DEFLATED
) as z:

    for folder in [
        TABLES,
        AUDIT,
        FIGURES,
        REPORTS
    ]:

        for path in folder.rglob("*"):

            if path.is_file():

                z.write(
                    path,
                    path.relative_to(ROOT)
                )

    z.write(
        SOURCE_PATH,
        SOURCE_PATH.name
    )

with zipfile.ZipFile(ARCHIVE) as z:

    require(
        z.testzip() is None,
        "Final archive integrity failure."
    )

upload(ARCHIVE)
upload(SOURCE_PATH)
upload(REPORT_PATH)

MANIFEST = AUDIT / "stage16_remote_manifest.json"

save_json(
    MANIFEST,
    REMOTE_RECORDS
)

upload(MANIFEST)

# Public backup contains aggregate information,
# figures, reproducibility source and manuscript.
# Do not copy private asset inventory or dataset
# mirror contents into the public repository.

BACKUP = REPO / "research_stage16"

BACKUP.mkdir(exist_ok=True)

for folder in [
    TABLES,
    FIGURES,
    REPORTS
]:

    shutil.copytree(
        folder,
        BACKUP / folder.name,
        dirs_exist_ok=True
    )

(BACKUP / "audit").mkdir(exist_ok=True)

for filename in [
    "stage16_summary.json",
    "dataset_source_references.json"
]:

    shutil.copy2(
        AUDIT / filename,
        BACKUP / "audit" / filename
    )

shutil.copy2(
    SOURCE_PATH,
    BACKUP / SOURCE_PATH.name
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
    "research_stage16",
    cwd=REPO
)

if git(
    "status",
    "--porcelain",
    "--",
    "research_stage16",
    cwd=REPO
):

    git(
        "commit",
        "-m",
        "Stage 16: scientific synthesis, "
        "neutral-boundary reliability and "
        "publication evidence",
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
    "GitHub synchronization failed."
)

for record in FIGURE_RECORDS:

    path = BACKUP / record["path"]

    require(
        path.exists()
        and sha(path) == record["sha256"],
        "Figure backup integrity failure."
    )

TRACKED_FINAL = git(
    "ls-files", cwd=REPO
).splitlines()

IMAGE_INVENTORY = {
    fmt: sum(
        path.lower().endswith("." + fmt)
        for path in TRACKED_FINAL
    )
    for fmt in ["png", "pdf", "svg"]
}

SUMMARY.update({
    "github_synchronized": True,
    "final_public_commit": LOCAL,
    "private_release": RELEASE["html_url"],
    "private_assets_verified": len(
        REMOTE_RECORDS
    ),
    "github_image_inventory": IMAGE_INVENTORY,
    "manual_saving_required": False,
    "google_drive_used": False,
    "runtime_minutes":
        (time.time() - START) / 60
})

# =====================================================================
# FINAL RESEARCH REPORT
# =====================================================================

section("FINAL STAGE 16 RESEARCH REPORT")

print("\nCROSS-DATASET PERFORMANCE")

print(
    FOCUS_RESULTS.to_string(index=False)
)

print("\nNEUTRAL-BOUNDARY ERROR SUMMARY")

print(
    PROPOSED_ERRORS.to_string(index=False)
)

print("\nGENERALIZATION GAPS")

print(
    GENERALIZATION.to_string(index=False)
)

print("\nARCHITECTURAL CONTROLS")

print(
    ARCHITECTURES.to_string(index=False)
)

print("\nPUBLICATION CLAIM AUDIT")

print(
    CONTRIBUTION_DF.to_string(index=False)
)

print("\nFINAL SUMMARY")

print(
    json.dumps(
        SUMMARY,
        indent=2
    )
)

print("\nWorking manuscript title:", TITLE)
print("Final public commit:", LOCAL)
print("Private release:", RELEASE["html_url"])
print("GitHub figure inventory:", IMAGE_INVENTORY)
print("GitHub synchronized: True")
print("Manual saving required: NO")
print("New GPU training: NO")

section("STAGE 16 COMPLETE")