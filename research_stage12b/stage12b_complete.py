# ================================================================
# STAGE 12B — NEUTRAL-CLASS FAILURE INVESTIGATION
# STEPS 243–254
#
# Automatic GitHub recovery
# Internal vs external performance
# Neutral-class confusion decomposition
# Confidence and calibration analysis
# Model complementarity
# Publication figures and permanent backup
#
# CPU ONLY | NO TRAINING | NO GOOGLE DRIVE
# ================================================================

import os
import gc
import io
import json
import time
import hashlib
import zipfile
import base64
import subprocess
import getpass
from pathlib import Path

import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    f1_score,
    accuracy_score,
    precision_score,
    recall_score
)

START = time.time()

OWNER = "ankita6876"
PUBLIC_REPO = "bangla-sentiment-research"
PRIVATE_REPO = "bangla-sentiment-research-artifacts"

BRANCH = "research/reconstruction-20261127-080232"

PREVIOUS_COMMIT = (
    "a7ab7bd8b363723c58f5b27fc42ad9905de194dc"
)

EXTERNAL_TAG = "stage11b12a-external-evaluation-v1"
INTERNAL_TAG = "stage9d10a-final-evaluation-v1"
NEW_TAG = "stage12b-neutral-failure-analysis-v1"

WORK = Path("/kaggle/working")
ROOT = WORK / "sentiment_stage12b"

TABLES = ROOT / "tables"
FIGURES = ROOT / "figures"
AUDIT = ROOT / "audit"
RECOVERED = ROOT / "recovered"

for folder in [
    ROOT, TABLES, FIGURES, AUDIT, RECOVERED
]:
    folder.mkdir(parents=True, exist_ok=True)

for fmt in ["png", "pdf", "svg"]:
    (FIGURES / fmt).mkdir(exist_ok=True)

LABELS = ["Negative", "Neutral", "Positive"]
CLASS_IDS = [0, 1, 2]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titleweight": "bold",
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "figure.dpi": 130
})

COLORS = ["#4477AA", "#EEAA33", "#228833"]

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

FIGURE_RECORDS = []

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
# STEP 243 — VERIFIED GITHUB CONNECTION
# ================================================================

section("STEP 243 — VERIFIED GITHUB CONNECTION")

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
            f"{response.text[:500]}"
        )

    return response

assert api(
    "GET", f"{API}/user"
).status_code == 200

private_info = api(
    "GET", PRIVATE_API
).json()

assert private_info["private"]

api(
    "GET",
    f"{PUBLIC_API}/commits/{PREVIOUS_COMMIT}"
)

print("Authentication: PASS")
print("Private artifact vault: VERIFIED")
print("Previous research commit: VERIFIED")

def release_assets(tag):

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

def find_asset(assets, prefix, suffix=".npz"):

    matches = [
        a for a in assets
        if a["name"].startswith(prefix)
        and a["name"].endswith(suffix)
    ]

    assert len(matches) == 1, (
        prefix,
        [a["name"] for a in matches]
    )

    return matches[0]

def download(asset):

    path = RECOVERED / asset["name"]

    digest = asset.get("digest")

    assert digest and digest.startswith("sha256:"), (
        "Missing remote SHA256: " + asset["name"]
    )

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

    temporary = path.with_suffix(
        path.suffix + ".part"
    )

    with open(temporary, "wb") as f:
        for chunk in response.iter_content(
            chunk_size=1024 * 1024
        ):
            if chunk:
                f.write(chunk)

    assert temporary.stat().st_size == asset["size"]
    assert sha256(temporary) == expected

    temporary.replace(path)

    print("Recovered and verified:", path.name)

    return path

# ================================================================
# STEP 244 — RECOVER ALL LOCKED PREDICTIONS
# ================================================================

section("STEP 244 — RECOVER LOCKED PREDICTIONS")

external_assets = release_assets(EXTERNAL_TAG)
internal_assets = release_assets(INTERNAL_TAG)

MODELS = [
    "BanglaBERT",
    "XLM-RoBERTa",
    "mBERT",
    "base_standard",
    "base_supcon",
    "base_prototype",
    "base_pasnet",
    "large_standard",
    "large_pasnet",
    "proposed_prototype_family",
    "base_large_standard",
    "three_member_standard",
    "base_large_pasnet",
    "all_nine_models"
]

INDIVIDUAL = MODELS[:9]

FOCUS = [
    "BanglaBERT",
    "base_large_standard",
    "three_member_standard",
    "proposed_prototype_family"
]

DISPLAY = {
    "BanglaBERT": "BanglaBERT",
    "base_large_standard": "Two-model standard",
    "three_member_standard": "Three-model standard",
    "proposed_prototype_family": "Proposed ensemble"
}

DATA = {}
RECOVERY_ROWS = []

def read_npz(path):

    with np.load(path, allow_pickle=False) as z:

        print(
            path.name,
            "| Keys:", z.files
        )

        return {
            key: z[key]
            for key in z.files
        }

def get_array(data, candidates):

    for key in candidates:

        if key in data:
            return data[key]

    raise KeyError(
        f"Expected one of {candidates}; "
        f"found {list(data)}"
    )

def validate_probs(p, n):

    p = np.asarray(p, dtype=np.float64)

    assert p.shape == (n, 3), p.shape
    assert np.isfinite(p).all()
    assert (p >= -1e-8).all()
    assert np.allclose(
        p.sum(axis=1), 1.0, atol=1e-5
    )

    return p

for dataset, expected_n in [
    ("SentNoB", 13408),
    ("SentiGOLD", 69983)
]:

    DATA[dataset] = {
        "probabilities": {}
    }

    for model in MODELS:

        asset = find_asset(
            external_assets,
            f"{dataset}_{model}_"
        )

        path = download(asset)
        z = read_npz(path)

        ids = get_array(
            z, ["sample_id", "sample_ids", "ids"]
        ).astype(str)

        y = get_array(
            z, ["labels", "label_id", "y", "y_true"]
        ).astype(int).reshape(-1)

        p = validate_probs(
            get_array(
                z, ["probabilities", "probs", "p"]
            ),
            expected_n
        )

        assert len(ids) == len(y) == expected_n
        assert len(np.unique(ids)) == expected_n
        assert set(np.unique(y)) == {0, 1, 2}

        if "labels" not in DATA[dataset]:

            DATA[dataset]["labels"] = y
            DATA[dataset]["sample_id"] = ids

        else:

            assert np.array_equal(
                DATA[dataset]["sample_id"], ids
            ), "Sample alignment mismatch"

            assert np.array_equal(
                DATA[dataset]["labels"], y
            ), "Label alignment mismatch"

        DATA[dataset]["probabilities"][model] = p

        RECOVERY_ROWS.append({
            "dataset": dataset,
            "model": model,
            "samples": len(y),
            "asset": path.name,
            "sha256": sha256(path),
            "alignment_verified": True
        })

    print(dataset, "| All 14 systems: PASS")

internal_asset = find_asset(
    internal_assets,
    "internal_test_all_systems_"
)

internal_path = download(internal_asset)
def read_verified_internal_npz(path, asset):

    path = Path(path)

    digest = asset.get("digest", "")

    assert digest.startswith("sha256:")

    assert sha256(path) == digest.split(":", 1)[1]
    assert path.stat().st_size == asset["size"]

    required_keys = [
        "sample_id",
        "labels",
        "model_names",
        "probabilities"
    ]

    result = {}

    # First attempt ordinary non-pickle loading.

    with np.load(path, allow_pickle=False) as z:

        assert all(
            key in z.files for key in required_keys
        )

        for key in required_keys:

            try:
                result[key] = z[key]

            except ValueError as error:

                if (
                    "Object arrays cannot be loaded"
                    not in str(error)
                ):
                    raise

                # Object arrays are accepted only for
                # verified legacy identifier fields.

                assert key in [
                    "sample_id",
                    "model_names"
                ], (
                    "Unexpected object array: " + key
                )

    missing_keys = [
        key for key in required_keys
        if key not in result
    ]

    # Pickle compatibility is restricted to this
    # SHA256-verified, previously generated archive.
    # Do not use this for unknown external archives.

    if missing_keys:

        with np.load(path, allow_pickle=True) as z:

            for key in missing_keys:

                values = z[key]

                assert values.ndim == 1

                assert all(
                    isinstance(v, (str, np.str_))
                    for v in values.tolist()
                ), (
                    "Unexpected identifier type: " + key
                )

                result[key] = values.astype(str)

                print(
                    "Legacy identifier converted:",
                    key
                )

    result["sample_id"] = np.asarray(
        result["sample_id"]
    ).astype(str)

    result["model_names"] = np.asarray(
        result["model_names"]
    ).astype(str)

    result["labels"] = np.asarray(
        result["labels"]
    ).astype(np.int64)

    result["probabilities"] = np.asarray(
        result["probabilities"],
        dtype=np.float64
    )

    assert len(result["labels"]) == 1849

    assert len(
        np.unique(result["sample_id"])
    ) == 1849

    assert set(
        np.unique(result["labels"])
    ) == {0, 1, 2}

    assert np.isfinite(
        result["probabilities"]
    ).all()

    assert len(
        np.unique(result["model_names"])
    ) == len(result["model_names"])

    print("Internal archive compatibility: PASS")

    return result


internal = read_verified_internal_npz(internal_path, internal_asset)

internal_y = get_array(
    internal, ["labels", "y", "y_true"]
).astype(int).reshape(-1)

internal_ids = get_array(
    internal, ["sample_id", "sample_ids", "ids"]
).astype(str)

internal_names = get_array(
    internal, ["model_names", "models"]
).astype(str)

internal_probs = get_array(
    internal, ["probabilities", "probs"]
)

assert len(internal_y) == 1849
assert len(np.unique(internal_ids)) == 1849

if internal_probs.shape == (
    1849, len(internal_names), 3
):
    internal_probs = internal_probs.transpose(
        1, 0, 2
    )

assert internal_probs.shape == (
    len(internal_names), 1849, 3
)

INTERNAL_ALIASES = {
    "locked_banglabert": "BanglaBERT",
    "xlm_roberta": "XLM-RoBERTa",
    "mbert": "mBERT",
    "prototype_family": "proposed_prototype_family"
}

DATA["BECS"] = {
    "labels": internal_y,
    "sample_id": internal_ids,
    "probabilities": {}
}

for name, p in zip(
    internal_names, internal_probs
):

    canonical = INTERNAL_ALIASES.get(
        name, name
    )

    DATA["BECS"]["probabilities"][canonical] = (
        validate_probs(p, 1849)
    )

# Verify or reconstruct the exact fixed ensembles
# using their previously locked members.

ENSEMBLES = {
    "proposed_prototype_family": [
        "base_prototype",
        "base_pasnet",
        "large_pasnet"
    ],
    "base_large_standard": [
        "base_standard",
        "large_standard"
    ],
    "three_member_standard": [
        "BanglaBERT",
        "base_standard",
        "large_standard"
    ],
    "base_large_pasnet": [
        "base_pasnet",
        "large_pasnet"
    ]
}

for dataset, cohort in DATA.items():

    probs = cohort["probabilities"]

    for name, members in ENSEMBLES.items():

        assert all(
            m in probs for m in members
        ), (dataset, name)

        reconstructed = np.mean(
            [probs[m] for m in members],
            axis=0
        )

        if name in probs:

            assert np.allclose(
                reconstructed,
                probs[name],
                atol=1e-6
            ), (dataset, name)

        else:
            probs[name] = reconstructed

save_table(
    "12b_01_prediction_recovery",
    RECOVERY_ROWS
)

print("Internal and external recovery: PASS")

# ================================================================
# STEP 245 — HISTORICAL RESULT REPRODUCTION
# ================================================================

section("STEP 245 — HISTORICAL RESULT REPRODUCTION")

EXPECTED = {
    ("BECS", "BanglaBERT"):
        0.8053073069352968,

    ("BECS", "proposed_prototype_family"):
        0.8042098751016079,

    ("BECS", "three_member_standard"):
        0.8109095717368587,

    ("SentNoB", "proposed_prototype_family"):
        0.6018879452662274,

    ("SentNoB", "three_member_standard"):
        0.6018052208612051,

    ("SentiGOLD", "proposed_prototype_family"):
        0.6007477647248852,

    ("SentiGOLD", "three_member_standard"):
        0.6157338002361459
}

REPRODUCTION = []

for (dataset, model), expected in EXPECTED.items():

    cohort = DATA[dataset]

    observed = f1_score(
        cohort["labels"],
        cohort["probabilities"][model].argmax(1),
        average="macro",
        labels=CLASS_IDS,
        zero_division=0
    )

    difference = observed - expected

    assert abs(difference) < 1e-6, (
        dataset, model, observed, expected
    )

    REPRODUCTION.append({
        "dataset": dataset,
        "model": model,
        "expected_macro_f1": expected,
        "recovered_macro_f1": observed,
        "difference": difference,
        "passed": True
    })

print(
    save_table(
        "12b_02_result_reproduction",
        REPRODUCTION
    ).to_string(index=False)
)

# ================================================================
# STEP 246 — CLASS-SPECIFIC DOMAIN SHIFT
# ================================================================

section("STEP 246 — CLASS-SPECIFIC DOMAIN SHIFT")

METRIC_ROWS = []
CLASS_ROWS = []
CONFUSION_ROWS = []

for dataset, cohort in DATA.items():

    y = cohort["labels"]

    for model, p in cohort["probabilities"].items():

        pred = p.argmax(1)

        METRIC_ROWS.append({
            "dataset": dataset,
            "model": model,
            "samples": len(y),
            "accuracy": accuracy_score(y, pred),
            "macro_f1": f1_score(
                y, pred,
                labels=CLASS_IDS,
                average="macro",
                zero_division=0
            )
        })

        report = classification_report(
            y, pred,
            labels=CLASS_IDS,
            target_names=LABELS,
            output_dict=True,
            zero_division=0
        )

        for label in LABELS:

            CLASS_ROWS.append({
                "dataset": dataset,
                "model": model,
                "class": label,
                **report[label]
            })

        cm = confusion_matrix(
            y, pred, labels=CLASS_IDS
        )

        for i in CLASS_IDS:
            for j in CLASS_IDS:

                CONFUSION_ROWS.append({
                    "dataset": dataset,
                    "model": model,
                    "true_class": LABELS[i],
                    "predicted_class": LABELS[j],
                    "count": int(cm[i, j]),
                    "row_fraction": (
                        cm[i, j] / max(cm[i].sum(), 1)
                    )
                })

METRICS = save_table(
    "12b_03_system_performance",
    METRIC_ROWS
)

CLASSWISE = save_table(
    "12b_04_classwise_performance",
    CLASS_ROWS
)

CONFUSIONS = save_table(
    "12b_05_confusion_decomposition",
    CONFUSION_ROWS
)

SHIFT_ROWS = []

for model in FOCUS:

    for label in LABELS:

        internal_f1 = CLASSWISE.loc[
            (CLASSWISE.dataset == "BECS")
            & (CLASSWISE.model == model)
            & (CLASSWISE["class"] == label),
            "f1-score"
        ].iloc[0]

        for dataset in ["SentNoB", "SentiGOLD"]:

            external_f1 = CLASSWISE.loc[
                (CLASSWISE.dataset == dataset)
                & (CLASSWISE.model == model)
                & (CLASSWISE["class"] == label),
                "f1-score"
            ].iloc[0]

            SHIFT_ROWS.append({
                "dataset": dataset,
                "model": model,
                "class": label,
                "internal_f1": internal_f1,
                "external_f1": external_f1,
                "drop_percentage_points":
                    100 * (internal_f1 - external_f1)
            })

SHIFT = save_table(
    "12b_06_classwise_domain_shift",
    SHIFT_ROWS
)

print(
    SHIFT[
        SHIFT.model == "proposed_prototype_family"
    ].to_string(index=False)
)

# ================================================================
# STEP 247 — NEUTRAL-CLASS ERROR MECHANISMS
# ================================================================

section("STEP 247 — NEUTRAL-CLASS ERROR MECHANISMS")

NEUTRAL_ROWS = []

for dataset, cohort in DATA.items():

    y = cohort["labels"]

    for model, p in cohort["probabilities"].items():

        pred = p.argmax(1)

        error = pred != y

        false_neutral = (
            (y != 1) & (pred == 1)
        )

        missed_neutral = (
            (y == 1) & (pred != 1)
        )

        polarity_reversal = (
            ((y == 0) & (pred == 2))
            | ((y == 2) & (pred == 0))
        )

        assert (
            false_neutral.sum()
            + missed_neutral.sum()
            + polarity_reversal.sum()
            == error.sum()
        )

        NEUTRAL_ROWS.append({
            "dataset": dataset,
            "model": model,
            "samples": len(y),
            "total_errors": int(error.sum()),
            "false_neutral": int(false_neutral.sum()),
            "missed_neutral": int(missed_neutral.sum()),
            "polarity_reversal":
                int(polarity_reversal.sum()),
            "neutral_error_fraction":
                (false_neutral.sum()
                 + missed_neutral.sum())
                / max(error.sum(), 1),
            "true_neutral_prevalence":
                float((y == 1).mean()),
            "predicted_neutral_prevalence":
                float((pred == 1).mean()),
            "neutral_precision":
                precision_score(
                    y == 1, pred == 1,
                    zero_division=0
                ),
            "neutral_recall":
                recall_score(
                    y == 1, pred == 1,
                    zero_division=0
                ),
            "neutral_f1":
                f1_score(
                    y == 1, pred == 1,
                    zero_division=0
                )
        })

NEUTRAL = save_table(
    "12b_07_neutral_error_mechanisms",
    NEUTRAL_ROWS
)

print(
    NEUTRAL[
        NEUTRAL.model.isin(FOCUS)
    ].to_string(index=False)
)

# ================================================================
# STEP 248 — CONFIDENCE AND CALIBRATION
# ================================================================

section("STEP 248 — CONFIDENCE AND CALIBRATION")

CAL_ROWS = []
BIN_ROWS = []

for dataset, cohort in DATA.items():

    y = cohort["labels"]
    onehot = np.eye(3)[y]

    for model, p in cohort["probabilities"].items():

        pred = p.argmax(1)
        confidence = p.max(1)
        correct = pred == y

        for group, mask in [
            ("all", np.ones(len(y), dtype=bool)),
            ("true_neutral", y == 1),
            ("true_polar", y != 1),
            ("predicted_neutral", pred == 1)
        ]:

            if not mask.any():
                continue

            pp = p[mask]
            yy = y[mask]
            cc = confidence[mask]
            ok = correct[mask]

            bin_ids = np.minimum(
                (cc * 15).astype(int), 14
            )

            ece = 0.0

            for b in range(15):

                bm = bin_ids == b

                if not bm.any():
                    continue

                acc = ok[bm].mean()
                conf = cc[bm].mean()

                ece += bm.mean() * abs(acc - conf)

                BIN_ROWS.append({
                    "dataset": dataset,
                    "model": model,
                    "group": group,
                    "bin": b,
                    "samples": int(bm.sum()),
                    "mean_confidence": conf,
                    "accuracy": acc
                })

            CAL_ROWS.append({
                "dataset": dataset,
                "model": model,
                "group": group,
                "samples": int(mask.sum()),
                "accuracy": ok.mean(),
                "mean_confidence": cc.mean(),
                "confidence_accuracy_gap":
                    cc.mean() - ok.mean(),
                "ece": ece,
                "nll": -np.log(
                    np.clip(
                        pp[np.arange(len(yy)), yy],
                        1e-12, 1
                    )
                ).mean(),
                "brier": np.square(
                    pp - onehot[mask]
                ).sum(1).mean(),
                "errors": int((~ok).sum()),
                "errors_confidence_ge_090":
                    int(((~ok) & (cc >= .90)).sum())
            })

CALIBRATION = save_table(
    "12b_08_calibration_by_class",
    CAL_ROWS
)

BINS = save_table(
    "12b_09_reliability_bins",
    BIN_ROWS
)

print(
    CALIBRATION[
        CALIBRATION.model.isin(FOCUS)
        & (CALIBRATION.group == "all")
    ].to_string(index=False)
)

# ================================================================
# STEP 249 — MODEL COMPLEMENTARITY BY CLASS
# ================================================================

section("STEP 249 — MODEL COMPLEMENTARITY")

ORACLE_ROWS = []
PAIR_ROWS = []

for dataset, cohort in DATA.items():

    y = cohort["labels"]

    available = [
        m for m in INDIVIDUAL
        if m in cohort["probabilities"]
    ]

    predictions = np.stack([
        cohort["probabilities"][m].argmax(1)
        for m in available
    ])

    correctness = predictions == y[None, :]

    for group, mask in [
        ("all", np.ones(len(y), dtype=bool)),
        ("Negative", y == 0),
        ("Neutral", y == 1),
        ("Positive", y == 2)
    ]:

        c = correctness[:, mask]

        all_correct = c.all(0)
        any_correct = c.any(0)

        ORACLE_ROWS.append({
            "dataset": dataset,
            "class": group,
            "samples": int(mask.sum()),
            "models": len(available),
            "all_correct": int(all_correct.sum()),
            "all_wrong": int((~any_correct).sum()),
            "mixed_correctness":
                int((any_correct & ~all_correct).sum()),
            "oracle_accuracy": any_correct.mean()
        })

    for i, model_a in enumerate(available):

        for j in range(i + 1, len(available)):

            model_b = available[j]

            a = correctness[i]
            b = correctness[j]

            PAIR_ROWS.append({
                "dataset": dataset,
                "model_a": model_a,
                "model_b": model_b,
                "both_correct": int((a & b).sum()),
                "a_only_correct": int((a & ~b).sum()),
                "b_only_correct": int((~a & b).sum()),
                "both_wrong": int((~a & ~b).sum()),
                "prediction_disagreement":
                    float(
                        (predictions[i]
                         != predictions[j]).mean()
                    )
            })

ORACLE = save_table(
    "12b_10_classwise_oracle",
    ORACLE_ROWS
)

save_table(
    "12b_11_pairwise_complementarity",
    PAIR_ROWS
)

print(ORACLE.to_string(index=False))

# ================================================================
# STEP 250 — FIXED HIERARCHICAL ERROR DECOMPOSITION
# ================================================================

section("STEP 250 — HIERARCHICAL ERROR DECOMPOSITION")

# Diagnostic decomposition only.
# No new decision thresholds or external tuning.

HIERARCHY_ROWS = []

for dataset, cohort in DATA.items():

    y = cohort["labels"]

    for model in FOCUS:

        p = cohort["probabilities"][model]
        pred = p.argmax(1)

        true_polar = y != 1

        neutral_boundary_correct = (
            (pred == 1) == (y == 1)
        )

        # Forced binary polarity diagnosis:
        # remove neutral from the available decisions.

        forced_polarity = np.where(
            p[:, 0] >= p[:, 2], 0, 2
        )

        polar_correct = (
            forced_polarity[true_polar]
            == y[true_polar]
        )

        HIERARCHY_ROWS.append({
            "dataset": dataset,
            "model": model,
            "neutral_vs_polar_accuracy":
                neutral_boundary_correct.mean(),
            "neutral_vs_polar_macro_f1":
                f1_score(
                    y == 1,
                    pred == 1,
                    average="macro",
                    zero_division=0
                ),
            "forced_polarity_accuracy":
                polar_correct.mean(),
            "forced_polarity_macro_f1":
                f1_score(
                    y[true_polar],
                    forced_polarity[true_polar],
                    labels=[0, 2],
                    average="macro",
                    zero_division=0
                ),
            "true_polar_samples":
                int(true_polar.sum()),
            "neutral_boundary_errors":
                int((~neutral_boundary_correct).sum()),
            "forced_polarity_errors":
                int((~polar_correct).sum())
        })

HIERARCHY = save_table(
    "12b_12_hierarchical_diagnostics",
    HIERARCHY_ROWS
)

print(HIERARCHY.to_string(index=False))

# ================================================================
# STEP 251 — PUBLICATION-QUALITY FIGURES
# ================================================================

section("STEP 251 — PUBLICATION FIGURES")

ORDER = ["BECS", "SentNoB", "SentiGOLD"]

# Figure 1: Internal vs external macro-F1

fig, ax = plt.subplots(figsize=(9, 4.8))

x = np.arange(len(ORDER))
width = .19

for i, model in enumerate(FOCUS):

    values = [
        METRICS.loc[
            (METRICS.dataset == d)
            & (METRICS.model == model),
            "macro_f1"
        ].iloc[0]
        for d in ORDER
    ]

    ax.bar(
        x + (i - 1.5) * width,
        values,
        width,
        label=DISPLAY[model]
    )

ax.set_xticks(x, ORDER)
ax.set_ylabel("Macro-F1")
ax.set_ylim(0, 1)
ax.legend(
    frameon=False,
    ncol=2,
    fontsize=8
)

save_figure(
    fig,
    "12b_01_cross_dataset_performance",
    "Internal and external macro-F1 of fixed systems."
)

# Figure 2: Class-specific domain shift

fig, ax = plt.subplots(figsize=(8, 4.8))

for i, label in enumerate(LABELS):

    values = [
        CLASSWISE.loc[
            (CLASSWISE.dataset == d)
            & (
                CLASSWISE.model
                == "proposed_prototype_family"
            )
            & (CLASSWISE["class"] == label),
            "f1-score"
        ].iloc[0]
        for d in ORDER
    ]

    ax.plot(
        ORDER, values,
        marker="o",
        linewidth=2,
        color=COLORS[i],
        label=label
    )

ax.set_ylabel("Class-specific F1")
ax.set_ylim(0, 1)
ax.legend(frameon=False)
ax.grid(axis="y", alpha=.2)

save_figure(
    fig,
    "12b_02_classwise_domain_shift",
    "Class-specific degradation across datasets."
)

# Figure 3: Error composition

fig, ax = plt.subplots(figsize=(8, 4.8))

subset = NEUTRAL[
    NEUTRAL.model == "proposed_prototype_family"
].set_index("dataset").loc[ORDER]

bottom = np.zeros(3)

for column, label, color in [
    ("false_neutral", "False neutral", "#4477AA"),
    ("missed_neutral", "Missed neutral", "#EEAA33"),
    ("polarity_reversal", "Polarity reversal", "#CC6677")
]:

    values = (
        subset[column] / subset.total_errors
    ).values

    ax.bar(
        ORDER, values,
        bottom=bottom,
        label=label,
        color=color
    )

    bottom += values

ax.set_ylabel("Fraction of classification errors")
ax.set_ylim(0, 1)
ax.legend(frameon=False, fontsize=9)

save_figure(
    fig,
    "12b_03_neutral_error_composition",
    "Decomposition of classification errors into "
    "false-neutral, missed-neutral and polarity reversal."
)

# Figure 4: True vs predicted neutral prevalence

fig, ax = plt.subplots(figsize=(8, 4.8))

ax.bar(
    x - .18,
    subset.true_neutral_prevalence,
    .36,
    label="True neutral prevalence"
)

ax.bar(
    x + .18,
    subset.predicted_neutral_prevalence,
    .36,
    label="Predicted neutral prevalence"
)

ax.set_xticks(x, ORDER)
ax.set_ylabel("Proportion of samples")
ax.set_ylim(0, 1)
ax.legend(frameon=False)

save_figure(
    fig,
    "12b_04_neutral_prevalence",
    "True and predicted neutral-class proportions."
)

# Figure 5–7: Confusion matrices

for dataset in ORDER:

    cohort = DATA[dataset]

    y = cohort["labels"]

    pred = cohort["probabilities"][
        "proposed_prototype_family"
    ].argmax(1)

    cm = confusion_matrix(
        y, pred,
        labels=CLASS_IDS,
        normalize="true"
    )

    fig, ax = plt.subplots(figsize=(5.4, 4.7))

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

    ax.set_xticks(range(3), LABELS)
    ax.set_yticks(range(3), LABELS)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")

    fig.colorbar(image, ax=ax, fraction=.046)

    save_figure(
        fig,
        f"12b_confusion_{dataset.lower()}",
        f"Row-normalized confusion matrix on {dataset}."
    )

# Figure 8: Calibration shift

fig, ax = plt.subplots(figsize=(9, 4.8))

for i, model in enumerate(FOCUS):

    values = [
        CALIBRATION.loc[
            (CALIBRATION.dataset == d)
            & (CALIBRATION.model == model)
            & (CALIBRATION.group == "all"),
            "ece"
        ].iloc[0]
        for d in ORDER
    ]

    ax.bar(
        x + (i - 1.5) * width,
        values,
        width,
        label=DISPLAY[model]
    )

ax.set_xticks(x, ORDER)
ax.set_ylabel("Expected calibration error")
ax.legend(frameon=False, fontsize=8, ncol=2)

save_figure(
    fig,
    "12b_08_calibration_shift",
    "Calibration degradation under dataset shift."
)

# Figure 9: Classwise oracle complementarity

fig, ax = plt.subplots(figsize=(8, 4.8))

for i, label in enumerate(LABELS):

    values = [
        ORACLE.loc[
            (ORACLE.dataset == d)
            & (ORACLE["class"] == label),
            "oracle_accuracy"
        ].iloc[0]
        for d in ORDER
    ]

    ax.bar(
        x + (i - 1) * .24,
        values,
        .24,
        label=label,
        color=COLORS[i]
    )

ax.set_xticks(x, ORDER)
ax.set_ylabel("Oracle accuracy")
ax.set_ylim(0, 1)
ax.legend(frameon=False)

save_figure(
    fig,
    "12b_09_classwise_oracle",
    "Classwise upper bound from model complementarity; "
    "oracle selection is not a deployable model."
)

# Figure 10: Neutral boundary vs polarity

fig, ax = plt.subplots(figsize=(8, 4.8))

h = HIERARCHY[
    HIERARCHY.model == "proposed_prototype_family"
].set_index("dataset").loc[ORDER]

ax.bar(
    x - .18,
    h.neutral_vs_polar_macro_f1,
    .36,
    label="Neutral vs polar"
)

ax.bar(
    x + .18,
    h.forced_polarity_macro_f1,
    .36,
    label="Negative vs positive"
)

ax.set_xticks(x, ORDER)
ax.set_ylabel("Binary macro-F1")
ax.set_ylim(0, 1)
ax.legend(frameon=False)

save_figure(
    fig,
    "12b_10_hierarchical_diagnostics",
    "Diagnostic comparison of neutral-boundary and "
    "forced polarity discrimination."
)

FIGURE_MANIFEST = save_table(
    "12b_13_figure_manifest",
    FIGURE_RECORDS
)

# ================================================================
# STEP 252 — SCIENTIFIC DECISION REPORT
# ================================================================

section("STEP 252 — SCIENTIFIC DECISION REPORT")

DECISIONS = []

for dataset in ORDER:

    n = NEUTRAL.loc[
        (NEUTRAL.dataset == dataset)
        & (
            NEUTRAL.model
            == "proposed_prototype_family"
        )
    ].iloc[0]

    h = HIERARCHY.loc[
        (HIERARCHY.dataset == dataset)
        & (
            HIERARCHY.model
            == "proposed_prototype_family"
        )
    ].iloc[0]

    DECISIONS.append({
        "dataset": dataset,
        "neutral_error_fraction":
            float(n.neutral_error_fraction),
        "false_neutral": int(n.false_neutral),
        "missed_neutral": int(n.missed_neutral),
        "polarity_reversal":
            int(n.polarity_reversal),
        "dominant_neutral_error":
            "false_neutral"
            if n.false_neutral > n.missed_neutral
            else "missed_neutral"
            if n.missed_neutral > n.false_neutral
            else "equal",
        "neutral_boundary_macro_f1":
            float(h.neutral_vs_polar_macro_f1),
        "forced_polarity_macro_f1":
            float(h.forced_polarity_macro_f1)
    })

DECISION_TABLE = save_table(
    "12b_14_scientific_decisions",
    DECISIONS
)

print(DECISION_TABLE.to_string(index=False))

SUMMARY = {
    "stage": "12B",
    "datasets": {
        d: len(c["labels"])
        for d, c in DATA.items()
    },
    "external_systems_per_dataset": 14,
    "historical_results_reproduced": True,
    "new_training": False,
    "new_gpu_inference": False,
    "internal_test_tuning": False,
    "external_threshold_tuning": False,
    "external_data_role": "diagnostic",
    "architectural_superiority_established": False,
    "architectural_novelty_verified": False,
    "new_figures": len(
        FIGURE_MANIFEST.figure.unique()
    ),
    "new_figure_files": len(FIGURE_MANIFEST),
    "diagnostic_findings": DECISIONS,
    "limitations": [
        "Prediction-level diagnostics cannot establish "
        "the semantic cause of neutral-class errors.",
        "Different dataset annotation policies may "
        "contribute to measured domain shift.",
        "Oracle performance uses ground truth and is "
        "not deployable performance.",
        "Opened external cohorts cannot provide "
        "untouched confirmation for a method designed "
        "using these diagnostic findings."
    ],
    "manual_saving_required": False,
    "google_drive_used": False,
    "runtime_minutes": (
        time.time() - START
    ) / 60
}

(AUDIT / "stage12b_summary.json").write_text(
    json.dumps(
        SUMMARY,
        indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)

# Preserve complete executable source.

history = get_ipython().user_ns.get("In", [])

sources = [
    cell for cell in history
    if "STAGE 12B — NEUTRAL-CLASS FAILURE" in cell
    and "STEP 254" in cell
    and len(cell) > 10000
]

assert sources, "Complete source unavailable."

source = globals().get("STAGE12B_CORRECTED_SOURCE", sources[-1])

assert TOKEN not in source

(ROOT / "stage12b_complete.py").write_text(
    source,
    encoding="utf-8"
)

# ================================================================
# STEP 253 — PERMANENT PRIVATE ARTIFACT BACKUP
# ================================================================

section("STEP 253 — PRIVATE ARTIFACT BACKUP")

archive = WORK / "sentiment_stage12b_archive.zip"

with zipfile.ZipFile(
    archive,
    "w",
    compression=zipfile.ZIP_DEFLATED
) as z:

    for path in ROOT.rglob("*"):

        if (
            path.is_file()
            and RECOVERED not in path.parents
        ):

            z.write(
                path,
                path.relative_to(ROOT)
            )

with zipfile.ZipFile(archive) as z:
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
            "name": "Stage 12B Neutral Failure Analysis",
            "body": (
                "Locked prediction-level diagnostics. "
                "No training or external threshold tuning."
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

    existing = release_assets(NEW_TAG)

    matches = [
        a for a in existing
        if a["name"] == name
    ]

    if matches:

        asset = matches[0]

    else:

        upload_url = release[
            "upload_url"
        ].split("{")[0]

        with open(path, "rb") as f:

            response = SESSION.post(
                upload_url,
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
    assert remote.get("digest") == f"sha256:{digest}"

    print("Remote verified:", name)

    return {
        "name": name,
        "sha256": digest,
        "size_bytes": path.stat().st_size,
        "asset_id": remote["id"],
        "remote_verified": True
    }

remote_record = upload_verified(archive)

# ================================================================
# STEP 254 — PUBLIC GITHUB SYNCHRONIZATION
# ================================================================

section("STEP 254 — PUBLIC GITHUB SYNCHRONIZATION")

REPO = WORK / "sentiment_stage12b_github"

# Use temporary process-level Git authentication.
# Token is not written into the repository URL.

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
        text=True,
        capture_output=True
    )

    if result.returncode != 0:

        message = (
            result.stderr + result.stdout
        ).replace(TOKEN, "[REDACTED]").replace(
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

    git("pull", "--ff-only", cwd=REPO)

git(
    "merge-base", "--is-ancestor",
    PREVIOUS_COMMIT, "HEAD",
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

import shutil

BACKUP = REPO / "research_stage12b"
BACKUP.mkdir(exist_ok=True)

for folder in [TABLES, FIGURES, AUDIT]:

    shutil.copytree(
        folder,
        BACKUP / folder.name,
        dirs_exist_ok=True
    )

shutil.copy2(
    ROOT / "stage12b_complete.py",
    BACKUP / "stage12b_complete.py"
)

(BACKUP / "remote_archive_manifest.json").write_text(
    json.dumps(
        remote_record,
        indent=2
    ),
    encoding="utf-8"
)

# Verify every new figure copied byte-for-byte.

for record in FIGURE_RECORDS:

    target = BACKUP / record["path"]

    assert target.exists()
    assert sha256(target) == record["sha256"]

git(
    "add",
    "research_stage12b",
    cwd=REPO
)

if git(
    "status",
    "--porcelain",
    "--",
    "research_stage12b",
    cwd=REPO
):

    git(
        "commit",
        "-m",
        "Stage 12B: neutral-class domain shift diagnostics",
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
# FINAL REPORT
# ================================================================

section("FINAL STAGE 12B RESEARCH REPORT")

print("\nCLASSWISE DOMAIN SHIFT")

print(
    SHIFT[
        SHIFT.model == "proposed_prototype_family"
    ].to_string(index=False)
)

print("\nNEUTRAL ERROR DECOMPOSITION")

print(
    NEUTRAL[
        NEUTRAL.model.isin(FOCUS)
    ].to_string(index=False)
)

print("\nHIERARCHICAL DIAGNOSTICS")

print(
    HIERARCHY.to_string(index=False)
)

print("\nCLASSWISE ORACLE")

print(
    ORACLE.to_string(index=False)
)

print("\nSCIENTIFIC DECISIONS")

print(
    DECISION_TABLE.to_string(index=False)
)

SUMMARY.update({
    "github_synchronized": True,
    "final_public_commit": local_head,
    "private_release": release["html_url"],
    "private_archive_verified": True,
    "github_image_inventory": inventory,
    "runtime_minutes": (
        time.time() - START
    ) / 60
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
print("Final public commit:", local_head)
print("Private release:", release["html_url"])
print("GitHub synchronized: True")
print("Manual saving required: NO")
print("New training: NO")
print("GPU inference: NO")

section("STAGE 12B COMPLETE")