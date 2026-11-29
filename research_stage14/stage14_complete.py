# ================================================================
# STAGE 14 — FINAL CSE-NET RECOVERY AND RESEARCH DECISION
# STEPS 281–290
# CPU ONLY | NO RETRAINING | NO GOOGLE DRIVE
# ================================================================

import os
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

from scipy.stats import binomtest
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    log_loss
)

START14 = time.time()

def section(title):
    print("\n" + "=" * 90)
    print(title)
    print("=" * 90)

WORK = Path("/kaggle/working")
ROOT = WORK / "sentiment_research_stage14"

REC = ROOT / "recovered"
TABLES = ROOT / "tables"
AUDIT = ROOT / "audit"
FIGURES = ROOT / "figures"
PRED = ROOT / "private_predictions"

for p in [REC, TABLES, AUDIT, FIGURES, PRED]:
    p.mkdir(parents=True, exist_ok=True)

for fmt in ["png", "pdf", "svg"]:
    (FIGURES / fmt).mkdir(exist_ok=True)

OWNER = "ankita6876"
PUBLIC_REPO = "bangla-sentiment-research"
PRIVATE_REPO = "bangla-sentiment-research-artifacts"

BRANCH = "research/reconstruction-20261127-080232"

OLD_TAG = "stage13-csenet-training-v1"
NEW_TAG = "stage14-csenet-final-development-v1"

PREVIOUS_COMMIT = (
    "01fc8b6c75e4d2610a460c70fd3234e532b6d5ef"
)

LABELS = ["Negative", "Neutral", "Positive"]
SEEDS = [42, 123, 2026]
B = 5000

EXPECTED = [
    "standard_seed42",
    "matched_control_seed42",
    "evidence_only_seed42",
    "full_seed42",
    "matched_control_seed123",
    "full_seed123",
    "matched_control_seed2026",
    "full_seed2026"
]

def sha256(path):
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
            obj, indent=2,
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

# ================================================================
# STEP 281 — GITHUB CONNECTION
# ================================================================

section("STEP 281 — VERIFIED GITHUB CONNECTION")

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
PUBAPI = f"{API}/repos/{OWNER}/{PUBLIC_REPO}"
PRIVAPI = f"{API}/repos/{OWNER}/{PRIVATE_REPO}"

def api(method, url, **kwargs):
    response = SESSION.request(
        method, url,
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
    "GET", PRIVAPI
).json()["private"]

api(
    "GET",
    f"{PUBAPI}/commits/{PREVIOUS_COMMIT}"
)

print("Authentication: PASS")
print("Private artifact vault: VERIFIED")
print("Previous research commit: VERIFIED")

def assets(tag):
    release = api(
        "GET",
        f"{PRIVAPI}/releases/tags/{tag}"
    ).json()

    result = []
    page = 1

    while True:
        batch = api(
            "GET",
            f"{PRIVAPI}/releases/"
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

def download(asset, destination=None):
    path = (
        Path(destination)
        if destination
        else REC / asset["name"]
    )

    expected = asset.get("digest", "")

    assert expected.startswith("sha256:")
    expected = expected.split(":", 1)[1]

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

OLD_ASSETS = assets(OLD_TAG)

print("Stage 13 remote assets:", len(OLD_ASSETS))

# ================================================================
# STEP 282 — TRAINING COMPLETION AUDIT
# ================================================================

section("STEP 282 — TRAINING COMPLETION AUDIT")

RUNS = {}
MISSING = []

for name in EXPECTED:

    matches = [
        a for a in OLD_ASSETS
        if a["name"].startswith(
            name + "_completed_"
        )
        and a["name"].endswith(".json")
    ]

    if not matches:
        MISSING.append(name)
        print(name, "| NOT COMPLETED")
        continue

    records = []

    for asset in matches:
        path = download(asset)
        metadata = json.loads(path.read_text())

        if metadata.get("name") != name:
            continue

        records.append(metadata)

    assert records, name

    signatures = {
        (
            r["configuration_sha256"],
            r["checkpoint_sha256"],
            r["prediction_sha256"]
        )
        for r in records
    }

    assert len(signatures) == 1, (
        "Multiple incompatible runs found",
        name
    )

    RUNS[name] = records[0]

    print(
        name,
        "| COMPLETE | F1:",
        RUNS[name]["metrics"]["macro_f1"]
    )

print("\nCompleted:", len(RUNS), "/", len(EXPECTED))

if MISSING:
    print("Missing runs:", MISSING)
    raise RuntimeError(
        "Stage 13 is incomplete. "
        "Rerun the identical Stage 13 cell "
        "to resume missing training runs. "
        "Completed runs will be recovered."
    )

CONFIG_HASHES = {
    r["configuration_sha256"]
    for r in RUNS.values()
}

SOURCE_HASHES = {
    r["source_sha256"]
    for r in RUNS.values()
}

assert len(CONFIG_HASHES) == 1
assert len(SOURCE_HASHES) == 1

print("Configuration consistency: PASS")
print("Source consistency: PASS")

# ================================================================
# STEP 283 — CHECKPOINT AND PREDICTION VERIFICATION
# ================================================================

section("STEP 283 — CHECKPOINT INTEGRITY AUDIT")

PROBS = {}
INVENTORY = []

IDS = None
Y = None
GROUPS = None

for name, record in RUNS.items():

    checkpoint_matches = [
        a for a in OLD_ASSETS
        if a.get("digest")
        == "sha256:" + record["checkpoint_sha256"]
        and a["name"].startswith(name + "_")
        and a["name"].endswith(".pt")
    ]

    prediction_matches = [
        a for a in OLD_ASSETS
        if a.get("digest")
        == "sha256:" + record["prediction_sha256"]
        and a["name"].startswith(name + "_")
        and a["name"].endswith(".npz")
    ]

    assert len(checkpoint_matches) == 1, name
    assert len(prediction_matches) == 1, name

    checkpoint = checkpoint_matches[0]

    assert (
        checkpoint["size"]
        == record["checkpoint_size_bytes"]
    )

    path = download(prediction_matches[0])

    with np.load(
        path, allow_pickle=False
    ) as z:

        ids = z["sample_id"].astype(str)
        labels = z["labels"].astype(np.int64)
        groups = z["group_id"].astype(str)
        probabilities = z["probabilities"].astype(
            np.float64
        )

    if IDS is None:
        IDS = ids
        Y = labels
        GROUPS = groups

    assert np.array_equal(ids, IDS)
    assert np.array_equal(labels, Y)
    assert np.array_equal(groups, GROUPS)

    assert probabilities.shape == (1840, 3)
    assert np.isfinite(probabilities).all()
    assert (probabilities >= 0).all()

    assert np.allclose(
        probabilities.sum(1), 1,
        atol=1e-6
    )

    reproduced = f1_score(
        Y,
        probabilities.argmax(1),
        labels=[0, 1, 2],
        average="macro",
        zero_division=0
    )

    assert abs(
        reproduced
        - record["metrics"]["macro_f1"]
    ) < 1e-9

    PROBS[name] = probabilities

    INVENTORY.append({
        "system": name,
        "checkpoint_asset": checkpoint["name"],
        "checkpoint_sha256":
            record["checkpoint_sha256"],
        "checkpoint_size_bytes":
            checkpoint["size"],
        "prediction_sha256":
            record["prediction_sha256"],
        "parameters":
            record["total_parameters"],
        "best_epoch":
            record["best_epoch"],
        "archived_macro_f1":
            record["metrics"]["macro_f1"],
        "recomputed_macro_f1": reproduced,
        "remote_checkpoint_metadata_verified": True,
        "prediction_bytes_verified": True,
        "fresh_gpu_inference": False
    })

assert len(np.unique(IDS)) == 1840

save_table(
    "14_01_checkpoint_inventory",
    INVENTORY
)

print("All eight archived runs verified.")
print("Validation samples:", len(Y))

# Verify exact locked validation membership.

package_assets = assets(
    "stage6b-locked-baselines-v1"
)

package_matches = [
    a for a in package_assets
    if a["name"] ==
    "stage6b_reproducibility_package.zip"
]

assert len(package_matches) == 1

package_path = download(
    package_matches[0]
)

with zipfile.ZipFile(package_path) as z:

    members = [
        n for n in z.namelist()
        if n.endswith("seed42_val.csv")
    ]

    assert len(members) == 1

    membership = pd.read_csv(
        io.BytesIO(z.read(members[0])),
        dtype={
            "sample_id": str,
            "group_id": str
        }
    ).sort_values("partition_order")

assert np.array_equal(
    IDS,
    membership.sample_id.to_numpy(dtype=str)
)

assert np.array_equal(
    GROUPS,
    membership.group_id.to_numpy(dtype=str)
)

assert np.array_equal(
    Y,
    membership.Label.map({
        "Negative": 0,
        "Neutral": 1,
        "Positive": 2
    }).to_numpy()
)

print("Exact validation membership: PASS")

# ================================================================
# STEP 284 — THREE-SEED ENSEMBLES
# ================================================================

section("STEP 284 — ENSEMBLE CONSTRUCTION")

for mode in ["matched_control", "full"]:

    PROBS[f"{mode}_ensemble"] = np.mean(
        [
            PROBS[f"{mode}_seed{s}"]
            for s in SEEDS
        ],
        axis=0
    )

for seed in SEEDS:

    assert (
        RUNS[f"full_seed{seed}"][
            "total_parameters"
        ]
        ==
        RUNS[f"matched_control_seed{seed}"][
            "total_parameters"
        ]
    )

print("Exact parameter matching: PASS")

# Recover historical predictions, not merely scores.

historical_assets = assets(
    "stage7c-specialist-discovery-v1"
)

historical_matches = [
    a for a in historical_assets
    if a["name"].startswith(
        "sentiment_stage7c_private_"
    )
    and a["name"].endswith(".zip")
]

assert len(historical_matches) == 1

historical_zip = download(
    historical_matches[0]
)

with zipfile.ZipFile(historical_zip) as z:

    matches = [
        n for n in z.namelist()
        if n.endswith(
            "stage7c_aligned_15_models.npz"
        )
    ]

    assert len(matches) == 1

    historical_bytes = z.read(matches[0])

with np.load(
    io.BytesIO(historical_bytes),
    allow_pickle=False
) as z:

    historical_ids = z["sample_id"].astype(str)
    historical_y = z["labels"].astype(int)

    assert np.array_equal(
        historical_ids, IDS
    )

    assert np.array_equal(
        historical_y, Y
    )

    PROBS["historical_prototype_family"] = (
        z["ensemble_prototype_family"]
        .astype(np.float64)
    )

    historical_names = z["model_names"].astype(str)

    historical_probs = z["probabilities"]

    print(
        "Historical model names:",
        historical_names.tolist()
    )

assert abs(
    f1_score(
        Y,
        PROBS[
            "historical_prototype_family"
        ].argmax(1),
        average="macro"
    )
    - .8287035909704495
) < 1e-8

# Recover locked BanglaBERT validation logits.

with zipfile.ZipFile(package_path) as z:

    matches = [
        n for n in z.namelist()
        if n.endswith("BanglaBERT_val.npz")
    ]

    assert len(matches) == 1

    baseline_bytes = z.read(matches[0])

from scipy.special import softmax

with np.load(
    io.BytesIO(baseline_bytes),
    allow_pickle=False
) as z:

    assert np.array_equal(
        z["sample_id"].astype(str), IDS
    )

    assert np.array_equal(
        z["labels"].astype(int), Y
    )

    PROBS["locked_banglabert"] = softmax(
        z["logits"].astype(np.float64),
        axis=1
    )

assert abs(
    f1_score(
        Y,
        PROBS["locked_banglabert"].argmax(1),
        average="macro"
    )
    - .8159419852657895
) < 1e-8

print("Historical references: VERIFIED")

# ================================================================
# STEP 285 — COMPLETE PERFORMANCE COMPARISON
# ================================================================

section("STEP 285 — PERFORMANCE COMPARISON")

def metrics(p):

    pred = p.argmax(1)
    confidence = p.max(1)
    correct = pred == Y

    ece = 0.0

    edges = np.linspace(0, 1, 16)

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
            ece += mask.mean() * abs(
                correct[mask].mean()
                - confidence[mask].mean()
            )

    return {
        "accuracy": accuracy_score(Y, pred),
        "macro_f1": f1_score(
            Y, pred,
            labels=[0, 1, 2],
            average="macro",
            zero_division=0
        ),
        "macro_precision": precision_score(
            Y, pred,
            labels=[0, 1, 2],
            average="macro",
            zero_division=0
        ),
        "macro_recall": recall_score(
            Y, pred,
            labels=[0, 1, 2],
            average="macro",
            zero_division=0
        ),
        "weighted_f1": f1_score(
            Y, pred,
            average="weighted"
        ),
        "nll": log_loss(
            Y, p,
            labels=[0, 1, 2]
        ),
        "brier": np.mean(
            np.sum(
                (p - np.eye(3)[Y])**2,
                axis=1
            )
        ),
        "ece": ece
    }

METRICS = pd.DataFrame([
    {
        "system": name,
        **metrics(p)
    }
    for name, p in PROBS.items()
]).sort_values(
    "macro_f1",
    ascending=False
).reset_index(drop=True)

save_table(
    "14_02_validation_performance",
    METRICS
)

print(METRICS.to_string(index=False))

SEED_ROWS = []

for seed in SEEDS:

    a = metrics(
        PROBS[f"full_seed{seed}"]
    )["macro_f1"]

    b = metrics(
        PROBS[f"matched_control_seed{seed}"]
    )["macro_f1"]

    SEED_ROWS.append({
        "seed": seed,
        "csenet": a,
        "matched_control": b,
        "delta": a - b
    })

SEED_DF = save_table(
    "14_03_seedwise_comparison",
    SEED_ROWS
)

print("\nSEEDWISE RESULTS")
print(SEED_DF.to_string(index=False))

# ================================================================
# STEP 286 — PAIRED GROUP BOOTSTRAP
# ================================================================

section("STEP 286 — STATISTICAL COMPARISONS")

PAIRS = [
    (
        "full_ensemble",
        "matched_control_ensemble"
    ),
    (
        "full_ensemble",
        "historical_prototype_family"
    ),
    (
        "full_ensemble",
        "locked_banglabert"
    ),
    (
        "full_seed42",
        "standard_seed42"
    ),
    (
        "full_seed42",
        "evidence_only_seed42"
    )
]

unique_groups, group_index = np.unique(
    GROUPS,
    return_inverse=True
)

NG = len(unique_groups)

def group_cm(p):

    cm = np.zeros(
        (NG, 9),
        dtype=np.int64
    )

    np.add.at(
        cm,
        (
            group_index,
            3 * Y + p.argmax(1)
        ),
        1
    )

    return cm

def cm_f1(cm):

    cm = cm.reshape(-1, 3, 3)

    tp = np.diagonal(
        cm, axis1=1, axis2=2
    )

    denominator = (
        cm.sum(1) + cm.sum(2)
    )

    f = np.divide(
        2 * tp,
        denominator,
        out=np.zeros_like(
            tp, dtype=float
        ),
        where=denominator > 0
    )

    return f.mean(1)

required = sorted({
    name
    for pair in PAIRS
    for name in pair
})

GCM = {
    name: group_cm(PROBS[name])
    for name in required
}

RNG = np.random.default_rng(42)

BOOT = {
    f"{a}__vs__{b}": []
    for a, b in PAIRS
}

for start in range(0, B, 128):

    weights = RNG.multinomial(
        NG,
        np.full(NG, 1 / NG),
        size=min(128, B - start)
    )

    scores = {
        name: cm_f1(weights @ cm)
        for name, cm in GCM.items()
    }

    for a, b in PAIRS:

        BOOT[
            f"{a}__vs__{b}"
        ].append(
            scores[a] - scores[b]
        )

STAT_ROWS = []

for a, b in PAIRS:

    key = f"{a}__vs__{b}"

    distribution = np.concatenate(
        BOOT[key]
    )

    BOOT[key] = distribution

    pa = PROBS[a].argmax(1)
    pb = PROBS[b].argmax(1)

    gained = int(
        ((pa == Y) & (pb != Y)).sum()
    )

    lost = int(
        ((pa != Y) & (pb == Y)).sum()
    )

    pvalue = (
        binomtest(
            gained,
            gained + lost,
            p=.5
        ).pvalue
        if gained + lost else 1.0
    )

    STAT_ROWS.append({
        "candidate": a,
        "reference": b,
        "delta_macro_f1":
            metrics(PROBS[a])["macro_f1"]
            - metrics(PROBS[b])["macro_f1"],
        "ci_low": np.quantile(
            distribution, .025
        ),
        "ci_high": np.quantile(
            distribution, .975
        ),
        "gained": gained,
        "lost": lost,
        "mcnemar_p": pvalue
    })

STAT = pd.DataFrame(STAT_ROWS)

pvalues = STAT.mcnemar_p.to_numpy()
order = np.argsort(pvalues)
adjusted = np.empty_like(pvalues)

running = 0.0

for rank, index in enumerate(order):

    running = max(
        running,
        min(
            1.0,
            pvalues[index]
            * (len(pvalues) - rank)
        )
    )

    adjusted[index] = running

STAT["mcnemar_holm_p"] = adjusted

save_table(
    "14_04_paired_statistics",
    STAT
)

print(STAT.to_string(index=False))

np.savez_compressed(
    PRED / "stage14_bootstrap.npz",
    **BOOT
)

# ================================================================
# STEP 287 — NEUTRAL BOUNDARY AND CLASSWISE ANALYSIS
# ================================================================

section("STEP 287 — CLASSWISE ERROR ANALYSIS")

CLASS_ROWS = []
ERROR_ROWS = []

FOCUS = [
    "locked_banglabert",
    "historical_prototype_family",
    "matched_control_ensemble",
    "full_ensemble"
]

for name, p in PROBS.items():

    pred = p.argmax(1)

    cm = confusion_matrix(
        Y, pred,
        labels=[0, 1, 2]
    )

    f = f1_score(
        Y, pred,
        labels=[0, 1, 2],
        average=None,
        zero_division=0
    )

    for i, label in enumerate(LABELS):

        CLASS_ROWS.append({
            "system": name,
            "class": label,
            "support": int(cm[i].sum()),
            "f1": f[i],
            "precision":
                cm[i, i]
                / max(cm[:, i].sum(), 1),
            "recall":
                cm[i, i]
                / max(cm[i].sum(), 1)
        })

    false_neutral = int(
        ((Y != 1) & (pred == 1)).sum()
    )

    missed_neutral = int(
        ((Y == 1) & (pred != 1)).sum()
    )

    polarity_reversal = int(
        (
            ((Y == 0) & (pred == 2))
            | ((Y == 2) & (pred == 0))
        ).sum()
    )

    errors = int((Y != pred).sum())

    assert (
        false_neutral
        + missed_neutral
        + polarity_reversal
        == errors
    )

    ERROR_ROWS.append({
        "system": name,
        "errors": errors,
        "false_neutral": false_neutral,
        "missed_neutral": missed_neutral,
        "polarity_reversal":
            polarity_reversal,
        "neutral_related_error_fraction":
            (
                false_neutral + missed_neutral
            ) / max(errors, 1),
        "predicted_neutral_fraction":
            (pred == 1).mean()
    })

CLASS_DF = save_table(
    "14_05_classwise_performance",
    CLASS_ROWS
)

ERROR_DF = save_table(
    "14_06_error_decomposition",
    ERROR_ROWS
)

print(
    CLASS_DF[
        CLASS_DF.system.isin(FOCUS)
    ].to_string(index=False)
)

print(
    ERROR_DF[
        ERROR_DF.system.isin(FOCUS)
    ].to_string(index=False)
)

# ================================================================
# STEP 288 — PUBLICATION FIGURES
# ================================================================

section("STEP 288 — PUBLICATION FIGURES")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "svg.fonttype": "none"
})

FIG_MANIFEST = []

def save_figure(fig, name, caption):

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

        FIG_MANIFEST.append({
            "figure": name,
            "format": fmt,
            "path": str(
                path.relative_to(ROOT)
            ),
            "sha256": sha256(path),
            "caption": caption
        })

    plt.show()
    plt.close(fig)

DISPLAY = {
    "locked_banglabert":
        "Locked BanglaBERT",
    "historical_prototype_family":
        "Historical prototype ensemble",
    "matched_control_ensemble":
        "Matched control",
    "full_ensemble":
        "CSE-Net"
}

# Figure 1 — Overall comparison

fig, ax = plt.subplots(figsize=(8, 4.8))

scores = [
    metrics(PROBS[n])["macro_f1"]
    for n in FOCUS
]

ax.barh(
    [DISPLAY[n] for n in FOCUS],
    scores,
    color=[
        "#8495AD",
        "#D69A45",
        "#6488B5",
        "#469A78"
    ]
)

ax.invert_yaxis()
ax.set_xlim(0, 1)
ax.set_xlabel("Validation macro-F1")

for i, v in enumerate(scores):
    ax.text(v + .008, i, f"{v:.4f}", va="center")

save_figure(
    fig,
    "14_01_final_model_comparison",
    "Validation comparison against locked "
    "and historical development references."
)

# Figure 2 — Seed consistency

fig, ax = plt.subplots(figsize=(7, 4.5))

ax.plot(
    range(3),
    SEED_DF.matched_control,
    marker="o",
    label="Matched control"
)

ax.plot(
    range(3),
    SEED_DF.csenet,
    marker="o",
    label="CSE-Net"
)

ax.set_xticks(
    range(3),
    SEED_DF.seed.astype(str)
)

ax.set_xlabel("Training seed")
ax.set_ylabel("Validation macro-F1")
ax.legend(frameon=False)

save_figure(
    fig,
    "14_02_seed_consistency",
    "Performance across three training seeds."
)

# Figure 3 — Classwise performance

fig, ax = plt.subplots(figsize=(9, 5))

x = np.arange(3)
width = .19

for i, name in enumerate(FOCUS):

    values = (
        CLASS_DF[
            CLASS_DF.system == name
        ].set_index("class")
        .loc[LABELS, "f1"]
    )

    ax.bar(
        x + (i - 1.5) * width,
        values,
        width,
        label=DISPLAY[name]
    )

ax.set_xticks(x, LABELS)
ax.set_ylim(0, 1)
ax.set_ylabel("Class F1")
ax.legend(frameon=False, fontsize=8)

save_figure(
    fig,
    "14_03_classwise_comparison",
    "Class-specific F1 comparison."
)

# Figure 4 — Error decomposition

fig, ax = plt.subplots(figsize=(9, 5))

sub = ERROR_DF.set_index(
    "system"
).loc[FOCUS]

x = np.arange(len(FOCUS))
bottom = np.zeros(len(FOCUS))

for column, label, color in [
    ("false_neutral", "False neutral", "#D69A45"),
    ("missed_neutral", "Missed neutral", "#6488B5"),
    ("polarity_reversal", "Polarity reversal", "#BB6666")
]:

    values = sub[column].to_numpy()

    ax.bar(
        x, values,
        bottom=bottom,
        label=label,
        color=color
    )

    bottom += values

ax.set_xticks(
    x,
    [
        "BanglaBERT",
        "Prototype",
        "Control",
        "CSE-Net"
    ]
)

ax.set_ylabel("Number of errors")
ax.legend(frameon=False)

save_figure(
    fig,
    "14_04_error_decomposition",
    "Neutral-boundary and polarity error counts."
)

# Figure 5 — Bootstrap confidence intervals

fig, ax = plt.subplots(figsize=(9, 5))

for i, row in STAT.iterrows():

    ax.plot(
        [row.ci_low, row.ci_high],
        [i, i],
        linewidth=2,
        color="#6488B5"
    )

    ax.scatter(
        row.delta_macro_f1,
        i,
        color="#263D55",
        zorder=3
    )

ax.axvline(
    0, linestyle="--",
    color="gray"
)

ax.set_yticks(
    range(len(STAT)),
    [
        "CSE ensemble vs matched ensemble",
        "CSE ensemble vs historical prototype",
        "CSE ensemble vs locked BanglaBERT",
        "CSE seed 42 vs standard",
        "CSE seed 42 vs evidence only"
    ]
)

ax.invert_yaxis()

ax.set_xlabel(
    "Macro-F1 difference (95% group-bootstrap CI)"
)

save_figure(
    fig,
    "14_05_statistical_comparison",
    "Paired validation effect sizes and "
    "95% group-bootstrap confidence intervals."
)

# Figures 6–7 — Confusion matrices

for name, suffix in [
    ("matched_control_ensemble", "control"),
    ("full_ensemble", "csenet")
]:

    cm = confusion_matrix(
        Y,
        PROBS[name].argmax(1),
        labels=[0, 1, 2]
    )

    cm = cm / cm.sum(1, keepdims=True)

    fig, ax = plt.subplots(figsize=(5.5, 4.8))

    im = ax.imshow(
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

    fig.colorbar(im, ax=ax)

    save_figure(
        fig,
        f"14_confusion_{suffix}",
        f"Row-normalized validation confusion "
        f"matrix for {name}."
    )

# Figure 8 — Reliability comparison

fig, ax = plt.subplots(figsize=(6, 5))

ax.plot(
    [0, 1], [0, 1],
    "--", color="gray"
)

for name in FOCUS:

    p = PROBS[name]
    conf = p.max(1)
    correct = p.argmax(1) == Y

    points = []

    edges = np.linspace(0, 1, 11)

    for lo, hi in zip(
        edges[:-1], edges[1:]
    ):

        mask = (
            (conf >= lo)
            & (
                conf <= hi
                if hi == 1
                else conf < hi
            )
        )

        if mask.any():
            points.append([
                conf[mask].mean(),
                correct[mask].mean()
            ])

    points = np.asarray(points)

    ax.plot(
        points[:, 0],
        points[:, 1],
        marker="o",
        label=DISPLAY[name]
    )

ax.set_xlim(0, 1)
ax.set_ylim(0, 1)

ax.set_xlabel("Mean confidence")
ax.set_ylabel("Observed accuracy")
ax.legend(frameon=False, fontsize=8)

save_figure(
    fig,
    "14_08_reliability",
    "Validation reliability comparison."
)

save_table(
    "14_07_figure_manifest",
    FIG_MANIFEST
)

# ================================================================
# STEP 289 — FINAL RESEARCH DECISION
# ================================================================

section("STEP 289 — FINAL DEVELOPMENT DECISION")

full = metrics(
    PROBS["full_ensemble"]
)["macro_f1"]

control = metrics(
    PROBS["matched_control_ensemble"]
)["macro_f1"]

historical = metrics(
    PROBS["historical_prototype_family"]
)["macro_f1"]

primary = STAT.iloc[0]
historical_comparison = STAT.iloc[1]

all_seeds_positive = bool(
    (SEED_DF.delta > 0).all()
)

if (
    primary.ci_low > 0
    and historical_comparison.ci_low > 0
    and all_seeds_positive
):

    DECISION = (
        "PROMISING DEVELOPMENT CANDIDATE — "
        "INDEPENDENT CONFIRMATION REQUIRED"
    )

elif full > control:

    DECISION = (
        "POSITIVE DEVELOPMENT TREND — "
        "SUPERIORITY NOT ESTABLISHED"
    )

else:

    DECISION = (
        "NO ADVANTAGE OVER MATCHED CONTROL"
    )

SUMMARY = {
    "stage": 14,
    "model": "CSE-Net",
    "completed_training_runs": len(RUNS),
    "validation_samples": len(Y),
    "csenet_ensemble_macro_f1": full,
    "matched_control_macro_f1": control,
    "historical_best_macro_f1": historical,
    "delta_vs_control": full - control,
    "delta_vs_historical": full - historical,
    "primary_ci": [
        float(primary.ci_low),
        float(primary.ci_high)
    ],
    "historical_comparison_ci": [
        float(historical_comparison.ci_low),
        float(historical_comparison.ci_high)
    ],
    "all_three_seed_deltas_positive":
        all_seeds_positive,
    "seedwise_results":
        SEED_DF.to_dict("records"),
    "decision": DECISION,
    "remote_checkpoint_metadata_verified": True,
    "prediction_bytes_verified": True,
    "fresh_checkpoint_inference": False,
    "new_training": False,
    "internal_test_access": False,
    "external_data_access": False,
    "architectural_novelty_verified": False,
    "independent_superiority_established": False,
    "new_figures": len({
        r["figure"] for r in FIG_MANIFEST
    }),
    "new_figure_files": len(FIG_MANIFEST),
    "limitations": [
        "Repeatedly examined validation cohort.",
        "Historical training recipes differ.",
        "Checkpoint remote metadata was verified; "
        "weights were not reloaded for inference.",
        "McNemar tests paired correctness, not macro-F1.",
        "Independent annotation and novelty "
        "verification remain pending."
    ]
}

save_json(
    AUDIT / "stage14_summary.json",
    SUMMARY
)

np.savez_compressed(
    PRED / "stage14_aligned_predictions.npz",
    sample_id=IDS.astype(str),
    labels=Y,
    group_id=GROUPS.astype(str),
    model_names=np.asarray(
        list(PROBS), dtype=str
    ),
    probabilities=np.stack(
        list(PROBS.values())
    )
)

print(json.dumps(
    SUMMARY,
    indent=2
))

# ================================================================
# STEP 290 — PERMANENT GITHUB BACKUP
# ================================================================

section("STEP 290 — PERMANENT GITHUB BACKUP")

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
            "name":
                "Stage 14 CSE-Net Final Development Audit",
            "draft": False,
            "prerelease": False
        }
    ).json()

else:

    response.raise_for_status()
    RELEASE = response.json()

REMOTE_MANIFEST = []

def upload(path):

    path = Path(path)

    digest = sha256(path)

    name = (
        f"{path.stem}_{digest[:12]}"
        f"{path.suffix}"
    )

    matches = [
        a for a in assets(NEW_TAG)
        if a["name"] == name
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
                timeout=900
            )

        response.raise_for_status()
        asset = response.json()

    remote = api(
        "GET",
        f"{PRIVAPI}/releases/assets/"
        f"{asset['id']}"
    ).json()

    assert remote["size"] == path.stat().st_size

    assert remote.get("digest") == (
        "sha256:" + digest
    )

    REMOTE_MANIFEST.append({
        "name": name,
        "asset_id": remote["id"],
        "sha256": digest,
        "size_bytes": remote["size"]
    })

    print("Remote verified:", name)

# Preserve exact executed source.

history = get_ipython().user_ns.get(
    "In", []
)

sources = [
    cell for cell in history
    if (
        "STAGE 14 — FINAL CSE-NET RECOVERY" in cell
        and "STEP 290" in cell
        and len(cell) > 10000
    )
]

assert sources

source = sources[-1]

assert TOKEN not in source

SOURCE_PATH = ROOT / "stage14_complete.py"

SOURCE_PATH.write_text(
    source,
    encoding="utf-8"
)

upload(SOURCE_PATH)

for path in PRED.glob("*.npz"):
    upload(path)

ARCHIVE = WORK / "sentiment_stage14_private.zip"

with zipfile.ZipFile(
    ARCHIVE,
    "w",
    compression=zipfile.ZIP_DEFLATED
) as z:

    for folder in [
        TABLES, AUDIT, FIGURES, PRED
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
    assert z.testzip() is None

upload(ARCHIVE)

save_json(
    AUDIT / "stage14_remote_manifest.json",
    REMOTE_MANIFEST
)

upload(
    AUDIT / "stage14_remote_manifest.json"
)

# Public repository: aggregate results only.

REPO = WORK / "sentiment_stage14_github"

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

BACKUP = REPO / "research_stage14"

BACKUP.mkdir(exist_ok=True)

for folder in [
    TABLES, AUDIT, FIGURES
]:

    shutil.copytree(
        folder,
        BACKUP / folder.name,
        dirs_exist_ok=True
    )

shutil.copy2(
    SOURCE_PATH,
    BACKUP / SOURCE_PATH.name
)

git(
    "add",
    "research_stage14",
    cwd=REPO
)

if git(
    "status", "--porcelain",
    "--", "research_stage14",
    cwd=REPO
):

    git(
        "commit", "-m",
        "Stage 14: final CSE-Net development "
        "audit and statistical evaluation",
        cwd=REPO
    )

git(
    "push", "origin",
    f"HEAD:{BRANCH}",
    cwd=REPO
)

LOCAL = git(
    "rev-parse", "HEAD",
    cwd=REPO
)

REMOTE = git(
    "ls-remote", "origin",
    f"refs/heads/{BRANCH}",
    cwd=REPO
).split()[0]

assert LOCAL == REMOTE

for record in FIG_MANIFEST:

    path = BACKUP / record["path"]

    assert path.exists()
    assert sha256(path) == record["sha256"]

tracked = git(
    "ls-files",
    cwd=REPO
).splitlines()

IMAGE_INVENTORY = {
    fmt: sum(
        p.lower().endswith("." + fmt)
        for p in tracked
    )
    for fmt in ["png", "pdf", "svg"]
}

SUMMARY.update({
    "github_synchronized": True,
    "final_public_commit": LOCAL,
    "private_release": RELEASE["html_url"],
    "private_assets_verified":
        len(REMOTE_MANIFEST),
    "github_image_inventory":
        IMAGE_INVENTORY,
    "manual_saving_required": False,
    "google_drive_used": False,
    "runtime_minutes":
        (time.time() - START14) / 60
})

# ================================================================
# FINAL REPORT
# ================================================================

section("FINAL STAGE 14 RESEARCH REPORT")

print("\nALL VALIDATION RESULTS")
print(METRICS.to_string(index=False))

print("\nMULTI-SEED COMPARISON")
print(SEED_DF.to_string(index=False))

print("\nPAIRED STATISTICAL COMPARISONS")
print(STAT.to_string(index=False))

print("\nCLASSWISE PERFORMANCE")
print(
    CLASS_DF[
        CLASS_DF.system.isin(FOCUS)
    ].to_string(index=False)
)

print("\nERROR DECOMPOSITION")
print(
    ERROR_DF[
        ERROR_DF.system.isin(FOCUS)
    ].to_string(index=False)
)

print("\nFINAL SUMMARY")
print(json.dumps(
    SUMMARY,
    indent=2
))

print("\nDecision:", DECISION)
print("Final commit:", LOCAL)
print("Private release:", RELEASE["html_url"])
print("GitHub image inventory:", IMAGE_INVENTORY)
print("GitHub synchronized: True")
print("Manual saving required: NO")
print("New GPU training: NO")

section("STAGE 14 COMPLETE")