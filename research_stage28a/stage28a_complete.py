# ================================================================
# STAGE 28A — BACKBONE RECOVERY AND COMPLEMENTARITY
# STEPS 386–395
# SINGLE CELL | NO GOOGLE DRIVE | AUTOMATIC GITHUB BACKUP
# ================================================================

import os
import gc
import re
import io
import json
import time
import shutil
import hashlib
import getpass
import zipfile
import requests
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

START28 = time.time()

WORK28 = Path("/kaggle/working")
ROOT28 = WORK28 / "sentiment_research_stage28a"
ROOT28.mkdir(parents=True, exist_ok=True)

REC28 = ROOT28 / "recovered"
REC28.mkdir(exist_ok=True)

OWNER28 = "ankita6876"
PUBLIC28 = "bangla-sentiment-research"
PRIVATE28 = "bangla-sentiment-research-artifacts"

BRANCH28 = "research/reconstruction-20261127-080232"
OLD_TAG28 = "stage27-alternative-backbone-screening-v1"
NEW_TAG28 = "stage28a-backbone-recovery-v1"

API28 = "https://api.github.com"
PRIV28 = f"{API28}/repos/{OWNER28}/{PRIVATE28}"
PUB28 = f"{API28}/repos/{OWNER28}/{PUBLIC28}"

def section28(title):
    print("\n" + "=" * 90)
    print(title)
    print("=" * 90)

def require28(condition, message):
    if not condition:
        raise RuntimeError(message)

def sha28(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()

section28("STEP 386 — ENVIRONMENT AND AUTHENTICATION")

require28(
    torch.cuda.is_available(),
    "Enable GPU before running this cell."
)

print("GPU:", torch.cuda.get_device_name(0))
print("PyTorch:", torch.__version__)

TOKEN28 = getpass.getpass(
    "Enter your working GitHub token: "
).strip()

SESSION28 = requests.Session()

SESSION28.headers.update({
    "Authorization": f"Bearer {TOKEN28}",
    "Accept": "application/vnd.github+json",
    "X-GitHub-Api-Version": "2022-11-28"
})

def api28(method, url, **kwargs):
    r = SESSION28.request(
        method, url, timeout=120, **kwargs
    )
    if not r.ok:
        raise RuntimeError(
            f"GitHub HTTP {r.status_code}: "
            + r.text[:400].replace(
                TOKEN28, "[REDACTED]"
            )
        )
    return r

api28("GET", f"{API28}/user")

require28(
    api28("GET", PRIV28).json()["private"],
    "Private repository verification failed."
)

def paginate28(url):
    result = []
    page = 1

    while True:
        batch = api28(
            "GET", url,
            params={"per_page": 100, "page": page}
        ).json()

        result.extend(batch)

        if len(batch) < 100:
            return result

        page += 1

OLD_RELEASE28 = api28(
    "GET",
    f"{PRIV28}/releases/tags/{OLD_TAG28}"
).json()

ASSETS28 = paginate28(
    f"{PRIV28}/releases/{OLD_RELEASE28['id']}/assets"
)

def recover28(prefix, suffix):

    matches = [
        a for a in ASSETS28
        if a["name"].startswith(prefix)
        and a["name"].endswith(suffix)
    ]

    require28(
        len(matches) == 1,
        f"Missing or ambiguous asset: {prefix}"
    )

    asset = matches[0]
    path = REC28 / asset["name"]

    expected = asset.get("digest", "")

    require28(
        expected.startswith("sha256:"),
        "Remote digest unavailable."
    )

    expected = expected.split(":", 1)[1]

    if not (
        path.exists()
        and sha28(path) == expected
    ):

        r = SESSION28.get(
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

        require28(
            sha28(tmp) == expected,
            "SHA256 mismatch."
        )

        tmp.replace(path)

    require28(
        path.stat().st_size == asset["size"],
        "Size mismatch."
    )

    print("Recovered and verified:", path.name)

    return path

# ================================================================
# STEP 387 — EXACT IMPLEMENTATION RECOVERY
# ================================================================

section28("STEP 387 — EXACT IMPLEMENTATION RECOVERY")

SOURCE28 = recover28(
    "stage27_complete_",
    ".py"
)

CONFIG28 = recover28(
    "stage27_config_",
    ".json"
)

ALIGNED28 = recover28(
    "stage27_aligned_predictions_",
    ".npz"
)

SUMMARY28 = recover28(
    "stage27_final_summary_",
    ".json"
)

PREVIOUS_SUMMARY28 = json.loads(
    SUMMARY28.read_text()
)

ORIGINAL_SOURCE28 = SOURCE28.read_text(
    encoding="utf-8"
)

require28(
    PREVIOUS_SUMMARY28["completed_models"] == 4,
    "Unexpected previous experiment state."
)

print(
    "Previous best ensemble:",
    PREVIOUS_SUMMARY28[
        "best_exploratory_ensemble_f1"
    ]
)

# ================================================================
# STEP 388 — REPAIR FP16 TRAINING
# ================================================================

section28("STEP 388 — REPAIR FP16 TRAINING")

# Recover only the original initialization,
# data recovery and training engine.
# Do not execute the old training loop.

STOP_MARKER28 = (
    '# STEP 382 — FIVE BACKBONE EXPERIMENTS'
)

require28(
    STOP_MARKER28 in ORIGINAL_SOURCE28,
    "Training-engine boundary not found."
)

ENGINE28 = ORIGINAL_SOURCE28.split(
    STOP_MARKER28, 1
)[0]

# Avoid re-entering the GitHub token.

OLD_TOKEN_BLOCK28 = '''TOKEN = getpass.getpass(
    "Enter your working GitHub token: "
).strip()'''

require28(
    OLD_TOKEN_BLOCK28 in ENGINE28,
    "Original authentication block changed."
)

ENGINE28 = ENGINE28.replace(
    OLD_TOKEN_BLOCK28,
    "TOKEN = TOKEN28",
    1
)

# Use a separate recovery workspace.

ENGINE28 = ENGINE28.replace(
    'WORK / "sentiment_research_stage27"',
    'WORK / "sentiment_research_stage28a_engine"',
    1
)

# Preserve the original Stage 27 release and
# completed checkpoint recovery mechanism.
# The repaired experiment will be identified
# separately in the Stage 28A archive.

OLD_MODEL_BLOCK28 = '''    if spec["gradient_checkpointing"]:
        model.gradient_checkpointing_enable()'''

NEW_MODEL_BLOCK28 = '''    # GradScaler requires FP32 trainable parameters.
    model = model.float()

    assert all(
        p.dtype == torch.float32
        for p in model.parameters()
        if p.requires_grad
    ), "Trainable parameters must be FP32."

    if spec["gradient_checkpointing"]:
        model.gradient_checkpointing_enable()'''

require28(
    OLD_MODEL_BLOCK28 in ENGINE28,
    "Model initialization block not found."
)

ENGINE28 = ENGINE28.replace(
    OLD_MODEL_BLOCK28,
    NEW_MODEL_BLOCK28,
    1
)

# Reduce evaluation memory requirements.

ENGINE28 = ENGINE28.replace(
    "range(0, len(YVA), 32)",
    "range(0, len(YVA), 16)"
)

ENGINE28 = ENGINE28.replace(
    "min(start+32, len(YVA))",
    "min(start+16, len(YVA))"
)

# Disable the old notebook-history source extraction.
# The original and patched sources are archived below.

SOURCE_START28 = ENGINE28.index(
    'history = get_ipython().user_ns.get("In", [])'
)

SOURCE_END28 = ENGINE28.index(
    "# STEP 381 — MATCHED TRAINING ENGINE"
)

ENGINE28 = (
    ENGINE28[:SOURCE_START28]
    + "\n"
    + ENGINE28[SOURCE_END28:]
)

PATCHED28 = ROOT28 / "stage28a_repaired_engine.py"

PATCHED28.write_text(
    ENGINE28,
    encoding="utf-8"
)

ENGINE_ROOT28 = (
    WORK28 / "sentiment_research_stage28a_engine"
)

(ENGINE_ROOT28 / "audit").mkdir(
    parents=True, exist_ok=True
)

shutil.copy2(
    CONFIG28,
    ENGINE_ROOT28 / "audit" / "stage27_config.json"
)

print("FP32 parameter repair: APPLIED")
print("FP16 autocast: RETAINED")
print("Original model revisions: RETAINED")
print("Original data partitions: RETAINED")

# ================================================================
# STEP 389 — RECOVER ORIGINAL TRAINING ENGINE
# ================================================================

section28("STEP 389 — TRAINING ENGINE RECOVERY")

exec(
    compile(
        ENGINE28,
        str(PATCHED28),
        "exec"
    ),
    globals()
)

require28(
    len(TRAIN) == 9204
    and len(VAL) == 1840,
    "Locked partition mismatch."
)

require28(
    CONFIG_HASH ==
    "5240106ca4f4cd2f4284ee9936036cfd9"
    "dcb16be9508bf18082b07957a805506",
    "Original protocol hash mismatch."
)

# Redirect newly uploaded artifacts to Stage 28A.
# Previously completed models remain untouched.

response28 = SESSION28.get(
    f"{PRIV28}/releases/tags/{NEW_TAG28}",
    timeout=60
)

if response28.status_code == 404:

    RELEASE28 = api28(
        "POST",
        f"{PRIV28}/releases",
        json={
            "tag_name": NEW_TAG28,
            "name": "Stage 28A Backbone Recovery",
            "draft": False,
            "prerelease": False
        }
    ).json()

else:

    response28.raise_for_status()
    RELEASE28 = response28.json()

RELEASE = RELEASE28
REMOTE = {}

upload(PATCHED28)
upload(CONFIG28)

# ================================================================
# STEP 390 — RECOVER FOUR COMPLETED PREDICTIONS
# ================================================================

section28("STEP 390 — COMPLETED MODEL RECOVERY")

with np.load(
    ALIGNED28,
    allow_pickle=False
) as archive28:

    require28(
        np.array_equal(
            archive28["sample_id"],
            VAL.sample_id.to_numpy(dtype=str)
        ),
        "Validation membership mismatch."
    )

    require28(
        np.array_equal(
            archive28["labels"], YVA
        ),
        "Validation label mismatch."
    )

    PROBS28 = {
        str(name): p.astype(np.float64)
        for name, p in zip(
            archive28["model_names"],
            archive28["probabilities"]
        )
    }

for name, p in PROBS28.items():

    PROBS28[name] = (
        p / p.sum(axis=1, keepdims=True)
    )

    print(
        name,
        "recovered macro-F1:",
        metrics(YVA, PROBS28[name])["macro_f1"]
    )

require28(
    len(PROBS28) == 4,
    "Expected four completed models."
)

print("Repeated training runs: 0")

# ================================================================
# STEP 391 — REPAIRED mDeBERTa EXPERIMENT
# ================================================================

section28("STEP 391 — REPAIRED mDeBERTa TRAINING")

gc.collect()
torch.cuda.empty_cache()

REPAIR_FAILURE28 = None
REPAIRED_META28 = None

try:

    REPAIRED_META28 = train_model(
        "mDeBERTa",
        SPECS["mDeBERTa"]
    )

    with np.load(
        PRED / "mDeBERTa_seed42_val.npz",
        allow_pickle=False
    ) as p:

        require28(
            np.array_equal(
                p["sample_id"],
                VAL.sample_id.to_numpy(dtype=str)
            ),
            "mDeBERTa prediction alignment failed."
        )

        require28(
            np.array_equal(p["labels"], YVA),
            "mDeBERTa label alignment failed."
        )

        probabilities = p["probabilities"].astype(
            np.float64
        )

        PROBS28["mDeBERTa"] = (
            probabilities
            / probabilities.sum(
                axis=1, keepdims=True
            )
        )

    print("mDeBERTa repair: SUCCESS")

except Exception as exc:

    REPAIR_FAILURE28 = {
        "exception": type(exc).__name__,
        "message": str(exc).replace(
            TOKEN28, "[REDACTED]"
        )[:1500]
    }

    print(
        "mDeBERTa repair failed:",
        REPAIR_FAILURE28
    )

    print(
        "Continuing with four verified backbones."
    )

gc.collect()
torch.cuda.empty_cache()

# ================================================================
# STEP 392 — COMPLEMENTARITY ANALYSIS
# ================================================================

section28("STEP 392 — COMPLEMENTARITY ANALYSIS")

from itertools import combinations
from scipy.stats import binomtest

NAMES28 = list(PROBS28)

PRED28 = {
    name: p.argmax(axis=1)
    for name, p in PROBS28.items()
}

CORRECT28 = {
    name: pred == YVA
    for name, pred in PRED28.items()
}

SINGLE28 = pd.DataFrame([
    {
        "model": name,
        **metrics(YVA, p)
    }
    for name, p in PROBS28.items()
]).sort_values(
    "macro_f1", ascending=False
)

PAIR_ROWS28 = []
ENSEMBLE_PROBS28 = {}

for a, b in combinations(NAMES28, 2):

    p = .5 * (PROBS28[a] + PROBS28[b])

    name = f"{a} + {b}"

    ENSEMBLE_PROBS28[name] = p

    ca = CORRECT28[a]
    cb = CORRECT28[b]

    result = metrics(YVA, p)

    PAIR_ROWS28.append({
        "model_a": a,
        "model_b": b,
        "ensemble": name,
        **result,
        "disagreement": float(
            (PRED28[a] != PRED28[b]).mean()
        ),
        "both_correct": int((ca & cb).sum()),
        "a_only_correct": int((ca & ~cb).sum()),
        "b_only_correct": int((~ca & cb).sum()),
        "both_wrong": int((~ca & ~cb).sum()),
        "pair_oracle_accuracy": float(
            (ca | cb).mean()
        ),
        "gain_over_best_member": (
            result["macro_f1"]
            - max(
                macro(YVA, PRED28[a]),
                macro(YVA, PRED28[b])
            )
        )
    })

PAIRS28 = pd.DataFrame(
    PAIR_ROWS28
).sort_values(
    "macro_f1", ascending=False
)

# Directional error recovery by true class.

RECOVERY_ROWS28 = []

for a in NAMES28:
    for b in NAMES28:

        if a == b:
            continue

        for label in range(3):

            mask = YVA == label

            failed = (
                mask & ~CORRECT28[a]
            )

            recovered = (
                failed & CORRECT28[b]
            )

            RECOVERY_ROWS28.append({
                "reference": a,
                "alternative": b,
                "true_class": LABELS[label],
                "reference_errors": int(
                    failed.sum()
                ),
                "recovered_errors": int(
                    recovered.sum()
                ),
                "recovery_rate": (
                    float(
                        recovered.sum()
                        / failed.sum()
                    )
                    if failed.sum() else 0.0
                )
            })

RECOVERY28 = pd.DataFrame(
    RECOVERY_ROWS28
)

# Examine agreement versus disagreement.
# No router is fitted on validation data.

AGREEMENT_ROWS28 = []

for a, b in combinations(NAMES28, 2):

    agree = PRED28[a] == PRED28[b]

    for status, mask in [
        ("agreement", agree),
        ("disagreement", ~agree)
    ]:

        if not mask.any():
            continue

        AGREEMENT_ROWS28.append({
            "model_a": a,
            "model_b": b,
            "subset": status,
            "samples": int(mask.sum()),
            "a_accuracy": float(
                CORRECT28[a][mask].mean()
            ),
            "b_accuracy": float(
                CORRECT28[b][mask].mean()
            ),
            "ensemble_accuracy": float(
                (
                    ENSEMBLE_PROBS28[
                        f"{a} + {b}"
                    ].argmax(axis=1)[mask]
                    == YVA[mask]
                ).mean()
            ),
            "oracle_accuracy": float(
                (
                    CORRECT28[a]
                    | CORRECT28[b]
                )[mask].mean()
            )
        })

AGREEMENT28 = pd.DataFrame(
    AGREEMENT_ROWS28
)

ALL_CORRECT28 = np.stack(
    list(CORRECT28.values())
)

ORACLE28 = float(
    ALL_CORRECT28.any(axis=0).mean()
)

ALL_WRONG28 = int(
    (~ALL_CORRECT28.any(axis=0)).sum()
)

print("\nSINGLE MODEL RESULTS")
print(SINGLE28.to_string(index=False))

print("\nPAIRWISE ENSEMBLE RESULTS")
print(PAIRS28.to_string(index=False))

print("\nNEUTRAL ERROR RECOVERY")
print(
    RECOVERY28[
        RECOVERY28.true_class == "Neutral"
    ].sort_values(
        "recovery_rate",
        ascending=False
    ).to_string(index=False)
)

print("\nOracle accuracy:", ORACLE28)
print("All models wrong:", ALL_WRONG28)

# ================================================================
# STEP 393 — PAIRED STATISTICAL EVALUATION
# ================================================================

section28("STEP 393 — PAIRED STATISTICS")

SYSTEMS28 = {
    **PROBS28,
    **ENSEMBLE_PROBS28
}

REFERENCE28 = "BanglaBERT"

FIXED_PAIR28 = (
    "BanglaBERT + XLM-R-Large"
)

require28(
    FIXED_PAIR28 in SYSTEMS28,
    "Previously selected pair missing."
)

GROUP28 = VAL.group_id.to_numpy()

UNIQUE28, INVERSE28 = np.unique(
    GROUP28,
    return_inverse=True
)

G28 = len(UNIQUE28)

def f1_cm28(cm):

    cm = np.asarray(cm).reshape(3, 3)

    tp = np.diag(cm)

    den = cm.sum(axis=0) + cm.sum(axis=1)

    return float(
        np.divide(
            2 * tp,
            den,
            out=np.zeros(3),
            where=den > 0
        ).mean()
    )

GROUP_CM28 = {}

for name, p in SYSTEMS28.items():

    cm = np.zeros(
        (G28, 9),
        dtype=np.int64
    )

    np.add.at(
        cm,
        (
            INVERSE28,
            YVA * 3 + p.argmax(axis=1)
        ),
        1
    )

    GROUP_CM28[name] = cm

B28 = 5000

BOOT28 = {
    name: np.empty(B28)
    for name in SYSTEMS28
}

rng28 = np.random.default_rng(42)

for i in range(B28):

    sampled = rng28.integers(
        0, G28, size=G28
    )

    weights = np.bincount(
        sampled,
        minlength=G28
    )

    for name in SYSTEMS28:

        BOOT28[name][i] = f1_cm28(
            weights @ GROUP_CM28[name]
        )

STAT_ROWS28 = []

for reference in [
    REFERENCE28,
    FIXED_PAIR28
]:

    ref_pred = SYSTEMS28[
        reference
    ].argmax(axis=1)

    ref_correct = ref_pred == YVA

    for name, p in SYSTEMS28.items():

        if name == reference:
            continue

        pred = p.argmax(axis=1)
        correct = pred == YVA

        delta = (
            BOOT28[name]
            - BOOT28[reference]
        )

        gained = int(
            (correct & ~ref_correct).sum()
        )

        lost = int(
            (~correct & ref_correct).sum()
        )

        STAT_ROWS28.append({
            "system": name,
            "reference": reference,
            "delta_macro_f1": (
                macro(YVA, pred)
                - macro(YVA, ref_pred)
            ),
            "ci_low": float(
                np.quantile(delta, .025)
            ),
            "ci_high": float(
                np.quantile(delta, .975)
            ),
            "gained": gained,
            "lost": lost,
            "mcnemar_p": float(
                binomtest(
                    gained,
                    gained + lost,
                    p=.5
                ).pvalue
                if gained + lost else 1
            )
        })

STATS28 = pd.DataFrame(STAT_ROWS28)

p = STATS28.mcnemar_p.to_numpy()
order = np.argsort(p)

adjusted = np.empty_like(p)

adjusted[order] = np.minimum(
    1,
    np.maximum.accumulate(
        p[order] * (
            len(p) - np.arange(len(p))
        )
    )
)

STATS28["mcnemar_holm_p"] = adjusted

print(
    STATS28[
        STATS28.reference == FIXED_PAIR28
    ].to_string(index=False)
)

# ================================================================
# STEP 394 — TABLES AND PUBLICATION FIGURES
# ================================================================

section28("STEP 394 — PUBLICATION ASSETS")

TABLE28 = ROOT28 / "tables"
FIG28 = ROOT28 / "figures"
AUD28 = ROOT28 / "audit"
PRED_DIR28 = ROOT28 / "private_predictions"

for folder in [
    TABLE28, FIG28, AUD28, PRED_DIR28
]:
    folder.mkdir(exist_ok=True)

for fmt in ["png", "pdf", "svg"]:
    (FIG28 / fmt).mkdir(exist_ok=True)

def table28(name, frame):

    frame.to_csv(
        TABLE28 / f"{name}.csv",
        index=False
    )

    (TABLE28 / f"{name}.tex").write_text(
        frame.to_latex(
            index=False,
            escape=True,
            float_format="%.4f"
        ),
        encoding="utf-8"
    )

table28("28a_01_single_models", SINGLE28)
table28("28a_02_pairwise_ensembles", PAIRS28)
table28("28a_03_classwise_recovery", RECOVERY28)
table28("28a_04_agreement_analysis", AGREEMENT28)
table28("28a_05_paired_statistics", STATS28)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "svg.fonttype": "none"
})

FIG_RECORDS28 = []

def fig28(fig, name, caption):

    fig.tight_layout()

    for fmt in ["png", "pdf", "svg"]:

        path = FIG28 / fmt / f"{name}.{fmt}"

        fig.savefig(
            path,
            dpi=600 if fmt == "png" else None,
            bbox_inches="tight",
            facecolor="white"
        )

        FIG_RECORDS28.append({
            "figure": name,
            "format": fmt,
            "path": str(path.relative_to(ROOT28)),
            "sha256": sha28(path),
            "caption": caption
        })

    plt.show()
    plt.close(fig)

# Figure 1: Updated single-model comparison.

fig, ax = plt.subplots(figsize=(8, 4))

bars = ax.barh(
    SINGLE28.model,
    SINGLE28.macro_f1
)

ax.bar_label(
    bars, fmt="%.4f", padding=3
)

ax.invert_yaxis()
ax.set_xlim(.70, .88)
ax.set_xlabel("Validation macro-F1")

fig28(
    fig,
    "28a_01_single_model_comparison",
    "Updated single-backbone validation performance."
)

# Figure 2: Pairwise ensemble performance.

fig, ax = plt.subplots(figsize=(9, 6))

bars = ax.barh(
    PAIRS28.ensemble,
    PAIRS28.macro_f1
)

ax.bar_label(
    bars, fmt="%.4f", padding=3
)

ax.axvline(
    .8302054178756193,
    linestyle="--",
    color="gray",
    label="Stage 27 selected pair"
)

ax.invert_yaxis()
ax.set_xlim(.75, .87)
ax.set_xlabel("Validation macro-F1")
ax.legend(frameon=False)

fig28(
    fig,
    "28a_02_pairwise_ensemble_performance",
    "Exploratory equal-weight pairwise ensemble results."
)

# Figure 3: Directional recovery heatmaps.

for label in LABELS:

    matrix = RECOVERY28[
        RECOVERY28.true_class == label
    ].pivot(
        index="reference",
        columns="alternative",
        values="recovery_rate"
    ).reindex(
        index=NAMES28,
        columns=NAMES28
    )

    fig, ax = plt.subplots(figsize=(7, 6))

    values = matrix.to_numpy()

    im = ax.imshow(
        np.ma.masked_invalid(values),
        cmap="Blues",
        vmin=0,
        vmax=1
    )

    for i in range(len(NAMES28)):
        for j in range(len(NAMES28)):

            if np.isfinite(values[i, j]):

                ax.text(
                    j, i,
                    f"{100*values[i,j]:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color=(
                        "white"
                        if values[i,j] > .6
                        else "black"
                    )
                )

    ax.set_xticks(
        range(len(NAMES28)),
        NAMES28,
        rotation=35,
        ha="right"
    )

    ax.set_yticks(
        range(len(NAMES28)),
        NAMES28
    )

    ax.set_xlabel("Alternative backbone")
    ax.set_ylabel("Reference backbone")

    fig.colorbar(
        im, ax=ax,
        label="Error recovery fraction"
    )

    fig28(
        fig,
        f"28a_recovery_{label.lower()}",
        f"Directional recovery of {label.lower()} "
        "classification errors."
    )

# Figure 6: Ensemble improvement over members.

fig, ax = plt.subplots(figsize=(9, 6))

ax.barh(
    PAIRS28.ensemble,
    100 * PAIRS28.gain_over_best_member
)

ax.axvline(
    0, color="gray", linewidth=1
)

ax.invert_yaxis()

ax.set_xlabel(
    "Macro-F1 gain over best member (percentage points)"
)

fig28(
    fig,
    "28a_06_ensemble_gain",
    "Complementarity benefit relative to the "
    "strongest individual member of each pair."
)

# Figure 7: Oracle gap.

fig, ax = plt.subplots(figsize=(9, 6))

y = np.arange(len(PAIRS28))

ax.barh(
    y-.18,
    PAIRS28.accuracy,
    .36,
    label="Equal averaging"
)

ax.barh(
    y+.18,
    PAIRS28.pair_oracle_accuracy,
    .36,
    label="Label-informed oracle"
)

ax.set_yticks(
    y, PAIRS28.ensemble
)

ax.invert_yaxis()
ax.set_xlabel("Accuracy")
ax.legend(frameon=False)

fig28(
    fig,
    "28a_07_oracle_gap",
    "Observed ensemble accuracy and theoretical "
    "label-informed selection ceiling."
)

# Figure 8: Paired confidence intervals.

s28 = STATS28[
    STATS28.reference == FIXED_PAIR28
].sort_values(
    "delta_macro_f1"
)

fig, ax = plt.subplots(figsize=(9, 7))

y = np.arange(len(s28))

ax.hlines(
    y,
    100*s28.ci_low,
    100*s28.ci_high
)

ax.scatter(
    100*s28.delta_macro_f1,
    y
)

ax.axvline(
    0,
    linestyle="--",
    color="gray"
)

ax.set_yticks(
    y, s28.system
)

ax.set_xlabel(
    "Macro-F1 difference (percentage points)"
)

fig28(
    fig,
    "28a_08_paired_confidence_intervals",
    "Paired group-bootstrap intervals against "
    "the Stage 27 selected heterogeneous pair."
)

table28(
    "28a_06_figure_manifest",
    pd.DataFrame(FIG_RECORDS28)
)

# Save aligned predictions privately.

ALIGNED_NEW28 = (
    PRED_DIR28 / "stage28a_aligned_predictions.npz"
)

np.savez_compressed(
    ALIGNED_NEW28,
    sample_id=VAL.sample_id.to_numpy(dtype=str),
    labels=YVA,
    group_id=GROUP28.astype(str),
    model_names=np.asarray(NAMES28, dtype=str),
    probabilities=np.stack([
        PROBS28[n] for n in NAMES28
    ]),
    ensemble_names=np.asarray(
        list(ENSEMBLE_PROBS28), dtype=str
    ),
    ensemble_probabilities=np.stack(
        list(ENSEMBLE_PROBS28.values())
    )
)

BOOT_PATH28 = (
    PRED_DIR28 / "stage28a_bootstrap.npz"
)

np.savez_compressed(
    BOOT_PATH28,
    **BOOT28
)

# ================================================================
# STEP 395 — SCIENTIFIC DECISION AND BACKUP
# ================================================================

section28("STEP 395 — PERMANENT GITHUB BACKUP")

best_single28 = SINGLE28.iloc[0]
best_pair28 = PAIRS28.iloc[0]

fixed_pair_f128 = metrics(
    YVA,
    SYSTEMS28[FIXED_PAIR28]
)["macro_f1"]

SUMMARY_FINAL28 = {
    "stage": "28A",
    "completed_backbones": len(PROBS28),
    "repeated_completed_training_runs": 0,
    "mdeberta_repair_success": (
        "mDeBERTa" in PROBS28
    ),
    "mdeberta_failure": REPAIR_FAILURE28,
    "training_samples": len(TRAIN),
    "validation_samples": len(VAL),
    "best_single_model": str(
        best_single28.model
    ),
    "best_single_macro_f1": float(
        best_single28.macro_f1
    ),
    "best_exploratory_pair": str(
        best_pair28.ensemble
    ),
    "best_exploratory_pair_macro_f1": float(
        best_pair28.macro_f1
    ),
    "previous_selected_pair_macro_f1":
        fixed_pair_f128,
    "oracle_accuracy": ORACLE28,
    "all_models_wrong": ALL_WRONG28,
    "recoverable_errors_best_pair": int(
        round(
            (1-best_pair28.accuracy)*len(YVA)
        ) - ALL_WRONG28
    ),
    "new_figures": len(FIG_RECORDS28)//3,
    "new_figure_files": len(FIG_RECORDS28),
    "validation_used_for_exploration": True,
    "out_of_fold_fusion_training": False,
    "proposed_fusion_trained": False,
    "novelty_verified": False,
    "superiority_established": False,
    "test_evaluation": False,
    "external_evaluation": False,
    "google_drive_used": False,
    "manual_saving_required": False,
    "decision": (
        "COMPLEMENTARITY AUDIT COMPLETE — "
        "PROCEED TO TRAINING-ONLY OOF FUSION STUDY"
    )
}

SUMMARY_PATH28 = (
    AUD28 / "stage28a_summary.json"
)

save_json(
    SUMMARY_PATH28,
    SUMMARY_FINAL28
)

LIMITATIONS28 = """
STAGE 28A INTERPRETATION

1. Single-seed development investigation.
2. Pair selection is exploratory.
3. No validation-trained router is permitted.
4. Oracle performance uses true labels.
5. The mDeBERTa repair uses FP32 trainable
   parameters with FP16 autocast.
6. Evaluation microbatch is reduced to 16.
7. XLM-R-Large used Adafactor.
8. MuRIL tokenizer serialization requires
   an additional reload verification.
9. Existing validation results are not
   independent confirmation.
10. OOF predictions from every selected
    backbone are required for supervised
    fusion development.
11. No architectural novelty or superiority
    is established in this stage.
"""

(AUD28 / "limitations.txt").write_text(
    LIMITATIONS28,
    encoding="utf-8"
)

# Preserve exact executed source.

history28 = get_ipython().user_ns.get(
    "In", []
)

sources28 = [
    c for c in history28
    if "STAGE 28A — BACKBONE RECOVERY" in c
    and "STEP 395" in c
    and len(c) > 10000
]

require28(
    bool(sources28),
    "Cannot recover executed notebook source."
)

COMPLETE28 = ROOT28 / "stage28a_complete.py"

COMPLETE28.write_text(
    sources28[-1],
    encoding="utf-8"
)

require28(
    TOKEN28 not in COMPLETE28.read_text(),
    "Credential detected in source."
)

upload(COMPLETE28)
upload(ALIGNED_NEW28)
upload(BOOT_PATH28)

ARCHIVE28 = WORK28 / "stage28a_private_archive.zip"

with zipfile.ZipFile(
    ARCHIVE28,
    "w",
    compression=zipfile.ZIP_DEFLATED
) as z:

    for folder in [
        TABLE28, FIG28, AUD28, PRED_DIR28
    ]:

        for path in folder.rglob("*"):

            if path.is_file():

                z.write(
                    path,
                    path.relative_to(ROOT28)
                )

    z.write(
        COMPLETE28,
        COMPLETE28.name
    )

    z.write(
        PATCHED28,
        PATCHED28.name
    )

    z.write(
        SOURCE28,
        "original_stage27_source.py"
    )

with zipfile.ZipFile(ARCHIVE28) as z:

    require28(
        z.testzip() is None,
        "Archive integrity failure."
    )

upload(ARCHIVE28)

# Public repository: aggregate results only.

import base64

AUTH28 = base64.b64encode(
    f"x-access-token:{TOKEN28}".encode()
).decode()

ENV28 = os.environ.copy()

ENV28.update({
    "GIT_TERMINAL_PROMPT": "0",
    "GIT_CONFIG_COUNT": "1",
    "GIT_CONFIG_KEY_0":
        "http.https://github.com/.extraheader",
    "GIT_CONFIG_VALUE_0":
        f"AUTHORIZATION: basic {AUTH28}"
})

def git28(*args, cwd=None):

    r = subprocess.run(
        ["git", *args],
        cwd=cwd,
        env=ENV28,
        capture_output=True,
        text=True
    )

    if r.returncode:

        raise RuntimeError(
            (r.stdout+r.stderr)
            .replace(TOKEN28, "[REDACTED]")
            .replace(AUTH28, "[REDACTED]")[:1500]
        )

    return r.stdout.strip()

REPO28 = WORK28 / "sentiment_stage28a_github"

if not REPO28.exists():

    git28(
        "clone",
        "--branch", BRANCH28,
        "--single-branch",
        f"https://github.com/{OWNER28}/{PUBLIC28}.git",
        str(REPO28)
    )

else:

    require28(
        git28(
            "branch",
            "--show-current",
            cwd=REPO28
        ) == BRANCH28,
        "Unexpected branch."
    )

    git28(
        "pull", "--ff-only",
        cwd=REPO28
    )

git28(
    "merge-base",
    "--is-ancestor",
    "5a5205d3e3530e62f11ae26ee302730e1f8195be",
    "HEAD",
    cwd=REPO28
)

BACKUP28 = REPO28 / "research_stage28a"
BACKUP28.mkdir(exist_ok=True)

for folder in [
    TABLE28, FIG28, AUD28
]:

    shutil.copytree(
        folder,
        BACKUP28 / folder.name,
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns(
            "*final_summary*",
            "*remote_manifest*"
        )
    )

for path in [
    COMPLETE28,
    PATCHED28
]:

    shutil.copy2(
        path,
        BACKUP28 / path.name
    )

git28(
    "config",
    "user.name",
    "Research Backup",
    cwd=REPO28
)

git28(
    "config",
    "user.email",
    "research-backup@users.noreply.github.com",
    cwd=REPO28
)

git28(
    "add",
    "research_stage28a",
    cwd=REPO28
)

if git28(
    "status",
    "--porcelain",
    "--",
    "research_stage28a",
    cwd=REPO28
):

    git28(
        "commit",
        "-m",
        "Stage 28A: repaired backbone and "
        "heterogeneous complementarity audit",
        cwd=REPO28
    )

git28(
    "push", "origin",
    f"HEAD:{BRANCH28}",
    cwd=REPO28
)

LOCAL28 = git28(
    "rev-parse", "HEAD",
    cwd=REPO28
)

REMOTE_HEAD28 = git28(
    "ls-remote", "origin",
    f"refs/heads/{BRANCH28}",
    cwd=REPO28
).split()[0]

require28(
    LOCAL28 == REMOTE_HEAD28,
    "GitHub synchronization failed."
)

for record in FIG_RECORDS28:

    path = BACKUP28 / record["path"]

    require28(
        path.exists()
        and sha28(path) == record["sha256"],
        "Figure backup verification failed."
    )

TRACKED28 = git28(
    "ls-files",
    cwd=REPO28
).splitlines()

INVENTORY28 = {
    fmt: sum(
        p.lower().endswith("." + fmt)
        for p in TRACKED28
    )
    for fmt in ["png", "pdf", "svg"]
}

SUMMARY_FINAL28.update({
    "github_synchronized": True,
    "final_public_commit": LOCAL28,
    "private_release": RELEASE28["html_url"],
    "github_image_inventory": INVENTORY28,
    "runtime_minutes": (
        time.time()-START28
    )/60
})

FINAL28 = (
    AUD28 / "stage28a_final_summary.json"
)

save_json(
    FINAL28,
    SUMMARY_FINAL28
)

upload(FINAL28)

MANIFEST28 = (
    AUD28 / "stage28a_remote_manifest.json"
)

save_json(
    MANIFEST28,
    list(REMOTE.values())
)

upload(MANIFEST28)

section28("FINAL STAGE 28A RESEARCH REPORT")

print("\nSINGLE MODEL RESULTS")
print(SINGLE28.to_string(index=False))

print("\nPAIRWISE ENSEMBLES")
print(PAIRS28.to_string(index=False))

print("\nNEUTRAL ERROR RECOVERY")
print(
    RECOVERY28[
        RECOVERY28.true_class == "Neutral"
    ].sort_values(
        "recovery_rate",
        ascending=False
    ).to_string(index=False)
)

print("\nPAIRED COMPARISONS")
print(STATS28.to_string(index=False))

print("\nFINAL SUMMARY")
print(
    json.dumps(
        SUMMARY_FINAL28,
        indent=2
    )
)

print("\nPublic commit:", LOCAL28)
print("Private release:", RELEASE28["html_url"])
print("Verified new assets:", len(REMOTE))
print("GitHub figures:", INVENTORY28)
print("GitHub synchronized: True")
print("Google Drive used: NO")

section28("STAGE 28A COMPLETE")