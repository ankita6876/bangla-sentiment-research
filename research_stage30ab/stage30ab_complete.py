# ============================================================
# STAGE 30A–30B — ARCHITECTURE AND SUPERVISION AUDIT
# STEPS 419–428
#
# CPU ONLY
# NO MODEL RETRAINING
# NO GOOGLE DRIVE
# AUTOMATIC GITHUB BACKUP
# ============================================================

import os
import re
import ast
import gc
import json
import time
import shutil
import hashlib
import getpass
import zipfile
import subprocess
import unicodedata
from pathlib import Path
from collections import Counter

import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

START = time.time()

WORK = Path("/kaggle/working")
ROOT = WORK / "sentiment_research_stage30ab"

REC = ROOT / "recovery"
TABLE = ROOT / "tables"
FIG = ROOT / "figures"
AUDIT = ROOT / "audit"

for p in [ROOT, REC, TABLE, FIG, AUDIT]:
    p.mkdir(parents=True, exist_ok=True)

OWNER = "ankita6876"
PRIVATE = "bangla-sentiment-research-artifacts"
PUBLIC = "bangla-sentiment-research"
BRANCH = "research/reconstruction-20261127-080232"
TAG = "stage30ab-architecture-supervision-audit-v1"

API = f"https://api.github.com/repos/{OWNER}/{PRIVATE}"

def section(title):
    print("\n" + "=" * 90)
    print(title)
    print("=" * 90)

def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()

def save_json(path, data):
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8"
    )

def save_table(df, name):
    df.to_csv(TABLE / f"{name}.csv", index=False)
    (TABLE / f"{name}.tex").write_text(
        df.to_latex(index=False, float_format="%.6f"),
        encoding="utf-8"
    )

# ============================================================
# STEP 419 — AUTHENTICATION
# ============================================================

section("STEP 419 — AUTHENTICATION")

TOKEN30 = globals().get("TOKEN")

if not isinstance(TOKEN30, str) or not TOKEN30:
    TOKEN30 = getpass.getpass("GitHub token: ").strip()

SESSION30 = requests.Session()

SESSION30.headers.update({
    "Authorization": f"Bearer {TOKEN30}",
    "Accept": "application/vnd.github+json",
    "X-GitHub-Api-Version": "2022-11-28"
})

def api(method, url, **kwargs):
    r = SESSION30.request(method, url, timeout=120, **kwargs)
    if not r.ok:
        raise RuntimeError(
            f"HTTP {r.status_code}: "
            + r.text[:300].replace(TOKEN30, "[REDACTED]")
        )
    return r

api("GET", "https://api.github.com/user")

assert api("GET", API).json()["private"]

print("Authentication: PASS")
print("GPU training required: NO")

def paginate(url):
    result = []
    page = 1

    while True:
        batch = api(
            "GET", url,
            params={"per_page": 100, "page": page}
        ).json()

        result.extend(batch)

        if len(batch) < 100:
            return result

        page += 1

RELEASES = paginate(f"{API}/releases")

print("Private releases discovered:", len(RELEASES))

RELEASE_MAP = {
    r["tag_name"]: r for r in RELEASES
}

ASSET_CACHE = {}

def release_assets(tag):
    if tag not in ASSET_CACHE:
        rel = RELEASE_MAP[tag]
        ASSET_CACHE[tag] = paginate(
            f"{API}/releases/{rel['id']}/assets"
        )
    return ASSET_CACHE[tag]

def download(asset, tag):

    directory = REC / tag
    directory.mkdir(parents=True, exist_ok=True)

    path = directory / asset["name"]

    digest = asset.get("digest") or ""

    if not digest.startswith("sha256:"):
        raise RuntimeError(
            f"Missing remote SHA256: {asset['name']}"
        )

    expected = digest.split(":", 1)[1]

    if path.exists() and sha(path) == expected:
        return path

    tmp = path.with_suffix(path.suffix + ".partial")

    with SESSION30.get(
        asset["url"],
        headers={"Accept": "application/octet-stream"},
        stream=True,
        timeout=(30, 600)
    ) as r:

        r.raise_for_status()

        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1048576):
                if chunk:
                    f.write(chunk)

    assert tmp.stat().st_size == asset["size"]
    assert sha(tmp) == expected

    tmp.replace(path)

    print("Recovered:", tag, path.name)

    return path

# ============================================================
# STEP 420 — CREATE PRIVATE BACKUP RELEASE
# ============================================================

section("STEP 420 — PRIVATE BACKUP RELEASE")

if TAG in RELEASE_MAP:
    RELEASE = RELEASE_MAP[TAG]
else:
    RELEASE = api(
        "POST", f"{API}/releases",
        json={
            "tag_name": TAG,
            "name": "Stage 30 architecture and supervision audit",
            "prerelease": True,
            "draft": False,
            "body": "CPU-only research design audit."
        }
    ).json()

REMOTE = {
    a["name"]: a
    for a in paginate(
        f"{API}/releases/{RELEASE['id']}/assets"
    )
}

def upload(path):
    path = Path(path)
    digest = sha(path)

    name = f"{path.stem}_{digest[:12]}{path.suffix}"

    if name not in REMOTE:

        with open(path, "rb") as f:
            r = SESSION30.post(
                RELEASE["upload_url"].split("{")[0],
                params={"name": name},
                headers={
                    "Content-Type": "application/octet-stream"
                },
                data=f,
                timeout=(30, 900)
            )

        r.raise_for_status()
        REMOTE[name] = r.json()

    verified = api("GET", REMOTE[name]["url"]).json()

    assert verified["digest"] == f"sha256:{digest}"
    assert verified["size"] == path.stat().st_size

    REMOTE[name] = verified

    print("Remote verified:", name)

    return name

# Back up implementation before continuing.

source_candidates = [
    s for s in get_ipython().user_ns.get("In", [])
    if isinstance(s, str)
    and "STEP 419 — AUTHENTICATION" in s
    and "STEP 428 — FINAL BACKUP" in s
    and len(s) > 8000
]

assert source_candidates, "Execution source unavailable."

SOURCE = ROOT / "stage30ab_complete.py"

SOURCE.write_text(
    source_candidates[-1],
    encoding="utf-8"
)

upload(SOURCE)

# ============================================================
# STEP 421 — RECOVER PREVIOUS ARCHITECTURES
# ============================================================

section("STEP 421 — PREVIOUS ARCHITECTURE RECOVERY")

STAGE_PATTERNS = {
    "Stage 6E": r"^stage6e(?:-|$)",
    "Stage 7B": r"^stage7b(?:-|$)",
    "Stage 7DE": r"^stage7de(?:-|$)",
    "Stage 8A": r"^stage8a(?:-|$)",
    "Stage 8B": r"^stage8b(?:-|$)",
    "Stage 8C": r"^stage8c(?:-|$)",
    "Stage 13": r"^stage13(?:[a-z-]|$)",
    "Stage 14": r"^stage14(?:[a-z-]|$)",
    "Stage 15": r"^stage15(?:[a-z-]|$)",
    "Stage 24": r"^stage24(?:-|$)",
    "Stage 25": r"^stage25(?:-|$)",
    "Stage 26": r"^stage26(?:-|$)",
    "Stage 28BC": r"^stage28bc(?:-|$)",
    "Stage 29": r"^stage29(?:-|$)"
}

SOURCE_RECORDS = []
RECOVERY_LOG = []

for stage, pattern in STAGE_PATTERNS.items():

    tags = [
        tag for tag in RELEASE_MAP
        if re.search(pattern, tag, re.I)
    ]

    recovered = 0

    for tag in tags:

        available = release_assets(tag)

        candidates = [
            a for a in available
            if a["name"].endswith(".py")
            and a["size"] < 5_000_000
        ]

        for asset in candidates:

            try:
                path = download(asset, tag)

                SOURCE_RECORDS.append({
                    "stage": stage,
                    "tag": tag,
                    "path": path,
                    "sha256": sha(path)
                })

                recovered += 1

            except Exception as exc:
                print(
                    "Recovery warning:",
                    asset["name"],
                    str(exc).replace(TOKEN30, "[REDACTED]")
                )

    RECOVERY_LOG.append({
        "stage": stage,
        "matching_releases": len(tags),
        "source_files_recovered": recovered
    })

# Fallback: inspect public repository tree for
# implementation files missing from private releases.

PUBLIC_API = (
    f"https://api.github.com/repos/{OWNER}/{PUBLIC}"
)

branch_info = api(
    "GET",
    f"{PUBLIC_API}/branches/{BRANCH}"
).json()

tree_sha = branch_info["commit"]["commit"]["tree"]["sha"]

tree = api(
    "GET",
    f"{PUBLIC_API}/git/trees/{tree_sha}",
    params={"recursive": 1}
).json()

print("Public tree truncated:", tree.get("truncated", False))

for row in RECOVERY_LOG:

    if row["source_files_recovered"] > 0:
        continue

    stage = row["stage"]

    key = stage.lower().replace(" ", "")

    candidates = [
        item for item in tree.get("tree", [])
        if item["type"] == "blob"
        and item["path"].endswith(".py")
        and key in item["path"].lower()
        and item.get("size", 0) < 5_000_000
    ]

    for item in candidates:

        try:
            import base64

            blob = api("GET", item["url"]).json()

            data = base64.b64decode(blob["content"])

            git_hash = hashlib.sha1(
                f"blob {len(data)}\0".encode() + data
            ).hexdigest()

            assert git_hash == item["sha"]

            path = REC / "public_sources" / item["path"]

            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)

            SOURCE_RECORDS.append({
                "stage": stage,
                "tag": "public_branch",
                "path": path,
                "sha256": sha(path)
            })

            row["source_files_recovered"] += 1

            print("Public source recovered:", item["path"])

        except Exception as exc:
            print("Public recovery warning:", str(exc)[:200])

RECOVERY_DF = pd.DataFrame(RECOVERY_LOG)

save_table(
    RECOVERY_DF,
    "stage30_source_recovery"
)

print(RECOVERY_DF.to_string(index=False))

# ============================================================
# STEP 422 — STATIC ARCHITECTURE ANALYSIS
# ============================================================

section("STEP 422 — STATIC ARCHITECTURE ANALYSIS")

MECHANISMS = {
    "hierarchical": r"hierarch|subjectivity|neutral_vs|polar_head",
    "attention": r"attention|attn",
    "prototype": r"prototype|centroid",
    "contrastive": r"contrastive|supcon|infonce",
    "evidence": r"evidence|rationale",
    "disentanglement": r"disentangl|orthogonal|decorrelation",
    "negation": r"negation|negation_scope",
    "modifier": r"modifier|intensity|intensifier",
    "counterfactual": r"counterfactual|intervention",
    "consistency": r"consistency|kl_div",
    "retrieval": r"retrieval|nearest_neighbor",
    "uncertainty": r"uncertainty|entropy",
    "fusion": r"fusion|router|reliability",
    "masked_language_model": r"maskedlm|masked_lm|mlm_loss",
    "token_supervision": r"token_classification|token_loss|rationale_loss",
    "adversarial": r"adversarial|perturbation|gradient_reversal"
}

class_rows = []
mechanism_rows = []
source_excerpts = []

for record in SOURCE_RECORDS:

    path = record["path"]

    text = path.read_text(
        encoding="utf-8",
        errors="replace"
    )

    try:
        parsed = ast.parse(text)
    except SyntaxError:
        print("AST parse unavailable:", path.name)
        continue

    # Analyze executable identifiers rather than
    # counting only comments or prose descriptions.

    identifiers = []

    for node in ast.walk(parsed):

        if isinstance(node, ast.Name):
            identifiers.append(node.id)

        elif isinstance(node, ast.Attribute):
            identifiers.append(node.attr)

        elif isinstance(
            node,
            (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        ):
            identifiers.append(node.name)

    code_identifiers = " ".join(identifiers)

    for mechanism, pattern in MECHANISMS.items():

        matches = re.findall(
            pattern,
            code_identifiers,
            flags=re.I
        )

        mechanism_rows.append({
            "stage": record["stage"],
            "source": path.name,
            "mechanism": mechanism,
            "identifier_matches": len(matches),
            "detected": int(bool(matches))
        })

    for node in ast.walk(parsed):

        if not isinstance(node, ast.ClassDef):
            continue

        methods = [
            n.name for n in node.body
            if isinstance(n, ast.FunctionDef)
        ]

        if "forward" not in methods:
            continue

        segment = ast.get_source_segment(text, node) or ""

        class_rows.append({
            "stage": record["stage"],
            "source": path.name,
            "class_name": node.name,
            "line_start": node.lineno,
            "line_end": getattr(node, "end_lineno", node.lineno),
            "methods": ", ".join(methods)
        })

        source_excerpts.append(
            f"\n{'='*80}\n"
            f"{record['stage']} | {path.name} | {node.name}\n"
            f"{'='*80}\n"
            + segment
        )

CLASS_DF = pd.DataFrame(
    class_rows,
    columns=[
        "stage", "source", "class_name",
        "line_start", "line_end", "methods"
    ]
)

MECH_DF = pd.DataFrame(
    mechanism_rows,
    columns=[
        "stage", "source", "mechanism",
        "identifier_matches", "detected"
    ]
)

save_table(CLASS_DF, "stage30_architecture_classes")
save_table(MECH_DF, "stage30_mechanism_inventory")

EXCERPTS = AUDIT / "recovered_architecture_excerpts.txt"

EXCERPTS.write_text(
    "\n".join(source_excerpts),
    encoding="utf-8"
)

upload(EXCERPTS)

print("Recovered neural classes:", len(CLASS_DF))

if len(CLASS_DF):
    print(CLASS_DF.to_string(index=False))

print(
    "IMPORTANT: Identifier matches are screening evidence, "
    "not proof of architectural equivalence or novelty."
)

# ============================================================
# STEP 423 — RECOVER LOCKED TRAINING DATA
# ============================================================

section("STEP 423 — LOCKED TRAINING DATA")

def recover_unique(tag, prefix, suffix):

    matches = [
        a for a in release_assets(tag)
        if a["name"].startswith(prefix)
        and a["name"].endswith(suffix)
    ]

    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one asset: {tag}/{prefix}; "
            f"found {len(matches)}"
        )

    return download(matches[0], tag)

PACKAGE = recover_unique(
    "stage6b-locked-baselines-v1",
    "stage6b_reproducibility_package",
    ".zip"
)

PART = REC / "locked_partitions"
PART.mkdir(exist_ok=True)

with zipfile.ZipFile(PACKAGE) as z:
    z.extractall(PART)

RAW_SHA = (
    "4580950af06bbfbe5bd79e20957b63a2ed"
    "122af2a6a3e685b10576d3f70241c5"
)

raw_candidates = [
    p for p in Path("/kaggle/input").rglob("*.csv")
    if "becs" in p.name.lower()
]

raw_matches = [
    p for p in raw_candidates
    if sha(p) == RAW_SHA
]

assert raw_matches, "Original BECS dataset unavailable."

RAW = pd.read_csv(raw_matches[0])

assert len(RAW) == 15584

def normalize(text):

    text = unicodedata.normalize("NFC", str(text))

    text = re.sub(
        r"[\u200b\u200c\u200d\u2060\ufeff]",
        "",
        text
    )

    return re.sub(r"\s+", " ", text).strip().casefold()

def text_hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

train_paths = list(PART.rglob("seed42_train.csv"))

assert len(train_paths) == 1

TRAIN = pd.read_csv(train_paths[0])

TRAIN = TRAIN.sort_values(
    "partition_order"
).reset_index(drop=True)

raw_rows = RAW.iloc[
    TRAIN.raw_row_id.to_numpy(dtype=int)
].reset_index(drop=True)

TRAIN["text"] = raw_rows.Bangla.map(normalize)

TRAIN["label"] = (
    raw_rows.Label.astype(str)
    .str.strip()
    .str.lower()
)

assert len(TRAIN) == 9204

assert np.array_equal(
    TRAIN.text.map(text_hash).to_numpy(dtype=str),
    TRAIN.sample_id.to_numpy(dtype=str)
)

assert set(TRAIN.label) == {
    "negative", "neutral", "positive"
}

print("Locked training samples:", len(TRAIN))
print(TRAIN.label.value_counts())

# No validation or test text is used for this audit.

# ============================================================
# STEP 424 — LINGUISTIC SUPERVISION AUDIT
# ============================================================

section("STEP 424 — LINGUISTIC SUPERVISION AUDIT")

# Preliminary lexical cue lists.
# These are heuristic indicators, not gold rationales.

CUES = {
    "negation": [
        "না", "নয়", "নয়", "নেই", "নি",
        "নাহ", "কখনোই না", "মোটেও না",
        "not", "never", "no"
    ],
    "contrast": [
        "কিন্তু", "তবে", "যদিও", "অথচ",
        "তবুও", "হলেও", "বরং",
        "but", "although", "however"
    ],
    "intensity": [
        "খুব", "অনেক", "অত্যন্ত", "ভীষণ",
        "একদম", "মোটেও", "একেবারে",
        "দারুণ", "সামান্য", "একটু",
        "very", "extremely", "too"
    ],
    "positive_cue": [
        "ভালো", "ভাল", "সুন্দর", "চমৎকার",
        "অসাধারণ", "দারুণ", "পছন্দ",
        "সন্তুষ্ট", "excellent", "good", "great"
    ],
    "negative_cue": [
        "খারাপ", "বাজে", "জঘন্য",
        "হতাশ", "বিরক্ত", "অসন্তুষ্ট",
        "ফালতু", "নিকৃষ্ট",
        "bad", "worst", "terrible"
    ]
}

# Bengali combining marks make ordinary regex
# word boundaries unreliable. Use explicit
# Unicode-aware token extraction.

def lexical_tokens(text):

    tokens = []
    current = []

    for char in text:

        category = unicodedata.category(char)

        if category[0] in {"L", "M", "N"}:
            current.append(char)

        else:
            if current:
                tokens.append("".join(current))
                current = []

    if current:
        tokens.append("".join(current))

    return tokens

def has_cue(text, phrases):

    tokens = lexical_tokens(text)

    padded = " " + " ".join(tokens) + " "

    return any(
        " " + " ".join(lexical_tokens(p)) + " " in padded
        for p in phrases
    )

for name, phrases in CUES.items():

    TRAIN[name] = TRAIN.text.map(
        lambda t: has_cue(t, phrases)
    )

TRAIN["mixed_lexical_evidence"] = (
    TRAIN.positive_cue & TRAIN.negative_cue
)

TRAIN["modifier_present"] = (
    TRAIN.negation | TRAIN.contrast | TRAIN.intensity
)

TRAIN["no_polarity_cue"] = ~(
    TRAIN.positive_cue | TRAIN.negative_cue
)

TRAIN["word_count"] = TRAIN.text.map(
    lambda t: len(lexical_tokens(t))
)

CUE_COLUMNS = list(CUES) + [
    "mixed_lexical_evidence",
    "modifier_present",
    "no_polarity_cue"
]

cue_rows = []

for label in ["negative", "neutral", "positive"]:

    subset = TRAIN[TRAIN.label == label]

    for cue in CUE_COLUMNS:

        count = int(subset[cue].sum())

        cue_rows.append({
            "label": label,
            "cue": cue,
            "class_samples": len(subset),
            "cue_samples": count,
            "coverage_pct": 100 * count / len(subset)
        })

CUE_DF = pd.DataFrame(cue_rows)

save_table(CUE_DF, "stage30_linguistic_cue_coverage")

print(
    CUE_DF.pivot(
        index="cue",
        columns="label",
        values="coverage_pct"
    ).round(2)
)

# ============================================================
# STEP 425 — COUNTERFACTUAL SUPERVISION RECOVERY
# ============================================================

section("STEP 425 — COUNTERFACTUAL SUPERVISION AUDIT")

PAIR_PATH = recover_unique(
    "stage24-bicl-locked-supervision-v1",
    "bicl_locked_training_pairs_",
    ".csv"
)

PAIRS = pd.read_csv(PAIR_PATH)

print("Recovered locked pairs:", len(PAIRS))
print("Pair columns:", PAIRS.columns.tolist())

assert len(PAIRS) == 177

pair_inventory = []

for column in PAIRS.columns:

    pair_inventory.append({
        "column": column,
        "dtype": str(PAIRS[column].dtype),
        "non_missing": int(PAIRS[column].notna().sum()),
        "unique_values": int(PAIRS[column].nunique())
    })

save_table(
    pd.DataFrame(pair_inventory),
    "stage30_pair_schema"
)

pair_distribution = []

for column in PAIRS.columns:

    if (
        PAIRS[column].nunique() <= 15
        and PAIRS[column].nunique() > 1
    ):

        counts = PAIRS[column].value_counts(dropna=False)

        for value, count in counts.items():

            pair_distribution.append({
                "column": column,
                "value": str(value),
                "count": int(count)
            })

PAIR_DIST = pd.DataFrame(
    pair_distribution,
    columns=["column", "value", "count"]
)

save_table(
    PAIR_DIST,
    "stage30_pair_supervision_distribution"
)

print(PAIR_DIST.to_string(index=False))

# Identify schema-supported token/span supervision.
# Presence of a column alone does not establish
# that its annotations are reliable or complete.

span_columns = [
    c for c in PAIRS.columns
    if re.search(
        r"span|rationale|token_label|evidence_mask",
        c,
        re.I
    )
]

print("Potential token/span annotation columns:", span_columns)

# ============================================================
# STEP 426 — TRAINING SUPERVISION GAP ANALYSIS
# ============================================================

section("STEP 426 — SUPERVISION GAP ANALYSIS")

neutral = TRAIN[TRAIN.label == "neutral"]

polar = TRAIN[TRAIN.label != "neutral"]

gap_rows = [
    {
        "measurement": "Locked training sentences",
        "count": len(TRAIN),
        "denominator": len(TRAIN)
    },
    {
        "measurement": "Neutral training sentences",
        "count": len(neutral),
        "denominator": len(TRAIN)
    },
    {
        "measurement": "Neutral with positive lexical cue",
        "count": int(neutral.positive_cue.sum()),
        "denominator": len(neutral)
    },
    {
        "measurement": "Neutral with negative lexical cue",
        "count": int(neutral.negative_cue.sum()),
        "denominator": len(neutral)
    },
    {
        "measurement": "Polar without listed polarity cue",
        "count": int(polar.no_polarity_cue.sum()),
        "denominator": len(polar)
    },
    {
        "measurement": "Sentences containing modifier cues",
        "count": int(TRAIN.modifier_present.sum()),
        "denominator": len(TRAIN)
    },
    {
        "measurement": "Mixed positive and negative cues",
        "count": int(TRAIN.mixed_lexical_evidence.sum()),
        "denominator": len(TRAIN)
    },
    {
        "measurement": "Locked counterfactual pairs",
        "count": len(PAIRS),
        "denominator": len(TRAIN)
    }
]

GAPS = pd.DataFrame(gap_rows)

GAPS["percentage"] = (
    100 * GAPS["count"] / GAPS["denominator"]
)

save_table(GAPS, "stage30_supervision_gaps")

print(GAPS.to_string(index=False))

# Construct a PRIVATE candidate pool for future
# evidence annotation, using training data only.
#
# No pseudo-label is treated as a gold rationale.

QUEUE = TRAIN.copy()

QUEUE["priority"] = (
    3 * QUEUE.mixed_lexical_evidence.astype(int)
    + 2 * QUEUE.negation.astype(int)
    + 2 * QUEUE.contrast.astype(int)
    + QUEUE.intensity.astype(int)
    + (
        (QUEUE.label == "neutral")
        & (QUEUE.positive_cue | QUEUE.negative_cue)
    ).astype(int) * 3
    + (
        (QUEUE.label != "neutral")
        & QUEUE.no_polarity_cue
    ).astype(int) * 2
)

QUEUE = QUEUE.sort_values(
    ["priority", "sample_id"],
    ascending=[False, True]
)

selected = []

for label in ["negative", "neutral", "positive"]:

    subset = QUEUE[
        QUEUE.label == label
    ].drop_duplicates("group_id")

    selected.append(subset.head(100))

QUEUE = pd.concat(
    selected,
    ignore_index=True
)

QUEUE = QUEUE.drop_duplicates("group_id")

QUEUE = QUEUE[
    [
        "sample_id",
        "group_id",
        "text",
        "label",
        "priority"
    ] + CUE_COLUMNS
].copy()

for column in [
    "sentiment_evidence_span",
    "context_span",
    "modifier_span",
    "modifier_scope",
    "annotation_confidence",
    "reviewer_notes"
]:

    QUEUE[column] = ""

QUEUE_PATH = AUDIT / "private_evidence_candidate_pool.csv"

QUEUE.to_csv(QUEUE_PATH, index=False)

upload(QUEUE_PATH)

print("Private candidate pool:", len(QUEUE))
print("Gold evidence annotations created: NO")
print("Additional manual annotation requested: NO")

# ============================================================
# STEP 427 — PUBLICATION FIGURES AND DESIGN DECISION
# ============================================================

section("STEP 427 — FIGURES AND DESIGN DECISION")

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

# Figure 1 — Linguistic cue coverage.

pivot = CUE_DF.pivot(
    index="cue",
    columns="label",
    values="coverage_pct"
)

fig, ax = plt.subplots(figsize=(10, 5))

pivot.plot.bar(
    ax=ax,
    color=["#B85C5C", "#8C969F", "#438A78"]
)

ax.set_ylabel("Training samples (%)")
ax.set_xlabel("")
ax.legend(frameon=False)

plt.setp(
    ax.get_xticklabels(),
    rotation=35,
    ha="right"
)

save_figure(
    fig,
    "stage30_01_cue_coverage",
    "Class-specific heuristic linguistic cue coverage."
)

# Figure 2 — Prior implementation mechanism inventory.

if len(MECH_DF):

    matrix = MECH_DF.pivot_table(
        index="stage",
        columns="mechanism",
        values="detected",
        aggfunc="max",
        fill_value=0
    )

    fig, ax = plt.subplots(figsize=(12, 7))

    ax.imshow(
        matrix.to_numpy(),
        aspect="auto",
        cmap="Blues",
        vmin=0,
        vmax=1
    )

    ax.set_xticks(
        range(len(matrix.columns)),
        matrix.columns,
        rotation=45,
        ha="right"
    )

    ax.set_yticks(
        range(len(matrix.index)),
        matrix.index
    )

    save_figure(
        fig,
        "stage30_02_mechanism_inventory",
        "Static identifier-based mechanism screening. "
        "Detection does not establish equivalence."
    )

# Figure 3 — Training class distribution.

counts = TRAIN.label.value_counts().reindex(
    ["negative", "neutral", "positive"]
)

fig, ax = plt.subplots(figsize=(6, 4))

bars = ax.bar(
    counts.index,
    counts.values,
    color=["#B85C5C", "#8C969F", "#438A78"]
)

ax.bar_label(bars)
ax.set_ylabel("Training samples")

save_figure(
    fig,
    "stage30_03_training_distribution",
    "Locked BECS training class distribution."
)

# Figure 4 — Counterfactual supervision scale.

fig, ax = plt.subplots(figsize=(7, 4))

bars = ax.barh(
    ["Locked training sentences", "Counterfactual pairs"],
    [len(TRAIN), len(PAIRS)],
    color=["#547DA5", "#438A78"]
)

ax.bar_label(bars, padding=4)
ax.set_xlabel("Count")
ax.set_xlim(0, len(TRAIN) * 1.15)

save_figure(
    fig,
    "stage30_04_supervision_scale",
    "Scale comparison between training sentences and "
    "locked counterfactual pairs; units are different."
)

# Figure 5 — Modifier distribution by sentiment.

modifier_counts = (
    TRAIN.groupby("label")[
        ["negation", "contrast", "intensity"]
    ].mean() * 100
)

fig, ax = plt.subplots(figsize=(7, 4))

modifier_counts.plot.bar(ax=ax)

ax.set_ylabel("Training samples (%)")
ax.set_xlabel("")
ax.legend(frameon=False)

plt.setp(
    ax.get_xticklabels(),
    rotation=0
)

save_figure(
    fig,
    "stage30_05_modifier_distribution",
    "Heuristic negation, contrast and intensity coverage."
)

save_json(
    FIG / "figure_captions.json",
    CAPTIONS
)

required_stages = [
    "Stage 8A",
    "Stage 25",
    "Stage 29"
]

available_stages = set(
    CLASS_DF.stage
) if len(CLASS_DF) else set()

missing_stages = [
    s for s in required_stages
    if s not in available_stages
]

cse_sources_found = bool(
    {"Stage 13", "Stage 14"} & available_stages
)

SUMMARY = {
    "stage": "30AB",
    "training_samples": len(TRAIN),
    "training_class_counts":
        TRAIN.label.value_counts().to_dict(),
    "counterfactual_pairs": len(PAIRS),
    "source_files_recovered": len(SOURCE_RECORDS),
    "neural_classes_recovered": len(CLASS_DF),
    "stages_with_neural_classes":
        sorted(available_stages),
    "required_missing_stages": missing_stages,
    "cse_source_recovered": cse_sources_found,
    "potential_span_columns": span_columns,
    "private_annotation_candidates": len(QUEUE),
    "new_gold_annotations": 0,
    "heuristic_cues_are_gold_labels": False,
    "validation_used": False,
    "test_used": False,
    "external_evaluation": False,
    "gpu_training": False,
    "novelty_verified": False,
    "architecture_finalized": False,
    "new_figures": len(CAPTIONS),
    "limitations": [
        "Lexical cues are incomplete heuristic indicators.",
        "Static source matching cannot establish novelty.",
        "Counterfactual pairs are not automatically token rationales.",
        "Independent literature review remains necessary.",
        "No additional model performance has been measured."
    ],
    "decision": (
        "READY FOR MANUAL ARCHITECTURE COMPARISON"
        if not missing_stages and cse_sources_found
        else "SOURCE RECOVERY INCOMPLETE"
    )
}

save_json(
    AUDIT / "stage30ab_final_summary.json",
    SUMMARY
)

# ============================================================
# STEP 428 — FINAL BACKUP
# ============================================================

section("STEP 428 — FINAL BACKUP")

ARCHIVE = ROOT / "stage30ab_private_archive.zip"

with zipfile.ZipFile(
    ARCHIVE,
    "w",
    compression=zipfile.ZIP_DEFLATED
) as z:

    for folder in [TABLE, FIG, AUDIT]:

        for path in folder.rglob("*"):

            if path.is_file():
                z.write(path, path.relative_to(ROOT))

    for record in SOURCE_RECORDS:

        path = record["path"]

        z.write(
            path,
            path.relative_to(ROOT)
        )

    z.write(SOURCE, SOURCE.name)

upload(ARCHIVE)

# Public repository receives aggregate results,
# source code and figures only.
# Private annotation candidates remain private.

LOCAL = WORK / "sentiment_stage30ab_github"

ASKPASS = ROOT / "git_askpass.sh"

ASKPASS.write_text(
    '#!/bin/sh\n'
    'case "$1" in\n'
    '*Username*) echo "x-access-token" ;;\n'
    '*) echo "$GITHUB_STAGE30_TOKEN" ;;\n'
    'esac\n'
)

ASKPASS.chmod(0o700)

env = os.environ.copy()

env.update({
    "GIT_ASKPASS": str(ASKPASS),
    "GIT_TERMINAL_PROMPT": "0",
    "GITHUB_STAGE30_TOKEN": TOKEN30
})

def git(args, cwd=None):

    r = subprocess.run(
        ["git"] + args,
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True
    )

    if r.returncode != 0:

        raise RuntimeError(
            r.stderr.replace(TOKEN30, "[REDACTED]")
        )

    return r.stdout.strip()

try:

    if not (LOCAL / ".git").exists():

        git([
            "clone",
            "--single-branch",
            "--branch", BRANCH,
            f"https://github.com/{OWNER}/{PUBLIC}.git",
            str(LOCAL)
        ])

    else:

        git(
            ["pull", "--ff-only", "origin", BRANCH],
            cwd=LOCAL
        )

    DEST = LOCAL / "research_stage30ab"

    DEST.mkdir(parents=True, exist_ok=True)

    for folder in [TABLE, FIG]:

        shutil.copytree(
            folder,
            DEST / folder.name,
            dirs_exist_ok=True
        )

    shutil.copy2(SOURCE, DEST / SOURCE.name)

    save_json(
        DEST / "stage30ab_final_summary.json",
        SUMMARY
    )

    git(["config", "user.name", "Research"], cwd=LOCAL)

    git([
        "config",
        "user.email",
        "research@users.noreply.github.com"
    ], cwd=LOCAL)

    git(["add", "research_stage30ab"], cwd=LOCAL)

    if git(["status", "--porcelain"], cwd=LOCAL):

        git([
            "commit", "-m",
            "research: stage30 architecture and supervision audit"
        ], cwd=LOCAL)

        git(["push", "origin", BRANCH], cwd=LOCAL)

    local_commit = git(["rev-parse", "HEAD"], cwd=LOCAL)

    remote_commit = git([
        "ls-remote", "origin",
        f"refs/heads/{BRANCH}"
    ], cwd=LOCAL).split()[0]

    assert local_commit == remote_commit

    SUMMARY["github_synchronized"] = True
    SUMMARY["public_commit"] = local_commit

    SUMMARY["figure_inventory"] = {
        ext: len(list(LOCAL.rglob(f"*.{ext}")))
        for ext in ["png", "pdf", "svg"]
    }

except Exception as exc:

    SUMMARY["github_synchronized"] = False

    SUMMARY["public_backup_error"] = (
        str(exc).replace(TOKEN30, "[REDACTED]")
    )

    print("Public backup warning:", SUMMARY["public_backup_error"])

finally:

    ASKPASS.unlink(missing_ok=True)
    env.pop("GITHUB_STAGE30_TOKEN", None)

SUMMARY["private_release"] = RELEASE["html_url"]

SUMMARY["runtime_minutes"] = (
    time.time() - START
) / 60

SUMMARY["google_drive_used"] = False
SUMMARY["manual_saving_required"] = False

SUMMARY_PATH = AUDIT / "stage30ab_final_summary.json"

save_json(SUMMARY_PATH, SUMMARY)

upload(SUMMARY_PATH)

manifest = paginate(
    f"{API}/releases/{RELEASE['id']}/assets"
)

MANIFEST_PATH = AUDIT / "stage30ab_remote_manifest.json"

save_json(
    MANIFEST_PATH,
    [
        {
            "name": a["name"],
            "size": a["size"],
            "digest": a.get("digest")
        }
        for a in manifest
    ]
)

upload(MANIFEST_PATH)

section("FINAL STAGE 30AB REPORT")

print("\nSOURCE RECOVERY")
print(RECOVERY_DF.to_string(index=False))

print("\nARCHITECTURE CLASSES")
print(CLASS_DF.to_string(index=False))

print("\nSUPERVISION GAPS")
print(GAPS.to_string(index=False))

print("\nFINAL SUMMARY")
print(json.dumps(SUMMARY, indent=2, default=str))

print("\nPrivate release:", RELEASE["html_url"])

print(
    "Verified release assets:",
    len(paginate(
        f"{API}/releases/{RELEASE['id']}/assets"
    ))
)

print("GPU training: NO")
print("Google Drive: NO")
print("Manual saving: NO")

section("STAGE 30AB COMPLETE")