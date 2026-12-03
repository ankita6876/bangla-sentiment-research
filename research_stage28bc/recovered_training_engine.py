# ================================================================
# STAGE 27 — ALTERNATIVE BACKBONE SCREENING
# STEPS 376–385
# SINGLE CELL | AUTOMATIC RECOVERY AND GITHUB BACKUP
# ================================================================

import os
import sys
import io
import gc
import re
import json
import time
import math
import random
import hashlib
import zipfile
import getpass
import shutil
import subprocess
import unicodedata
import base64
import traceback

from pathlib import Path

import numpy as np
import pandas as pd
import requests
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from scipy.special import softmax
from scipy.stats import binomtest

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_recall_fscore_support,
    confusion_matrix,
    log_loss
)

from transformers import (
    AutoTokenizer,
    AutoConfig,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup
)

from huggingface_hub import HfApi

START27 = time.time()

WORK = Path("/kaggle/working")
INPUT = Path("/kaggle/input")

ROOT = WORK / "sentiment_research_stage28bc_engine"
REC = ROOT / "recovered"
CKPT = ROOT / "checkpoints"
PRED = ROOT / "private_predictions"
TABLES = ROOT / "tables"
AUDIT = ROOT / "audit"
FIGURES = ROOT / "figures"

for p in [REC, CKPT, PRED, TABLES, AUDIT, FIGURES]:
    p.mkdir(parents=True, exist_ok=True)

for fmt in ["png", "pdf", "svg"]:
    (FIGURES / fmt).mkdir(exist_ok=True)

OWNER = "ankita6876"
PUBLIC_REPO = "bangla-sentiment-research"
PRIVATE_REPO = "bangla-sentiment-research-artifacts"

BRANCH = "research/reconstruction-20261127-080232"
PREVIOUS = "f86e37c5f93e4f0996a44d49aaed3deebde85f98"

TAG = "stage27-alternative-backbone-screening-v1"

RAW_SHA = (
    "4580950af06bbfbe5bd79e20957b63a2e"
    "d122af2a6a3e685b10576d3f70241c5"
)

LABELS = ["Negative", "Neutral", "Positive"]
LABEL_MAP = dict(zip(LABELS, range(3)))

SEED = 42
MAXLEN = 96
EPOCHS = 4
EFFECTIVE_BATCH = 32
LR = 2e-5
WD = .01
WARMUP = .10
CLIP = 1.0

SPECS = {
    "BanglaBERT": {
        "repo": "csebuetnlp/banglabert",
        "microbatch": 16,
        "official_normalizer": True,
        "gradient_checkpointing": False
    },
    "MuRIL": {
        "repo": "google/muril-base-cased",
        "microbatch": 8,
        "official_normalizer": False,
        "gradient_checkpointing": True
    },
    "IndicBERTv2": {
        "repo": "ai4bharat/IndicBERTv2-MLM-only",
        "microbatch": 8,
        "official_normalizer": False,
        "gradient_checkpointing": True
    },
    "mDeBERTa": {
        "repo": "microsoft/mdeberta-v3-base",
        "microbatch": 8,
        "official_normalizer": False,
        "gradient_checkpointing": True
    },
    "XLM-R-Large": {
        "repo": "FacebookAI/xlm-roberta-large",
        "microbatch": 4,
        "official_normalizer": False,
        "gradient_checkpointing": True
    }
}

HISTORICAL_BEST = .8287035909704495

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
        "", text
    )
    return re.sub(
        r"\s+", " ", text
    ).strip().casefold()

def save_json(path, obj):
    path.write_text(
        json.dumps(
            obj, ensure_ascii=False,
            indent=2, default=str
        ),
        encoding="utf-8"
    )

def table(name, data):
    df = (
        data.copy()
        if isinstance(data, pd.DataFrame)
        else pd.DataFrame(data)
    )
    df.to_csv(TABLES / f"{name}.csv", index=False)

    (TABLES / f"{name}.tex").write_text(
        df.to_latex(
            index=False,
            escape=True,
            float_format="%.4f"
        ),
        encoding="utf-8"
    )
    return df

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def macro(y, pred):
    return float(
        f1_score(
            y, pred,
            labels=[0, 1, 2],
            average="macro",
            zero_division=0
        )
    )

# ================================================================
# STEP 376 — ENVIRONMENT AUDIT
# ================================================================

section("STEP 376 — ENVIRONMENT AUDIT")

require(
    torch.cuda.is_available(),
    "Enable a Kaggle GPU accelerator."
)

DEVICE = torch.device("cuda:0")

print("PyTorch:", torch.__version__)
print("Transformers:", __import__("transformers").__version__)
print("GPU count:", torch.cuda.device_count())

for i in range(torch.cuda.device_count()):
    print(
        i,
        torch.cuda.get_device_name(i),
        round(
            torch.cuda.get_device_properties(i)
            .total_memory / 1024**3, 2
        ),
        "GiB"
    )

disk = shutil.disk_usage(WORK)

print("Free disk GiB:", disk.free / 1024**3)

require(
    disk.free > 5 * 1024**3,
    "Insufficient temporary disk space."
)

try:
    from normalizer import normalize as bn_normalize
except ImportError:
    subprocess.check_call([
        sys.executable, "-m", "pip", "install", "-q",
        "git+https://github.com/csebuetnlp/normalizer"
    ])
    from normalizer import normalize as bn_normalize

try:
    import sentencepiece
except ImportError:
    subprocess.check_call([
        sys.executable, "-m", "pip",
        "install", "-q", "sentencepiece"
    ])

# ================================================================
# STEP 377 — VERIFIED GITHUB RECOVERY
# ================================================================

section("STEP 377 — VERIFIED GITHUB RECOVERY")

TOKEN = TOKEN29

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
        method, url,
        timeout=120,
        **kwargs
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
    "Artifact repository must remain private."
)

api("GET", f"{PUBAPI}/commits/{PREVIOUS}")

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
            break
        page += 1

    return result

def release_assets(tag):
    release = api(
        "GET", f"{PRIVAPI}/releases/tags/{tag}"
    ).json()

    return paginate(
        f"{PRIVAPI}/releases/{release['id']}/assets"
    )

def download(asset):
    path = REC / asset["name"]

    digest = asset.get("digest", "")

    require(
        digest.startswith("sha256:"),
        "Remote digest unavailable."
    )

    expected = digest.split(":", 1)[1]

    if not (
        path.exists()
        and sha(path) == expected
        and path.stat().st_size == asset["size"]
    ):
        r = SESSION.get(
            asset["url"],
            headers={
                "Accept": "application/octet-stream"
            },
            stream=True,
            timeout=1200
        )
        r.raise_for_status()

        tmp = path.with_suffix(path.suffix + ".partial")

        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1048576):
                if chunk:
                    f.write(chunk)

        require(
            sha(tmp) == expected,
            "Download SHA256 mismatch."
        )

        tmp.replace(path)

    require(
        path.stat().st_size == asset["size"],
        "Asset size mismatch."
    )

    print("Recovered and verified:", path.name)

    return path

def recover(tag, prefix, suffix):
    matches = [
        a for a in release_assets(tag)
        if a["name"].startswith(prefix)
        and a["name"].endswith(suffix)
    ]

    require(
        len(matches) == 1,
        f"Missing or ambiguous artifact: {prefix}"
    )

    return download(matches[0])

PACKAGE = recover(
    "stage6b-locked-baselines-v1",
    "stage6b_reproducibility_package",
    ".zip"
)

PREV_SUMMARY = recover(
    "stage26-final-bottleneck-investigation-v1",
    "stage26_final_summary_",
    ".json"
)

HISTORICAL = recover(
    "stage9b-final-model-recovery-v1",
    "stage9b_aligned_predictions_",
    ".npz"
)

# ================================================================
# STEP 378 — LOCKED DEVELOPMENT DATA
# ================================================================

section("STEP 378 — LOCKED DEVELOPMENT DATA")

def zipread(path, suffix):
    with zipfile.ZipFile(path) as z:
        matches = [
            n for n in z.namelist()
            if n.endswith(suffix)
        ]

        require(
            len(matches) == 1,
            f"Missing partition: {suffix}"
        )

        return z.read(matches[0])

raw_paths = [
    p for p in INPUT.rglob("BECS Dataset.csv")
    if sha(p) == RAW_SHA
]

require(
    bool(raw_paths),
    "Original verified BECS dataset not found."
)

RAW = pd.read_csv(raw_paths[0])

def label_id(x):
    s = str(x).strip()
    if s in ["0", "1", "2"]:
        return int(s)
    if s in ["0.0", "1.0", "2.0"]:
        return int(float(s))
    return LABEL_MAP.get(s.title(), -1)

DATA = {}

for split in ["train", "val"]:

    frame = pd.read_csv(
        io.BytesIO(
            zipread(
                PACKAGE,
                f"partitions/seed42_{split}.csv"
            )
        ),
        dtype={"sample_id": str}
    )

    frame["text_norm"] = RAW.iloc[
        frame.raw_row_id.to_numpy(dtype=int)
    ].Bangla.map(normalize).to_numpy()

    require(
        np.array_equal(
            frame.text_norm.map(text_hash),
            frame.sample_id
        ),
        f"Membership mismatch: {split}"
    )

    frame["label_id"] = frame.Label.map(label_id)

    require(
        frame.label_id.isin([0, 1, 2]).all(),
        "Invalid labels."
    )

    frame["official_text"] = (
        frame.text_norm.map(bn_normalize)
    )

    DATA[split] = frame.reset_index(drop=True)

TRAIN = DATA["train"]
VAL = DATA["val"]

require(len(TRAIN) == 9204, "Train mismatch.")
require(len(VAL) == 1840, "Validation mismatch.")

require(
    not set(TRAIN.sample_id).intersection(VAL.sample_id),
    "Sample leakage."
)

require(
    not set(TRAIN.group_id).intersection(VAL.group_id),
    "Group leakage."
)

YTR = TRAIN.label_id.to_numpy(dtype=int)
YVA = VAL.label_id.to_numpy(dtype=int)

del RAW
gc.collect()

print("Training samples:", len(TRAIN))
print("Validation samples:", len(VAL))
print("Test evaluation: NO")
print("External evaluation: NO")

# ================================================================
# STEP 379 — MODEL REVISION AND PROTOCOL LOCK
# ================================================================

section("STEP 379 — MODEL REVISION LOCK")

hf = HfApi()

LOCK_PATH = AUDIT / "stage27_config.json"

if LOCK_PATH.exists():

    CONFIG = json.loads(LOCK_PATH.read_text())

    require(
        CONFIG["raw_sha256"] == RAW_SHA,
        "Existing configuration mismatch."
    )

    SPECS = CONFIG["models"]

else:

    for name, spec in SPECS.items():

        info = hf.model_info(spec["repo"])

        spec["revision"] = info.sha

        require(
            bool(spec["revision"]),
            f"Cannot pin revision: {name}"
        )

        print(
            name,
            spec["repo"],
            spec["revision"]
        )

    CONFIG = {
        "stage": 27,
        "seed": SEED,
        "max_length": MAXLEN,
        "epochs": EPOCHS,
        "effective_batch": EFFECTIVE_BATCH,
        "lr": LR,
        "weight_decay": WD,
        "warmup": WARMUP,
        "gradient_clip": CLIP,
        "raw_sha256": RAW_SHA,
        "partition_package_sha256": sha(PACKAGE),
        "models": SPECS,
        "historical_best": HISTORICAL_BEST,
        "checkpoint_dtype": "float16",
        "selection_metric": "validation_macro_f1",
        "test_evaluation": False,
        "external_evaluation": False
    }

    save_json(LOCK_PATH, CONFIG)

CONFIG_HASH = text_hash(
    json.dumps(CONFIG, sort_keys=True)
)

print("Protocol SHA256:", CONFIG_HASH)

# Identical effective-batch ordering for every backbone.

rng = np.random.default_rng(SEED)

ORDERS = [
    rng.permutation(len(TRAIN))
    for _ in range(EPOCHS)
]

TOTAL_UPDATES = (
    EPOCHS
    * math.ceil(len(TRAIN) / EFFECTIVE_BATCH)
)

# ================================================================
# STEP 380 — PERMANENT PRIVATE CHECKPOINT VAULT
# ================================================================

section("STEP 380 — PRIVATE CHECKPOINT VAULT")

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
            "name": "Stage 27 Alternative Backbone Screening",
            "draft": False,
            "prerelease": False
        }
    ).json()
else:
    response.raise_for_status()
    RELEASE = response.json()

REMOTE = {}

def current_assets():
    return paginate(
        f"{PRIVAPI}/releases/{RELEASE['id']}/assets"
    )

def upload(path):

    path = Path(path)
    digest = sha(path)

    name = (
        f"{path.stem}_{digest[:12]}"
        f"{path.suffix}"
    )

    require(
        path.stat().st_size < 2 * 1024**3,
        f"GitHub asset exceeds size limit: {path.name}"
    )

    existing = [
        a for a in current_assets()
        if a["name"] == name
    ]

    if existing:
        asset = existing[0]
    else:
        with open(path, "rb") as f:
            r = SESSION.post(
                RELEASE["upload_url"].split("{")[0],
                params={"name": name},
                headers={
                    "Content-Type": "application/octet-stream"
                },
                data=f,
                timeout=1800
            )

        r.raise_for_status()
        asset = r.json()

    remote = api(
        "GET",
        f"{PRIVAPI}/releases/assets/{asset['id']}"
    ).json()

    require(
        remote.get("digest") == "sha256:" + digest,
        "Remote SHA256 verification failed."
    )

    require(
        remote["size"] == path.stat().st_size,
        "Remote size mismatch."
    )

    REMOTE[name] = {
        "name": name,
        "asset_id": remote["id"],
        "sha256": digest,
        "size_bytes": remote["size"]
    }

    print("Remote verified:", name)

    return name


# STEP 381 — MATCHED TRAINING ENGINE
# ================================================================

section("STEP 381 — MATCHED TRAINING ENGINE")

def metrics(y, probabilities):

    probabilities = np.asarray(
        probabilities,
        dtype=np.float64
    ).copy()

    probabilities /= probabilities.sum(
        axis=1, keepdims=True
    )

    pred = probabilities.argmax(axis=1)

    p, r, f, _ = precision_recall_fscore_support(
        y, pred,
        labels=[0, 1, 2],
        zero_division=0
    )

    confidence = probabilities.max(axis=1)
    correct = pred == y

    ece = 0.0

    edges = np.linspace(0, 1, 16)

    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (
            (confidence > lo)
            & (confidence <= hi)
        )

        if mask.any():
            ece += mask.mean() * abs(
                confidence[mask].mean()
                - correct[mask].mean()
            )

    return {
        "accuracy": float(correct.mean()),
        "macro_f1": macro(y, pred),
        "negative_f1": float(f[0]),
        "neutral_f1": float(f[1]),
        "positive_f1": float(f[2]),
        "macro_precision": float(p.mean()),
        "macro_recall": float(r.mean()),
        "nll": float(
            log_loss(y, probabilities, labels=[0,1,2])
        ),
        "brier": float(
            np.mean(
                np.sum(
                    (probabilities-np.eye(3)[y])**2,
                    axis=1
                )
            )
        ),
        "ece": float(ece)
    }

def recover_completed(name):

    candidates = [
        a for a in current_assets()
        if a["name"].startswith(
            f"{name}_seed{SEED}_completed_"
        )
        and a["name"].endswith(".json")
    ]

    for asset in candidates:

        path = download(asset)
        meta = json.loads(path.read_text())

        if meta.get("config_hash") != CONFIG_HASH:
            continue

        available = {
            a["name"]: a for a in current_assets()
        }

        for key in [
            "checkpoint_asset",
            "prediction_asset",
            "tokenizer_asset"
        ]:

            require(
                meta[key] in available,
                f"Missing asset: {key}"
            )

            remote = available[meta[key]]

            require(
                remote["digest"]
                == "sha256:" + meta[
                    key.replace("_asset", "_sha256")
                ],
                f"Remote integrity failure: {key}"
            )

        local = download(
            available[meta["prediction_asset"]]
        )

        destination = (
            PRED / f"{name}_seed{SEED}_val.npz"
        )

        shutil.copy2(local, destination)

        with np.load(
            destination, allow_pickle=False
        ) as p:

            require(
                np.array_equal(
                    p["sample_id"],
                    VAL.sample_id.to_numpy(dtype=str)
                ),
                "Recovered prediction ID mismatch."
            )

            require(
                np.array_equal(p["labels"], YVA),
                "Recovered prediction label mismatch."
            )

        save_json(
            CKPT / f"{name}_seed{SEED}_completed.json",
            meta
        )

        print("Completed model recovered:", name)

        return meta

    return None

def tokenize(tokenizer, texts):

    texts = list(texts)

    enc = tokenizer(
        texts,
        max_length=MAXLEN,
        padding="max_length",
        truncation=True,
        return_tensors="pt"
    )

    lengths = []

    for start in range(0, len(texts), 512):

        tokenized = tokenizer(
            texts[start:start+512],
            truncation=False,
            padding=False,
            verbose=False
        )

        lengths.extend(
            len(ids)
            for ids in tokenized["input_ids"]
        )

    lengths = np.asarray(lengths)

    report = {
        "samples": len(texts),
        "mean_tokens": float(lengths.mean()),
        "median_tokens": float(np.median(lengths)),
        "p95_tokens": float(np.quantile(lengths, .95)),
        "truncation_fraction": float(
            (lengths > MAXLEN).mean()
        ),
        "unknown_token_fraction": None
    }

    unk = tokenizer.unk_token_id

    if unk is not None:

        valid = enc["attention_mask"].bool()

        report["unknown_token_fraction"] = float(
            (
                (enc["input_ids"] == unk)
                & valid
            ).sum().item()
            / valid.sum().item()
        )

    return enc, report

def move_batch(enc, idx):
    return {
        k: v[idx].to(DEVICE)
        for k, v in enc.items()
    }

@torch.no_grad()
def evaluate(model, enc):

    model.eval()

    chunks = []

    for start in range(0, len(YVA), 16):

        idx = np.arange(
            start,
            min(start+16, len(YVA))
        )

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16
        ):
            logits = model(
                **move_batch(enc, idx)
            ).logits

        chunks.append(
            logits.float().cpu().numpy()
        )

    logits = np.concatenate(chunks)

    require(
        np.isfinite(logits).all(),
        "Nonfinite validation logits."
    )

    probs = softmax(
        logits.astype(np.float64),
        axis=1
    )

    return logits, probs, metrics(YVA, probs)

def train_model(name, spec):

    recovered = recover_completed(name)

    if recovered is not None:
        return recovered

    section(f"TRAINING {name}")

    started = time.time()

    set_seed(SEED)

    cache = ROOT / "temporary_hf_cache" / name
    cache.mkdir(parents=True, exist_ok=True)

    repo = spec["repo"]
    revision = spec["revision"]

    tokenizer = AutoTokenizer.from_pretrained(
        repo,
        revision=revision,
        cache_dir=str(cache),
        trust_remote_code=False
    )

    text_column = (
        "official_text"
        if spec["official_normalizer"]
        else "text_norm"
    )

    tr_enc, tr_audit = tokenize(
        tokenizer, TRAIN[text_column]
    )

    va_enc, va_audit = tokenize(
        tokenizer, VAL[text_column]
    )

    # Record token-level leakage, rather than
    # silently altering the locked evaluation cohort.

    tr_keys = {
        tuple(row)
        for row in tr_enc["input_ids"].tolist()
    }

    token_overlap = sum(
        tuple(row) in tr_keys
        for row in va_enc["input_ids"].tolist()
    )

    print("Token-level validation overlap:", token_overlap)
    print("Training token audit:", tr_audit)
    print("Validation token audit:", va_audit)

    model = (
        AutoModelForSequenceClassification
        .from_pretrained(
            repo,
            revision=revision,
            cache_dir=str(cache),
            num_labels=3,
            id2label=dict(enumerate(LABELS)),
            label2id=LABEL_MAP,
            trust_remote_code=False
        )
        .to(DEVICE)
    )

    # GradScaler requires FP32 trainable parameters.
    model = model.float()

    assert all(
        p.dtype == torch.float32
        for p in model.parameters()
        if p.requires_grad
    ), "Trainable parameters must be FP32."

    if spec["gradient_checkpointing"]:
        model.gradient_checkpointing_enable()

    parameter_count = sum(
        p.numel() for p in model.parameters()
    )

    if name == "XLM-R-Large":
        # Adafactor avoids the much larger AdamW
        # optimizer-state allocation for this model.
        from transformers import Adafactor

        optimizer = Adafactor(
            model.parameters(),
            lr=LR,
            relative_step=False,
            scale_parameter=False,
            warmup_init=False,
            weight_decay=WD,
            clip_threshold=1.0
        )

        optimizer_name = "Adafactor"

    else:

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=LR,
            weight_decay=WD,
            foreach=False
        )

        optimizer_name = "AdamW"

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(
            TOTAL_UPDATES * WARMUP
        ),
        num_training_steps=TOTAL_UPDATES
    )

    scaler = torch.amp.GradScaler("cuda")

    micro = int(spec["microbatch"])

    best_f1 = -1.0
    best_epoch = None

    history = []

    attempts = 0
    successful_updates = 0

    best_path = CKPT / f"{name}_seed{SEED}_model.pt"

    pred_path = PRED / f"{name}_seed{SEED}_val.npz"

    torch.cuda.reset_peak_memory_stats()

    for epoch, order in enumerate(ORDERS, start=1):

        model.train()

        total_loss = 0.0

        for step, start in enumerate(
            range(0, len(order), EFFECTIVE_BATCH),
            start=1
        ):

            window = order[
                start:start+EFFECTIVE_BATCH
            ]

            optimizer.zero_grad(set_to_none=True)

            step_loss = 0.0

            for inner in range(0, len(window), micro):

                idx = window[inner:inner+micro]

                labels = torch.tensor(
                    YTR[idx],
                    dtype=torch.long,
                    device=DEVICE
                )

                with torch.autocast(
                    device_type="cuda",
                    dtype=torch.float16
                ):

                    logits = model(
                        **move_batch(tr_enc, idx)
                    ).logits

                    loss = F.cross_entropy(
                        logits.float(),
                        labels,
                        reduction="sum"
                    ) / len(window)

                require(
                    torch.isfinite(loss).item(),
                    "Nonfinite training loss."
                )

                scaler.scale(loss).backward()

                step_loss += loss.detach().item()

            scaler.unscale_(optimizer)

            torch.nn.utils.clip_grad_norm_(
                model.parameters(), CLIP
            )

            old_scale = scaler.get_scale()

            scaler.step(optimizer)
            scaler.update()

            attempts += 1

            if scaler.get_scale() >= old_scale:

                scheduler.step()
                successful_updates += 1

            total_loss += step_loss

            if step % 100 == 0:

                print(
                    f"{name} epoch {epoch}/{EPOCHS} "
                    f"step {step} "
                    f"loss={total_loss/step:.4f}",
                    flush=True
                )

        logits, probs, result = evaluate(
            model, va_enc
        )

        history.append({
            "model": name,
            "epoch": epoch,
            "training_loss": total_loss/step,
            **result,
            "attempted_updates": attempts,
            "successful_updates": successful_updates
        })

        print(
            f"{name} epoch {epoch}: "
            f"macro-F1={result['macro_f1']:.6f}, "
            f"neutral-F1={result['neutral_f1']:.6f}"
        )

        if result["macro_f1"] > best_f1:

            best_epoch = epoch
            best_f1 = result["macro_f1"]

            state = {
                k: (
                    v.detach().cpu().half()
                    if torch.is_floating_point(v)
                    else v.detach().cpu()
                )
                for k, v in model.state_dict().items()
            }

            torch.save(state, best_path)

            del state

            best_original_result = result.copy()

    require(
        attempts == TOTAL_UPDATES,
        "Update budget mismatch."
    )

    peak_memory = (
        torch.cuda.max_memory_allocated()
        / 1024**3
    )

    # Evaluate the actual archived FP16 checkpoint.

    state = torch.load(
        best_path,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(state, strict=True)

    del state

    logits, probs, result = evaluate(
        model, va_enc
    )

    replay_delta = (
        result["macro_f1"]
        - best_original_result["macro_f1"]
    )

    np.savez_compressed(
        pred_path,
        sample_id=VAL.sample_id.to_numpy(dtype=str),
        labels=YVA,
        logits=logits,
        probabilities=probs
    )

    tokenizer_folder = ROOT / "tokenizers" / name

    tokenizer_folder.mkdir(
        parents=True,
        exist_ok=True
    )

    tokenizer.save_pretrained(tokenizer_folder)
    model.config.save_pretrained(tokenizer_folder)

    tokenizer_zip = (
        ROOT / f"{name}_tokenizer_config.zip"
    )

    with zipfile.ZipFile(
        tokenizer_zip,
        "w",
        compression=zipfile.ZIP_DEFLATED
    ) as z:

        for p in tokenizer_folder.rglob("*"):

            if p.is_file():
                z.write(
                    p,
                    p.relative_to(tokenizer_folder)
                )

    checkpoint_asset = upload(best_path)
    prediction_asset = upload(pred_path)
    tokenizer_asset = upload(tokenizer_zip)

    meta = {
        "model": name,
        "backbone": repo,
        "revision": revision,
        "config_hash": CONFIG_HASH,
        "seed": SEED,
        "optimizer": optimizer_name,
        "best_epoch": best_epoch,
        "parameters": parameter_count,
        "microbatch": micro,
        "gradient_checkpointing":
            spec["gradient_checkpointing"],
        "attempted_updates": attempts,
        "successful_updates": successful_updates,
        "best_original_result":
            best_original_result,
        "result": result,
        "fp16_replay_f1_delta":
            float(replay_delta),
        "token_level_validation_overlap":
            int(token_overlap),
        "train_token_audit": tr_audit,
        "val_token_audit": va_audit,
        "peak_gpu_memory_gib": peak_memory,
        "history": history,
        "checkpoint_asset": checkpoint_asset,
        "checkpoint_sha256": sha(best_path),
        "prediction_asset": prediction_asset,
        "prediction_sha256": sha(pred_path),
        "tokenizer_asset": tokenizer_asset,
        "tokenizer_sha256": sha(tokenizer_zip),
        "runtime_minutes": (time.time()-started)/60
    }

    meta_path = (
        CKPT / f"{name}_seed{SEED}_completed.json"
    )

    save_json(meta_path, meta)
    upload(meta_path)

    print("COMPLETED:", name)
    print("ARCHIVED MACRO-F1:", result["macro_f1"])

    del model, optimizer, scheduler, scaler
    del tr_enc, va_enc, tokenizer

    gc.collect()
    torch.cuda.empty_cache()

    # All completed assets are remotely verified.
    # Remove large temporary copies to save space.

    best_path.unlink()

    shutil.rmtree(
        cache,
        ignore_errors=True
    )

    return meta

# ================================================================
