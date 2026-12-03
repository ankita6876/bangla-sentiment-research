def train_oof29(name, spec):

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

    if name.startswith("XLM-R-Large"):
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

        if epoch == EPOCHS:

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
