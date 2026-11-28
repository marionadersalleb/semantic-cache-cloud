"""Domain adaptation of the embedding model for the caching task (proposed approach).

The pre-trained all-MiniLM-L6-v2 measures general sentence similarity. A semantic cache needs a narrower
notion: "would the same answer be correct for both questions?". Following Gill et al. (LangCache,
arXiv:2504.02268) we fine-tune the bi-encoder on labelled question pairs with Online Contrastive Loss,
which pulls duplicate pairs together and pushes hard non-duplicates apart.

Training uses the TRAIN split only. Pairs whose questions also occur in the validation or test split are
removed first, so no test question is ever seen during training.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)


def leakage_free_train(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    held_out = set(pd.concat([val.q1, val.q2, test.q1, test.q2]).str.lower())
    keep = ~(train.q1.str.lower().isin(held_out) | train.q2.str.lower().isin(held_out))
    return train[keep].reset_index(drop=True), int((~keep).sum())


def finetune(cfg: dict, train: pd.DataFrame, out_dir: Path, max_pairs: int | None = None) -> dict:
    """Fine-tune the base model and save it to out_dir. Returns a small report."""
    import torch
    from sentence_transformers import InputExample, SentenceTransformer, losses
    from torch.utils.data import DataLoader

    ft = cfg["finetune"]
    torch.manual_seed(cfg["seed"])
    if max_pairs:
        train = train.sample(min(max_pairs, len(train)), random_state=cfg["seed"])
    model = SentenceTransformer(cfg["embedding_model"], device="cpu")
    examples = [InputExample(texts=[r.q1, r.q2], label=int(r.label)) for r in train.itertuples()]
    loader = DataLoader(examples, shuffle=True, batch_size=ft["batch_size"])
    loss = losses.OnlineContrastiveLoss(model, margin=ft["margin"])
    steps = len(loader) * ft["epochs"]
    log.info("fine-tuning on %d pairs, %d steps (batch %d, %d epoch(s))", len(examples), steps, ft["batch_size"], ft["epochs"])
    t0 = time.perf_counter()
    model.fit(
        train_objectives=[(loader, loss)],
        epochs=ft["epochs"],
        warmup_steps=int(0.1 * steps),
        optimizer_params={"lr": ft["learning_rate"]},
        show_progress_bar=False,
    )
    seconds = time.perf_counter() - t0
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save(str(out_dir))
    log.info("fine-tuning finished in %.1fs, model saved to %s", seconds, out_dir)
    return {"pairs": len(examples), "steps": steps, "epochs": ft["epochs"], "batch_size": ft["batch_size"],
            "learning_rate": ft["learning_rate"], "margin": ft["margin"], "loss": "OnlineContrastiveLoss",
            "train_seconds": round(seconds, 1)}
