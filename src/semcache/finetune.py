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
import tempfile
import time
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)


def leakage_free_train(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    held_out = set(pd.concat([val.q1, val.q2, test.q1, test.q2]).str.lower())
    keep = ~(train.q1.str.lower().isin(held_out) | train.q2.str.lower().isin(held_out))
    return train[keep].reset_index(drop=True), int((~keep).sum())


def finetune(cfg: dict, train: pd.DataFrame, out_dir: Path, seed: int | None = None, max_pairs: int | None = None) -> dict:
    """Fine-tune the base model with an explicit training seed and save it to out_dir."""
    from datasets import Dataset
    from sentence_transformers import SentenceTransformer, losses

    ft = cfg["finetune"]
    seed = cfg["seed"] if seed is None else seed
    if max_pairs:
        train = train.sample(min(max_pairs, len(train)), random_state=seed)
    model = SentenceTransformer(cfg["embedding_model"], device="cpu")
    ds = Dataset.from_dict({"sentence1": train.q1.tolist(), "sentence2": train.q2.tolist(),
                            "label": train.label.astype(int).tolist()})
    loss = losses.OnlineContrastiveLoss(model, margin=ft["margin"])
    try:
        return _train_with_trainer(cfg, model, ds, loss, out_dir, seed)
    except (TypeError, ImportError, AttributeError) as exc:   # API mismatch -> older, still-supported fit()
        log.warning("SentenceTransformerTrainer path failed (%s); falling back to model.fit", exc)
        return _train_with_fit(cfg, model, train, loss, out_dir, seed)


def _train_with_trainer(cfg, model, ds, loss, out_dir: Path, seed: int) -> dict:
    from sentence_transformers.trainer import SentenceTransformerTrainer
    from sentence_transformers.training_args import SentenceTransformerTrainingArguments

    ft = cfg["finetune"]
    with tempfile.TemporaryDirectory() as tmp:
        args = SentenceTransformerTrainingArguments(
            output_dir=tmp,
            num_train_epochs=ft["epochs"],
            per_device_train_batch_size=ft["batch_size"],
            learning_rate=ft["learning_rate"],
            warmup_ratio=0.1,
            seed=seed,            # controls shuffling and dropout -> different seeds give independent runs
            data_seed=seed,
            save_strategy="no",
            logging_steps=50,
            report_to="none",
            use_cpu=True,
        )
        trainer = SentenceTransformerTrainer(model=model, args=args, train_dataset=ds, loss=loss)
        steps = len(trainer.get_train_dataloader()) * ft["epochs"]
        log.info("fine-tuning seed=%d on %d pairs, %d steps (batch %d, %d epoch(s))",
                 seed, len(ds), steps, ft["batch_size"], ft["epochs"])
        t0 = time.perf_counter()
        out = trainer.train()
        seconds = time.perf_counter() - t0
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save(str(out_dir))
    log.info("fine-tuning seed=%d finished in %.1fs (loss %.4f), saved to %s", seed, seconds, out.training_loss, out_dir)
    return {"seed": seed, "pairs": len(ds), "steps": steps, "epochs": ft["epochs"], "batch_size": ft["batch_size"],
            "learning_rate": ft["learning_rate"], "margin": ft["margin"], "loss": "OnlineContrastiveLoss",
            "final_train_loss": round(float(out.training_loss), 4), "train_seconds": round(seconds, 1)}


def _train_with_fit(cfg, model, train: pd.DataFrame, loss, out_dir: Path, seed: int) -> dict:
    import torch
    from sentence_transformers import InputExample
    from torch.utils.data import DataLoader

    ft = cfg["finetune"]
    torch.manual_seed(seed)
    examples = [InputExample(texts=[r.q1, r.q2], label=int(r.label)) for r in train.itertuples()]
    loader = DataLoader(examples, shuffle=True, batch_size=ft["batch_size"])
    steps = len(loader) * ft["epochs"]
    t0 = time.perf_counter()
    model.fit(train_objectives=[(loader, loss)], epochs=ft["epochs"], warmup_steps=int(0.1 * steps),
              optimizer_params={"lr": ft["learning_rate"]}, show_progress_bar=False)
    seconds = time.perf_counter() - t0
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save(str(out_dir))
    return {"seed": seed, "pairs": len(examples), "steps": steps, "epochs": ft["epochs"], "batch_size": ft["batch_size"],
            "learning_rate": ft["learning_rate"], "margin": ft["margin"], "loss": "OnlineContrastiveLoss",
            "trainer": "fit (seed may not change shuffling)", "train_seconds": round(seconds, 1)}
