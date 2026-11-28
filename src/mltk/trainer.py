"""Odporny silnik treningowy z atomowymi checkpointami, SIGTERM=75 i ścisłym wznowieniem."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import signal
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from peft import (
    LoraConfig,
    get_peft_model,
    get_peft_model_state_dict,
    set_peft_model_state_dict,
)
from transformers import AutoModelForCausalLM, AutoTokenizer, GPT2Config, GPT2LMHeadModel

EXIT_PAUSED = 75

TRAINER_CODE_VERSION = "2"


class ResumeError(RuntimeError):
    """Błąd ścisłego wznawiania treningu (nigdy nie wolno po cichu zaczynać od zera)."""


class ByteLevelSimpleTokenizer:
    """Prosty, w pełni deterministyczny tokenizer bajtowy offline (bez pobierania z sieci)."""

    PAD_ID = 0
    BOS_ID = 1
    EOS_ID = 2
    UNK_ID = 3
    VOCAB_SIZE = 260

    def __init__(self) -> None:
        self.pad_token_id = self.PAD_ID
        self.bos_token_id = self.BOS_ID
        self.eos_token_id = self.EOS_ID
        self.unk_token_id = self.UNK_ID
        self.vocab_size = self.VOCAB_SIZE

    def encode(self, text: str, max_length: int = 64) -> list[int]:
        raw = text.encode("utf-8")
        budget = max(1, max_length - 2)
        body = [b + 4 for b in raw[:budget]]
        return [self.BOS_ID, *body, self.EOS_ID]

    def decode(self, token_ids: list[int]) -> str:
        raw_bytes = bytes(tid - 4 for tid in token_ids if 4 <= tid < self.VOCAB_SIZE)
        return raw_bytes.decode("utf-8", errors="replace")

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        meta = {
            "type": "byte_level_simple",
            "vocab_size": self.vocab_size,
            "pad_token_id": self.pad_token_id,
            "bos_token_id": self.bos_token_id,
            "eos_token_id": self.eos_token_id,
            "unk_token_id": self.unk_token_id,
        }
        _atomic_write_json(directory / "simple_tokenizer.json", meta)

    @classmethod
    def load(cls, directory: Path) -> "ByteLevelSimpleTokenizer":
        meta_path = directory / "simple_tokenizer.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"Brak pliku tokenizera: {meta_path}")
        return cls()


@dataclass
class TrainConfig:
    """Jawna konfiguracja treningu z zachowaniem powtarzalności i twardych zasad bezpieczeństwa."""

    run_dir: Path | str
    train_file: Path | str
    val_file: Path | str
    seed: int = 42
    max_steps: int = 10
    batch_size: int = 2
    lr: float = 5e-4
    checkpoint_every: int = 2
    eval_every: int = 2
    keep_last_checkpoints: int = 3
    lora_r: int = 4
    lora_alpha: int = 8
    max_seq_len: int = 64
    model_name_or_path: str | None = None
    resume: bool = False
    smoke_test: bool = False
    stop_after_step: int | None = None
    step_sleep_s: float = 0.0


def _fsync_dir(path: Path) -> None:
    try:
        fd = os.open(str(path), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def _atomic_write_bytes(target: Path, data: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / f".{target.name}.tmp.{os.getpid()}.{time.time_ns()}"
    with tmp.open("wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, target)
    _fsync_dir(target.parent)


def _atomic_write_json(target: Path, payload: dict[str, Any]) -> None:
    encoded = (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    _atomic_write_bytes(target, encoded)


def _atomic_replace_dir(tmp_dir: Path, final_dir: Path) -> None:
    final_dir.parent.mkdir(parents=True, exist_ok=True)
    for root, _, files in os.walk(tmp_dir):
        for fname in files:
            fpath = Path(root) / fname
            with fpath.open("rb") as fh:
                os.fsync(fh.fileno())
        _fsync_dir(Path(root))

    backup_dir: Path | None = None
    if final_dir.exists():
        backup_dir = final_dir.parent / f".{final_dir.name}.old.{os.getpid()}.{time.time_ns()}"
        os.replace(final_dir, backup_dir)
    try:
        os.replace(tmp_dir, final_dir)
        _fsync_dir(final_dir.parent)
    except Exception:
        if backup_dir is not None and backup_dir.exists() and not final_dir.exists():
            os.replace(backup_dir, final_dir)
        raise
    finally:
        if backup_dir is not None and backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_fingerprint(cfg: TrainConfig) -> str:
    """Liczy stabilny odcisk SHA256 danych wejściowych oraz kluczowych parametrów treningu."""
    train_path = Path(cfg.train_file)
    val_path = Path(cfg.val_file)
    payload = {
        "train_sha256": _sha256_file(train_path),
        "val_sha256": _sha256_file(val_path),
        "seed": cfg.seed,
        "batch_size": cfg.batch_size,
        "lr": cfg.lr,
        "lora_r": cfg.lora_r,
        "lora_alpha": cfg.lora_alpha,
        "max_seq_len": cfg.max_seq_len,
        "model_name_or_path": cfg.model_name_or_path or "offline_tiny_gpt2",
        "trainer_code_version": TRAINER_CODE_VERSION,
    }
    raw = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _cuda_rng_states() -> list[Any] | None:
    """Zwraca stany RNG wszystkich urządzeń CUDA albo None, gdy CUDA nie jest dostępne."""
    try:
        if torch.cuda.is_available():
            return [torch.cuda.get_rng_state(device) for device in range(torch.cuda.device_count())]
    except Exception:
        pass
    return None


def _restore_cuda_rng_states(states: list[Any] | None) -> None:
    """Odtwarza stany RNG CUDA (best effort; brak stanów przy wznowieniu na CPU jest tolerowany)."""
    if not states:
        return
    try:
        for device, state in enumerate(states):
            torch.cuda.set_rng_state(state, device)
    except Exception:
        pass


def _extract_record_text(obj: dict[str, Any]) -> str:
    if isinstance(obj.get("text"), str) and obj["text"].strip():
        return obj["text"]
    if "messages" in obj and isinstance(obj["messages"], list):
        parts = []
        for msg in obj["messages"]:
            if isinstance(msg, dict):
                role = str(msg.get("role", "user"))
                content = str(msg.get("content", ""))
                parts.append(f"{role}: {content}")
        return "\n".join(parts)
    prompt = obj.get("prompt") or obj.get("instruction") or obj.get("input") or ""
    completion = obj.get("completion") or obj.get("output") or obj.get("response") or ""
    if prompt or completion:
        return f"{prompt}\n{completion}".strip()
    return json.dumps(obj, ensure_ascii=False, sort_keys=True)


def _load_jsonl_texts(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"Brak pliku danych: {path}")
    texts: list[str] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Niepoprawny JSON w {path}:{line_no}: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"Wiersz {line_no} w {path} musi być obiektem JSON.")
            texts.append(_extract_record_text(obj))
    if not texts:
        raise ValueError(f"Plik danych {path} nie zawiera żadnych przykładów.")
    return texts


def _encode_dataset(
    texts: list[str],
    tokenizer: Any,
    max_seq_len: int,
) -> list[list[int]]:
    encoded: list[list[int]] = []
    if isinstance(tokenizer, ByteLevelSimpleTokenizer):
        for txt in texts:
            ids = tokenizer.encode(txt, max_length=max_seq_len)
            if len(ids) < 2:
                ids = [tokenizer.BOS_ID, tokenizer.EOS_ID]
            encoded.append(ids)
    else:
        for txt in texts:
            ids = tokenizer.encode(txt, truncation=True, max_length=max_seq_len)
            if len(ids) < 2:
                eos = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
                ids = [eos, eos]
            encoded.append(ids)
    return encoded


def _collate_batch(
    sequences: list[list[int]],
    pad_token_id: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    max_len = max(len(seq) for seq in sequences)
    input_ids = torch.full((len(sequences), max_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((len(sequences), max_len), dtype=torch.long)
    labels = torch.full((len(sequences), max_len), -100, dtype=torch.long)

    for idx, seq in enumerate(sequences):
        length = len(seq)
        tensor_seq = torch.tensor(seq, dtype=torch.long)
        input_ids[idx, :length] = tensor_seq
        attention_mask[idx, :length] = 1
        labels[idx, :length] = tensor_seq

    return input_ids, attention_mask, labels


def _build_lora_config(cfg: TrainConfig, model_type: str) -> LoraConfig:
    if model_type == "gpt2":
        return LoraConfig(
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            target_modules=["c_attn"],
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
            fan_in_fan_out=True,
        )
    return LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        target_modules="all-linear",
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
    )


def _create_or_load_base_and_tokenizer(
    cfg: TrainConfig,
    run_dir: Path,
    for_resume: bool,
) -> tuple[Any, Any, str]:
    base_dir = run_dir / "base_model"
    tok_dir = run_dir / "tokenizer"

    if for_resume:
        if not base_dir.exists():
            raise ResumeError(
                f"Brak zapisanego modelu bazowego w {base_dir}. "
                "Wznowienie przerwane (nigdy nie zaczynamy po cichu od zera)."
            )
        base_model = AutoModelForCausalLM.from_pretrained(base_dir)
        if (tok_dir / "simple_tokenizer.json").exists():
            tokenizer: Any = ByteLevelSimpleTokenizer.load(tok_dir)
        elif tok_dir.exists():
            tokenizer = AutoTokenizer.from_pretrained(tok_dir)
        else:
            raise ResumeError(f"Brak zapisanego tokenizera w {tok_dir}.")
        return base_model, tokenizer, getattr(base_model.config, "model_type", "gpt2")

    if cfg.model_name_or_path:
        tokenizer = AutoTokenizer.from_pretrained(cfg.model_name_or_path)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        base_model = AutoModelForCausalLM.from_pretrained(cfg.model_name_or_path)
        base_dir.mkdir(parents=True, exist_ok=True)
        tok_dir.mkdir(parents=True, exist_ok=True)
        base_model.save_pretrained(base_dir, safe_serialization=True)
        tokenizer.save_pretrained(tok_dir)
        return base_model, tokenizer, getattr(base_model.config, "model_type", "causal_lm")

    tokenizer = ByteLevelSimpleTokenizer()
    gpt_cfg = GPT2Config(
        vocab_size=tokenizer.vocab_size,
        n_positions=cfg.max_seq_len,
        n_embd=32,
        n_layer=2,
        n_head=2,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
        resid_pdrop=0.0,
        embd_pdrop=0.0,
        attn_pdrop=0.0,
    )
    base_model = GPT2LMHeadModel(gpt_cfg)
    base_dir.mkdir(parents=True, exist_ok=True)
    base_model.save_pretrained(base_dir, safe_serialization=True)
    tokenizer.save(tok_dir)
    return base_model, tokenizer, "gpt2"


@torch.no_grad()
def _evaluate_model(
    model: Any,
    val_encoded: list[list[int]],
    pad_token_id: int,
    batch_size: int,
    device: torch.device,
) -> dict[str, Any]:
    was_training = model.training
    model.eval()
    losses: list[float] = []
    for start in range(0, len(val_encoded), batch_size):
        chunk = val_encoded[start : start + batch_size]
        input_ids, attention_mask, labels = _collate_batch(chunk, pad_token_id)
        out = model(
            input_ids=input_ids.to(device),
            attention_mask=attention_mask.to(device),
            labels=labels.to(device),
        )
        losses.append(float(out.loss.detach().cpu().item()))
    if was_training:
        model.train()
    val_loss = sum(losses) / max(1, len(losses))
    ppl = math.exp(min(val_loss, 20.0))
    return {
        "val_loss": round(val_loss, 6),
        "val_perplexity": round(ppl, 4),
        "num_samples": len(val_encoded),
    }


def _save_adapter_atomic(model: Any, target_dir: Path) -> None:
    tmp_dir = target_dir.parent / f".{target_dir.name}.tmp.{os.getpid()}.{time.time_ns()}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    try:
        model.save_pretrained(tmp_dir, safe_serialization=True)
        _atomic_replace_dir(tmp_dir, target_dir)
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise


def _save_checkpoint_atomic(
    run_dir: Path,
    model: Any,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    global_step: int,
    epoch: int,
    data_pos: int,
    epoch_indices: list[int],
    best_metric: float,
    fingerprint: str,
    history: list[dict[str, Any]],
    baseline_info: dict[str, Any],
    keep_last: int,
    critical_flag: dict[str, bool] | None = None,
) -> Path:
    if critical_flag is not None:
        critical_flag["in_critical"] = True
    try:
        return _save_checkpoint_atomic_inner(
            run_dir, model, optimizer, scheduler, global_step, epoch,
            data_pos, epoch_indices, best_metric, fingerprint,
            history, baseline_info, keep_last,
        )
    finally:
        if critical_flag is not None:
            critical_flag["in_critical"] = False


def _save_checkpoint_atomic_inner(
    run_dir: Path,
    model: Any,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    global_step: int,
    epoch: int,
    data_pos: int,
    epoch_indices: list[int],
    best_metric: float,
    fingerprint: str,
    history: list[dict[str, Any]],
    baseline_info: dict[str, Any],
    keep_last: int,
) -> Path:
    ckpt_root = run_dir / "checkpoints"
    ckpt_root.mkdir(parents=True, exist_ok=True)

    final_dir = ckpt_root / f"checkpoint-step-{global_step:06d}"
    tmp_dir = ckpt_root / f".checkpoint-step-{global_step:06d}.tmp.{os.getpid()}.{time.time_ns()}"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    try:
        adapter_tmp = tmp_dir / "adapter"
        adapter_tmp.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(adapter_tmp, safe_serialization=True)

        state = {
            "global_step": global_step,
            "epoch": epoch,
            "data_pos": data_pos,
            "epoch_indices": list(epoch_indices),
            "best_metric": best_metric,
            "fingerprint": fingerprint,
            "trainer_code_version": TRAINER_CODE_VERSION,
            "peft_state_dict": {
                k: v.detach().cpu().clone()
                for k, v in get_peft_model_state_dict(model).items()
            },
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "py_rng_state": random.getstate(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_states": _cuda_rng_states(),
            "history": list(history),
            "baseline": dict(baseline_info),
        }
        state_path = tmp_dir / "trainer_state.pt"
        torch.save(state, state_path)
        state_sha = _sha256_file(state_path)

        meta = {
            "global_step": global_step,
            "epoch": epoch,
            "data_pos": data_pos,
            "best_metric": best_metric,
            "fingerprint": fingerprint,
            "state_sha256": state_sha,
            "saved_at": datetime.now(timezone.utc).isoformat(),
        }
        _atomic_write_json(tmp_dir / "meta.json", meta)
        _atomic_replace_dir(tmp_dir, final_dir)
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise

    latest_payload = {
        "checkpoint_dir": str(final_dir),
        "global_step": global_step,
        "epoch": epoch,
        "fingerprint": fingerprint,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    _atomic_write_json(run_dir / "latest.json", latest_payload)

    # Retencja ostatnich N checkpointów.
    existing = sorted(ckpt_root.glob("checkpoint-step-*"))
    if keep_last > 0 and len(existing) > keep_last:
        for old_dir in existing[:-keep_last]:
            shutil.rmtree(old_dir, ignore_errors=True)

    return final_dir


def _load_checkpoint_strict(run_dir: Path, expected_fingerprint: str) -> dict[str, Any]:
    latest_path = run_dir / "latest.json"
    if not latest_path.exists():
        raise ResumeError(
            f"Brak pliku {latest_path}. Nie można wznowić treningu bez zapisanego checkpointu "
            "(nigdy nie zaczynamy po cichu od kroku 0)."
        )
    try:
        latest = json.loads(latest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ResumeError(f"Uszkodzony plik {latest_path}: {exc}") from exc

    ckpt_dir_raw = latest.get("checkpoint_dir")
    if not isinstance(ckpt_dir_raw, str) or not ckpt_dir_raw:
        raise ResumeError(f"Niepoprawny wpis checkpoint_dir w {latest_path}.")

    ckpt_dir = Path(ckpt_dir_raw)
    meta_path = ckpt_dir / "meta.json"
    state_path = ckpt_dir / "trainer_state.pt"
    if not ckpt_dir.exists() or not meta_path.exists() or not state_path.exists():
        raise ResumeError(
            f"Niekompletny checkpoint w {ckpt_dir}. Wymagane pliki: meta.json oraz trainer_state.pt."
        )

    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ResumeError(f"Uszkodzony plik metadanych {meta_path}: {exc}") from exc

    expected_sha = meta.get("state_sha256")
    actual_sha = _sha256_file(state_path)
    if not expected_sha or actual_sha != expected_sha:
        raise ResumeError(
            f"Uszkodzony lub ucięty plik checkpointu {state_path} "
            f"(niezgodna suma kontrolna SHA256)."
        )

    try:
        state = torch.load(state_path, map_location="cpu", weights_only=False)
    except Exception as exc:
        raise ResumeError(f"Nie udało się wczytać stanu treningu z {state_path}: {exc}") from exc

    if not isinstance(state, dict):
        raise ResumeError(f"Niepoprawny format stanu w {state_path}.")

    saved_fp = state.get("fingerprint") or meta.get("fingerprint")
    if saved_fp != expected_fingerprint:
        raise ResumeError(
            "Niezgodny fingerprint danych lub konfiguracji przy wznowieniu. "
            f"Checkpoint={saved_fp}, bieżący={expected_fingerprint}. "
            "Rozpocznij nowy katalog uruchomienia zamiast nadpisywać poprzedni."
        )

    required_keys = (
        "global_step",
        "epoch",
        "data_pos",
        "epoch_indices",
        "peft_state_dict",
        "optimizer_state_dict",
        "scheduler_state_dict",
        "py_rng_state",
        "torch_rng_state",
        "trainer_code_version",
    )
    missing = [k for k in required_keys if k not in state]
    if missing:
        raise ResumeError(f"Checkpoint {ckpt_dir} nie zawiera wymaganych pól: {missing}")

    saved_code_version = str(state.get("trainer_code_version", ""))
    if saved_code_version and saved_code_version != TRAINER_CODE_VERSION:
        raise ResumeError(
            f"Checkpoint zapisany przez inną wersję trainera ({saved_code_version} vs {TRAINER_CODE_VERSION}). "
            "Uruchom trening w nowym katalogu run_dir zamiast wznawiać niekompatybilny stan."
        )

    return state


def run_training(cfg: TrainConfig) -> dict[str, Any]:
    """Uruchamia lub wznawia trening z pełnymi atomowymi checkpointami i obsługą SIGTERM=75."""
    run_dir = Path(cfg.run_dir)
    train_path = Path(cfg.train_file)
    val_path = Path(cfg.val_file)

    if not cfg.resume:
        run_dir.mkdir(parents=True, exist_ok=True)
    elif not run_dir.exists():
        raise ResumeError(
            f"Katalog uruchomienia {run_dir} nie istnieje. "
            "Wznowienie zablokowane (brak checkpointu)."
        )

    # Sprzatanie sierot tmp po przerwanym zapisie (poprzedni proces zginal w sekcji krytycznej).
    for orphan_glob in (run_dir.glob(".checkpoint-step-*.tmp.*"), run_dir.glob(".best_adapter.tmp.*"), run_dir.glob(".final_adapter.tmp.*")):
        for orphan in orphan_glob:
            if orphan.is_dir():
                shutil.rmtree(orphan, ignore_errors=True)

    stop_requested = False
    critical_flag: dict[str, bool] = {"in_critical": False}

    def _handle_signal(signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        if critical_flag["in_critical"]:
            # Drugi SIGTERM podczas atomowego zapisu checkpointu jest ignorowany:
            # system zarządzania procesami (systemd/spot) po grace period sam wyśle SIGKILL,
            # a przerwanie zapisu w połowie zostawiłoby uszkodzony/półpełny katalog.
            return
        stop_requested = True

    prev_sigterm = signal.getsignal(signal.SIGTERM)
    prev_sigint = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    try:
        fingerprint = compute_fingerprint(cfg)
        train_texts = _load_jsonl_texts(train_path)
        val_texts = _load_jsonl_texts(val_path)

        device = torch.device("cpu")
        random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)

        base_model, tokenizer, model_type = _create_or_load_base_and_tokenizer(
            cfg=cfg,
            run_dir=run_dir,
            for_resume=cfg.resume,
        )
        pad_token_id = (
            tokenizer.pad_token_id
            if tokenizer.pad_token_id is not None
            else getattr(tokenizer, "eos_token_id", 0)
        )

        train_encoded = _encode_dataset(train_texts, tokenizer, cfg.max_seq_len)
        val_encoded = _encode_dataset(val_texts, tokenizer, cfg.max_seq_len)

        lora_cfg = _build_lora_config(cfg, model_type)
        model = get_peft_model(base_model, lora_cfg)
        model.to(device)

        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=cfg.lr,
        )
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.95)

        history: list[dict[str, Any]] = []
        if cfg.resume:
            state = _load_checkpoint_strict(run_dir, expected_fingerprint=fingerprint)
            set_peft_model_state_dict(model, state["peft_state_dict"])
            optimizer.load_state_dict(state["optimizer_state_dict"])
            scheduler.load_state_dict(state["scheduler_state_dict"])
            random.setstate(state["py_rng_state"])
            torch.set_rng_state(state["torch_rng_state"])
            _restore_cuda_rng_states(state.get("cuda_rng_states"))

            global_step = int(state["global_step"])
            epoch = int(state["epoch"])
            data_pos = int(state["data_pos"])
            epoch_indices = list(state["epoch_indices"])
            best_metric = float(state["best_metric"])
            history = list(state.get("history", []))
            baseline_path = run_dir / "baseline.json"
            if baseline_path.exists():
                baseline_info = json.loads(baseline_path.read_text(encoding="utf-8"))
            else:
                baseline_info = dict(state.get("baseline", {}))
        else:
            global_step = 0
            epoch = 0
            epoch_indices = list(range(len(train_encoded)))
            random.shuffle(epoch_indices)
            data_pos = 0

            baseline_eval = _evaluate_model(model, val_encoded, pad_token_id, cfg.batch_size, device)
            baseline_info = {
                "step": 0,
                "val_loss": baseline_eval["val_loss"],
                "val_perplexity": baseline_eval["val_perplexity"],
                "num_samples": baseline_eval["num_samples"],
                "fingerprint": fingerprint,
                "recorded_at": datetime.now(timezone.utc).isoformat(),
            }
            _atomic_write_json(run_dir / "baseline.json", baseline_info)
            best_metric = float(baseline_info["val_loss"])
            _save_adapter_atomic(model, run_dir / "best_adapter")
            _atomic_write_json(
                run_dir / "train_config.json",
                {
                    **{k: str(v) if isinstance(v, Path) else v for k, v in asdict(cfg).items()},
                    "fingerprint": fingerprint,
                },
            )

        target_steps = min(cfg.max_steps, 2) if cfg.smoke_test else cfg.max_steps
        last_saved_step = global_step if cfg.resume else -1
        latest_ckpt_path: Path | None = None

        model.train()
        while global_step < target_steps:
            batch_seqs: list[list[int]] = []
            while len(batch_seqs) < cfg.batch_size:
                if data_pos >= len(epoch_indices):
                    epoch += 1
                    epoch_indices = list(range(len(train_encoded)))
                    random.shuffle(epoch_indices)
                    data_pos = 0
                batch_seqs.append(train_encoded[epoch_indices[data_pos]])
                data_pos += 1

            input_ids, attention_mask, labels = _collate_batch(batch_seqs, pad_token_id)
            optimizer.zero_grad(set_to_none=True)
            out = model(
                input_ids=input_ids.to(device),
                attention_mask=attention_mask.to(device),
                labels=labels.to(device),
            )
            loss = out.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            global_step += 1
            step_loss = float(loss.detach().cpu().item())
            step_record: dict[str, Any] = {
                "step": global_step,
                "epoch": epoch,
                "loss": round(step_loss, 6),
                "lr": float(scheduler.get_last_lr()[0]),
            }

            if cfg.eval_every > 0 and global_step % cfg.eval_every == 0:
                eval_res = _evaluate_model(model, val_encoded, pad_token_id, cfg.batch_size, device)
                step_record["val_loss"] = eval_res["val_loss"]
                if eval_res["val_loss"] <= best_metric:
                    best_metric = float(eval_res["val_loss"])
                    _save_adapter_atomic(model, run_dir / "best_adapter")
                    _atomic_write_json(
                        run_dir / "best_metric.json",
                        {"step": global_step, "val_loss": best_metric},
                    )

            history.append(step_record)

            if cfg.step_sleep_s > 0:
                time.sleep(cfg.step_sleep_s)

            should_pause = stop_requested or (
                cfg.stop_after_step is not None and global_step >= cfg.stop_after_step
            )
            should_ckpt = (
                not cfg.smoke_test
                and cfg.checkpoint_every > 0
                and global_step % cfg.checkpoint_every == 0
            )

            if should_pause:
                latest_ckpt_path = _save_checkpoint_atomic(
                    run_dir=run_dir,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    global_step=global_step,
                    epoch=epoch,
                    data_pos=data_pos,
                    epoch_indices=epoch_indices,
                    best_metric=best_metric,
                    fingerprint=fingerprint,
                    history=history,
                    baseline_info=baseline_info,
                    keep_last=cfg.keep_last_checkpoints,
                    critical_flag=critical_flag,
                )
                return {
                    "status": "paused",
                    "exit_code": EXIT_PAUSED,
                    "global_step": global_step,
                    "epoch": epoch,
                    "best_metric": best_metric,
                    "baseline": baseline_info,
                    "latest_checkpoint": str(latest_ckpt_path),
                    "history": history,
                    "fingerprint": fingerprint,
                }

            if should_ckpt:
                latest_ckpt_path = _save_checkpoint_atomic(
                    run_dir=run_dir,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    global_step=global_step,
                    epoch=epoch,
                    data_pos=data_pos,
                    epoch_indices=epoch_indices,
                    best_metric=best_metric,
                    fingerprint=fingerprint,
                    history=history,
                    baseline_info=baseline_info,
                    keep_last=cfg.keep_last_checkpoints,
                )
                last_saved_step = global_step

        if cfg.smoke_test:
            return {
                "status": "smoke_ok",
                "exit_code": 0,
                "global_step": global_step,
                "epoch": epoch,
                "best_metric": best_metric,
                "baseline": baseline_info,
                "history": history,
                "fingerprint": fingerprint,
            }

        final_eval = _evaluate_model(model, val_encoded, pad_token_id, cfg.batch_size, device)
        if final_eval["val_loss"] <= best_metric:
            best_metric = float(final_eval["val_loss"])
            _save_adapter_atomic(model, run_dir / "best_adapter")
            _atomic_write_json(
                run_dir / "best_metric.json",
                {"step": global_step, "val_loss": best_metric},
            )

        _save_adapter_atomic(model, run_dir / "final_adapter")

        if last_saved_step != global_step:
            latest_ckpt_path = _save_checkpoint_atomic(
                run_dir=run_dir,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                global_step=global_step,
                epoch=epoch,
                data_pos=data_pos,
                epoch_indices=epoch_indices,
                best_metric=best_metric,
                fingerprint=fingerprint,
                history=history,
                baseline_info=baseline_info,
                keep_last=cfg.keep_last_checkpoints,
                critical_flag=critical_flag,
            )

        done_payload = {
            "status": "completed",
            "global_step": global_step,
            "epoch": epoch,
            "baseline_val_loss": baseline_info["val_loss"],
            "final_val_loss": final_eval["val_loss"],
            "best_val_loss": best_metric,
            "fingerprint": fingerprint,
            "finished_at": datetime.now(timezone.utc).isoformat(),
        }
        _atomic_write_json(run_dir / "DONE", done_payload)

        return {
            "status": "completed",
            "exit_code": 0,
            "global_step": global_step,
            "epoch": epoch,
            "best_metric": best_metric,
            "final_eval": final_eval,
            "baseline": baseline_info,
            "latest_checkpoint": str(latest_ckpt_path) if latest_ckpt_path else None,
            "history": history,
            "fingerprint": fingerprint,
        }
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)
        signal.signal(signal.SIGINT, prev_sigint)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Odporny silnik treningowy ml-training-kit (atomowe checkpointy, SIGTERM=75)."
    )
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--train-file", required=True, type=Path)
    parser.add_argument("--val-file", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--checkpoint-every", type=int, default=2)
    parser.add_argument("--eval-every", type=int, default=2)
    parser.add_argument("--keep-last-checkpoints", type=int, default=3)
    parser.add_argument("--lora-r", type=int, default=4)
    parser.add_argument("--lora-alpha", type=int, default=8)
    parser.add_argument("--max-seq-len", type=int, default=64)
    parser.add_argument("--model-name-or-path", type=str, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--stop-after-step", type=int, default=None)
    parser.add_argument("--step-sleep-s", type=float, default=0.0)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    cfg = TrainConfig(
        run_dir=args.run_dir,
        train_file=args.train_file,
        val_file=args.val_file,
        seed=args.seed,
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        lr=args.lr,
        checkpoint_every=args.checkpoint_every,
        eval_every=args.eval_every,
        keep_last_checkpoints=args.keep_last_checkpoints,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        max_seq_len=args.max_seq_len,
        model_name_or_path=args.model_name_or_path,
        resume=args.resume,
        smoke_test=args.smoke_test,
        stop_after_step=args.stop_after_step,
        step_sleep_s=args.step_sleep_s,
    )
    try:
        result = run_training(cfg)
    except ResumeError as exc:
        print(f"[BŁĄD WZNOWIENIA] {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"[BŁĄD TRENINGU] {exc}", file=sys.stderr)
        return 1

    print(json.dumps(result, ensure_ascii=False))
    return int(result.get("exit_code", 0))


if __name__ == "__main__":
    raise SystemExit(main())
