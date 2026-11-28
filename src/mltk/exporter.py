"""Eksport modelu: scalanie adaptera LoRA z bazą, zapis safetensors i weryfikacja inferencji."""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from mltk.trainer import ByteLevelSimpleTokenizer

GGUF_INSTRUCTIONS_TEMPLATE = """# Eksport wyeksportowanego modelu do formatu GGUF

Status tej instrukcji: **szablon zewnętrzny (wymaga lokalnej instalacji `llama.cpp`)**.

Wyeksportowany model w formacie Hugging Face (`model.safetensors` + `config.json`) znajduje się w tym katalogu.
Aby przekonwertować go do formatu GGUF (np. dla `llama.cpp` lub LM Studio), wykonaj kroki po zainstalowaniu `llama.cpp`:

1. Konwersja wag HF do GGUF (FP16/BF16):
   ```bash
   python /sciezka/do/llama.cpp/convert_hf_to_gguf.py \\
     "{export_dir}" \\
     --outfile "{export_dir}/model-f16.gguf" \\
     --outtype f16
   ```

2. Kwantyzacja do Q4_K_M (mniejsze zużycie pamięci RAM/VRAM):
   ```bash
   /sciezka/do/llama.cpp/build/bin/llama-quantize \\
     "{export_dir}/model-f16.gguf" \\
     "{export_dir}/model-q4_k_m.gguf" \\
     Q4_K_M
   ```

3. Test uruchomienia po kwantyzacji:
   ```bash
   /sciezka/do/llama.cpp/build/bin/llama-cli \\
     -m "{export_dir}/model-q4_k_m.gguf" \\
     -p "Pytanie testowe:" -n 64
   ```

Uwaga: zawsze porównaj jakość modelu po kwantyzacji z modelem przed kwantyzacją na swoim zbiorze testowym.
"""


def _select_adapter_dir(run_dir: Path) -> Path:
    for candidate in (run_dir / "best_adapter", run_dir / "final_adapter"):
        if candidate.exists() and (candidate / "adapter_config.json").exists():
            return candidate
    raise FileNotFoundError(
        f"Nie znaleziono zapisanego adaptera LoRA w {run_dir} (oczekiwano best_adapter lub final_adapter)."
    )


def _copy_tokenizer(src_tok_dir: Path, export_dir: Path) -> str:
    if (src_tok_dir / "simple_tokenizer.json").exists():
        shutil.copy2(src_tok_dir / "simple_tokenizer.json", export_dir / "simple_tokenizer.json")
        return "byte_level_simple"
    if src_tok_dir.exists():
        for item in src_tok_dir.iterdir():
            if item.is_file():
                shutil.copy2(item, export_dir / item.name)
        return "hf_tokenizer"
    raise FileNotFoundError(f"Brak katalogu tokenizera: {src_tok_dir}")


@torch.no_grad()
def _run_smoke_inference(
    export_dir: Path,
    tokenizer_kind: str,
    sample_prompt: str,
    max_new_tokens: int = 24,
) -> dict[str, Any]:
    reloaded = AutoModelForCausalLM.from_pretrained(export_dir)
    reloaded.eval()
    max_pos = int(getattr(reloaded.config, "n_positions", getattr(reloaded.config, "max_position_embeddings", 64)))

    if tokenizer_kind == "byte_level_simple":
        tok = ByteLevelSimpleTokenizer.load(export_dir)
        prompt_budget = max(4, max_pos - max_new_tokens)
        ids = tok.encode(sample_prompt, max_length=prompt_budget)
        # Usuwamy końcowy EOS z promptu, aby model wygenerował kontynuację.
        if len(ids) > 1 and ids[-1] == tok.eos_token_id:
            ids = ids[:-1]
        input_ids = torch.tensor([ids], dtype=torch.long)

        # Weryfikacja logitu pierwszego kroku (czy nie ma NaN/Inf).
        logits = reloaded(input_ids=input_ids).logits
        if not bool(torch.isfinite(logits).all().item()):
            raise RuntimeError("Wyeksportowany model zwrócił wartości NaN lub Inf w logitach.")

        generated = list(ids)
        for _ in range(max_new_tokens):
            if len(generated) >= max_pos:
                break
            step_in = torch.tensor([generated], dtype=torch.long)
            step_logits = reloaded(input_ids=step_in).logits[0, -1]
            next_id = int(torch.argmax(step_logits).item())
            generated.append(next_id)
            if next_id == tok.eos_token_id:
                break

        new_ids = generated[len(ids) :]
        decoded = tok.decode(new_ids)
        if not decoded:
            decoded = f"<wygenerowane_tokeny:{len(new_ids)}>"
        return {
            "prompt_tokens": len(ids),
            "generated_tokens": len(new_ids),
            "generated_text": decoded,
            "logits_finite": True,
        }

    hf_tok = AutoTokenizer.from_pretrained(export_dir)
    encoded = hf_tok(sample_prompt, return_tensors="pt", truncation=True, max_length=max(8, max_pos - max_new_tokens))
    logits = reloaded(**encoded).logits
    if not bool(torch.isfinite(logits).all().item()):
        raise RuntimeError("Wyeksportowany model zwrócił wartości NaN lub Inf w logitach.")
    out_ids = reloaded.generate(
        **encoded,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=hf_tok.pad_token_id if hf_tok.pad_token_id is not None else hf_tok.eos_token_id,
    )
    new_tokens = out_ids[0][encoded["input_ids"].shape[1] :]
    decoded = hf_tok.decode(new_tokens, skip_special_tokens=True) or "<pusta_odpowiedź>"
    return {
        "prompt_tokens": int(encoded["input_ids"].shape[1]),
        "generated_tokens": int(new_tokens.shape[0]),
        "generated_text": decoded,
        "logits_finite": True,
    }


def export_and_verify(
    run_dir: Path | str,
    export_dir: Path | str,
    sample_prompt: str = "Pytanie: Czym jest LoRA?\nOdpowiedź:",
) -> dict[str, Any]:
    """Scala bazę i adapter LoRA, zapisuje model w safetensors i weryfikuje inferencję z dysku."""
    run_path = Path(run_dir)
    out_path = Path(export_dir)
    base_dir = run_path / "base_model"
    tok_dir = run_path / "tokenizer"

    if not base_dir.exists():
        raise FileNotFoundError(f"Brak modelu bazowego w {base_dir}.")
    adapter_dir = _select_adapter_dir(run_path)

    base_model = AutoModelForCausalLM.from_pretrained(base_dir)
    peft_model = PeftModel.from_pretrained(base_model, adapter_dir)
    merged_model = peft_model.merge_and_unload()

    out_path.mkdir(parents=True, exist_ok=True)
    merged_model.save_pretrained(out_path, safe_serialization=True)
    tokenizer_kind = _copy_tokenizer(tok_dir, out_path)

    gguf_doc = out_path / "GGUF_EXPORT.md"
    gguf_doc.write_text(
        GGUF_INSTRUCTIONS_TEMPLATE.format(export_dir=out_path),
        encoding="utf-8",
    )

    smoke = _run_smoke_inference(
        export_dir=out_path,
        tokenizer_kind=tokenizer_kind,
        sample_prompt=sample_prompt,
    )

    manifest = {
        "source_run_dir": str(run_path),
        "adapter_used": str(adapter_dir),
        "merged_model_path": str(out_path),
        "tokenizer_kind": tokenizer_kind,
        "files": sorted(p.name for p in out_path.iterdir() if p.is_file()),
        "sample_prompt": sample_prompt,
        "generated_text": smoke["generated_text"],
        "prompt_tokens": smoke["prompt_tokens"],
        "generated_tokens": smoke["generated_tokens"],
        "logits_finite": smoke["logits_finite"],
        "gguf_instructions": str(gguf_doc),
        "verified": True,
        "exported_at": datetime.now(timezone.utc).isoformat(),
    }
    manifest_path = out_path / "export_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest
