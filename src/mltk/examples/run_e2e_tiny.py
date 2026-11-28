"""Pełny przykład end-to-end na małym, deterministycznym zbiorze publicznym (CPU offline)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file as load_safetensors

from mltk.exporter import export_and_verify
from mltk.trainer import EXIT_PAUSED, TrainConfig, run_training

# Deterministyczny, edukacyjny zbiór pytań i odpowiedzi o uczeniu maszynowym (bez PII i wycieków).
_TRAIN_PAIRS: list[tuple[str, str]] = [
    ("Co oznacza skrót LoRA?", "Low-Rank Adaptation, czyli dostrajanie małych macierzy niskiego rzędu."),
    ("Dlaczego liczymy baseline przed krokiem pierwszym?", "Aby porównać wynik po treningu z punktem startowym."),
    ("Po co robimy smoke test?", "Aby szybko wykryć błędy konfiguracji i danych na kilku krokach."),
    ("Czym jest QLoRA?", "Połączeniem kwantyzacji wag bazowych do 4 bitów z adapterami LoRA."),
    ("Co robi gradient accumulation?", "Zwiększa efektywny rozmiar batcha przez sumowanie gradientów z kilku kroków."),
    ("Dlaczego podział train, val i test jest konieczny?", "Chroni przed wyciekiem danych i zawyżoną oceną jakości modelu."),
    ("Co sygnalizuje kod wyjścia 75?", "Bezpieczną pauzę treningu z zapisanym checkpointem gotowym do wznowienia."),
    ("Co powinno trafić do checkpointu?", "Wagi adaptera, stan optymalizatora, schedulera, RNG oraz pozycja w danych."),
    ("Kiedy lepiej nie trenować modelu?", "Gdy wystarcza prompting lub RAG, albo gdy zbiór danych zawiera wycieki."),
    ("Czym jest overfitting?", "Zapamiętaniem danych treningowych kosztem jakości na zbiorze walidacyjnym."),
    ("Jak działa learning rate warmup?", "Stopniowo podnosi współczynnik uczenia na początku treningu dla stabilności."),
    ("Po co stosuje się gradient clipping?", "Ogranicza normę gradientów, aby uniknąć niestabilności i wartości NaN."),
    ("Co to jest DPO?", "Direct Preference Optimization, czyli strojenie modelu na parach preferencji."),
    ("Czym różni się SFT od pretrainingu?", "SFT uczy podążania za instrukcjami, a pretraining przewidywania ogólnego tekstu."),
    ("Dlaczego nie wolno po cichu zaczynać od zera przy resume?", "Grozi to utratą godzin pracy i niespójnym wynikiem eksperymentu."),
    ("Co sprawdza bramka jakości datasetu?", "Schemat rekordów, duplikaty, wycieki między podziałami, braki i dane osobowe."),
    ("Do czego służy format safetensors?", "Zapewnia bezpieczny i szybki zapis wag modelu bez wykonywania kodu pickle."),
    ("Co oznacza plik DONE w katalogu biegu?", "Potwierdza pełne zakończenie zaplanowanej liczby kroków treningu."),
    ("Jak redukować zużycie VRAM przy błędzie OOM?", "Zmniejsz batch, zwiększ akumulację, włącz gradient checkpointing i skróć kontekst."),
    ("Czym jest mixed precision bf16?", "Obliczeniami w formacie bfloat16, które przyspieszają trening i oszczędzają pamięć."),
    ("Po co zachowujemy najlepszy adapter osobno?", "Ostatni krok nie zawsze ma najniższą stratę walidacyjną."),
    ("Co to jest deduplikacja bliska?", "Wykrywanie niemal identycznych przykładów różniących się detalami zapisu."),
    ("Dlaczego szacunek czasu przed startem jest przybliżony?", "Rzeczywiste tempo zależy od długości sekwencji, IO i parametrów sprzętu."),
    ("Kiedy uruchamiamy płatne GPU w chmurze?", "Wyłącznie po jawnej zgodzie użytkownika i ustawieniu twardego limitu kosztu."),
]

_VAL_PAIRS: list[tuple[str, str]] = [
    ("Jaki cel ma test przerwij i wznów?", "Potwierdza, że wznowiony trening daje wynik zgodny z biegiem ciągłym."),
    ("Czym jest tokenizacja?", "Zamianą tekstu na sekwencję identyfikatorów zrozumiałych dla modelu."),
    ("Po co stosujemy stałe ziarno losowości?", "Ułatwia odtworzenie przebiegu eksperymentu i porównanie wyników."),
    ("Co to jest perpleksja?", "Wykładnicza miara straty językowej pokazująca niepewność modelu."),
    ("Dlaczego unikamy danych wrażliwych w logach?", "Chroni prywatność i ogranicza ryzyko przypadkowego ujawnienia informacji."),
    ("Co robi merge_and_unload w PEFT?", "Scala wagi adaptera LoRA z modelem bazowym w jeden spójny zestaw wag."),
    ("Kiedy wybieramy Unsloth zamiast Axolotl?", "Gdy mamy ograniczoną pamięć VRAM i chcemy zminimalizować narzut pamięciowy."),
    ("Po co tworzymy kartę datasetu?", "Dokumentuje źródło, licencję, podział i ograniczenia zbioru danych."),
]

_TEST_PAIRS: list[tuple[str, str]] = [
    ("Co sprawdzamy po eksporcie modelu?", "Czy wyeksportowany plik ładuje się poprawnie i generuje odpowiedź bez błędów."),
    ("Dlaczego sam spadek training loss nie wystarcza?", "Nie wykrywa przeuczenia ani regresji jakości na danych nieznanych."),
    ("Jakie znaczenie ma fingerprint w checkpoincie?", "Chroni przed wznowieniem na zmienionych danych lub innej konfiguracji."),
    ("Czym jest RAG?", "Wzbogaceniem odpowiedzi modelu o wyszukane dokumenty bez modyfikacji wag."),
    ("Kiedy potrzebujemy podziału grupowego?", "Gdy wiele przykładów dotyczy tego samego obiektu lub użytkownika."),
    ("Co oznacza status szablon nieprzetestowany?", "Konfiguracja nie była uruchomiona lokalnie na docelowym sprzęcie."),
    ("Do czego służy format GGUF?", "Do uruchamiania skwantyzowanych modeli lokalnie w llama.cpp lub LM Studio."),
    ("Dlaczego zapisujemy konfigurację obok wyników?", "Pozwala odtworzyć eksperyment dokładnie w tych samych warunkach."),
]


def _write_split(path: Path, pairs: list[tuple[str, str]]) -> None:
    rows = [
        {
            "prompt": f"Pytanie: {q}",
            "completion": f"Odpowiedź: {a}",
            "text": f"Pytanie: {q}\nOdpowiedź: {a}",
        }
        for q, a in pairs
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )


def _run_dataset_gate(splits: dict[str, Path]) -> dict[str, Any]:
    try:
        from mltk.dataset_eval import evaluate_dataset

        report = evaluate_dataset(
            splits=splits,
            required_fields=["prompt", "completion", "text"],
            text_field="text",
        )
        gate = report.gate
        return {
            "source": "mltk.dataset_eval",
            "gate": gate,
            "blockers": list(report.blockers),
            "warnings": list(report.warnings),
        }
    except ImportError:
        # Lekki fallback używany wyłącznie wtedy, gdy moduł dataset_eval nie jest dostępny.
        seen_by_split: dict[str, set[str]] = {}
        for split_name, split_path in splits.items():
            texts: set[str] = set()
            for line in split_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                for req in ("prompt", "completion", "text"):
                    if not row.get(req):
                        return {
                            "source": "fallback_gate",
                            "gate": "nie trenować",
                            "blockers": [f"Brak wymaganego pola {req} w {split_name}"],
                            "warnings": [],
                        }
                texts.add(row["text"].strip().lower())
            seen_by_split[split_name] = texts

        leaks = (seen_by_split["train"] & seen_by_split["val"]) | (
            seen_by_split["train"] & seen_by_split["test"]
        )
        if leaks:
            return {
                "source": "fallback_gate",
                "gate": "nie trenować",
                "blockers": [f"Wykryto wyciek między podziałami ({len(leaks)} rekordów)."],
                "warnings": [],
            }
        return {
            "source": "fallback_gate",
            "gate": "gotowy",
            "blockers": [],
            "warnings": [],
        }


def _max_adapter_diff(dir_a: Path, dir_b: Path) -> float:
    a = load_safetensors(str(dir_a / "adapter_model.safetensors"))
    b = load_safetensors(str(dir_b / "adapter_model.safetensors"))
    if set(a.keys()) != set(b.keys()):
        raise RuntimeError("Niezgodne klucze tensorów adaptera podczas weryfikacji parity.")
    return max(float((a[k] - b[k]).abs().max().item()) for k in a)


def run_e2e_example(work_dir: Path | str) -> dict[str, Any]:
    """Wykonuje pełny cykl E2E: dane -> bramka -> smoke -> test wznowienia -> trening -> eksport."""
    root = Path(work_dir)
    root.mkdir(parents=True, exist_ok=True)

    # 1. Przygotowanie małego publicznego zbioru edukacyjnego.
    data_dir = root / "dataset"
    train_path = data_dir / "train.jsonl"
    val_path = data_dir / "val.jsonl"
    test_path = data_dir / "test.jsonl"
    _write_split(train_path, _TRAIN_PAIRS)
    _write_split(val_path, _VAL_PAIRS)
    _write_split(test_path, _TEST_PAIRS)

    # 2. Bramka jakości datasetu.
    gate_result = _run_dataset_gate({"train": train_path, "val": val_path, "test": test_path})
    if gate_result["gate"] == "nie trenować":
        raise RuntimeError(f"Bramka danych zablokowała trening: {gate_result['blockers']}")

    # 3. Smoke test z zapisem baseline przed krokiem 1.
    smoke_res = run_training(
        TrainConfig(
            run_dir=root / "smoke_run",
            train_file=train_path,
            val_file=val_path,
            seed=42,
            max_steps=8,
            batch_size=2,
            lr=5e-4,
            smoke_test=True,
        )
    )

    # 4. Test przerwij-i-wznów z porównaniem wag przeciwko biegowi ciągłemu.
    parity_cont_dir = root / "parity_continuous"
    parity_res_dir = root / "parity_resumed"
    parity_common = dict(
        train_file=train_path,
        val_file=val_path,
        seed=42,
        max_steps=4,
        batch_size=2,
        lr=5e-4,
        checkpoint_every=1,
        eval_every=2,
        keep_last_checkpoints=3,
        lora_r=4,
    )
    run_training(TrainConfig(run_dir=parity_cont_dir, **parity_common))
    paused = run_training(TrainConfig(run_dir=parity_res_dir, stop_after_step=2, **parity_common))
    if paused["exit_code"] != EXIT_PAUSED:
        raise RuntimeError(f"Oczekiwano kodu pauzy {EXIT_PAUSED}, otrzymano {paused['exit_code']}.")
    run_training(TrainConfig(run_dir=parity_res_dir, resume=True, **parity_common))

    max_diff = _max_adapter_diff(
        parity_cont_dir / "final_adapter",
        parity_res_dir / "final_adapter",
    )
    parity_passed = max_diff < 1e-5
    if not parity_passed:
        raise RuntimeError(f"Test parity przerwij-i-wznów nie przeszedł: max_diff={max_diff}")

    # 5. Pełny mini-trening z checkpointami i markerem DONE.
    train_run_dir = root / "train_run"
    train_res = run_training(
        TrainConfig(
            run_dir=train_run_dir,
            train_file=train_path,
            val_file=val_path,
            seed=42,
            max_steps=8,
            batch_size=2,
            lr=5e-4,
            checkpoint_every=2,
            eval_every=2,
            keep_last_checkpoints=3,
            lora_r=4,
        )
    )

    # 6. Eksport i świeże uruchomienie wyeksportowanego modelu.
    export_dir = root / "exported_model"
    export_res = export_and_verify(
        run_dir=train_run_dir,
        export_dir=export_dir,
        sample_prompt="Pytanie: Co oznacza skrót LoRA?\nOdpowiedź:",
    )

    summary = {
        "status": "ok",
        "work_dir": str(root),
        "dataset": {
            "train_rows": len(_TRAIN_PAIRS),
            "val_rows": len(_VAL_PAIRS),
            "test_rows": len(_TEST_PAIRS),
        },
        "dataset_gate": gate_result["gate"],
        "dataset_gate_details": gate_result,
        "smoke_test": {
            "status": smoke_res["status"],
            "steps": smoke_res["global_step"],
            "baseline_val_loss": smoke_res["baseline"]["val_loss"],
        },
        "resume_parity": {
            "passed": parity_passed,
            "max_weight_diff": max_diff,
            "pause_exit_code": paused["exit_code"],
        },
        "training": {
            "status": train_res["status"],
            "global_step": train_res["global_step"],
            "done_marker": str(train_run_dir / "DONE"),
        },
        "evaluation": {
            "baseline_val_loss": train_res["baseline"]["val_loss"],
            "final_val_loss": train_res["final_eval"]["val_loss"],
            "best_val_loss": train_res["best_metric"],
        },
        "export": export_res,
    }
    (root / "e2e_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Uruchamia pełny, samowystarczalny przykład end-to-end ml-training-kit na CPU."
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=Path("runs/e2e_tiny_demo"),
        help="Katalog roboczy na zbiór, logi treningu i wyeksportowany model.",
    )
    args = parser.parse_args(argv)
    summary = run_e2e_example(args.work_dir)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
