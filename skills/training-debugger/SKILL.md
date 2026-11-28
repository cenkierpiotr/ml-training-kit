---
name: training-debugger
description: "Diagnozuje i usuwa typowe awarie treningu: OOM (w ustalonej kolejności kroków), loss NaN/Inf, brak spadku loss, overfitting, błędy wznowienia oraz błędy formatu danych."
---

# Diagnostyka błędów treningu (`training-debugger`)

Ten skill zamienia nieudany lub niestabilny trening w uporządkowaną diagnostykę z rejestrowaniem każdej zmiany.

## Warunki wejścia

- Logi z nieudanego lub niepokojącego treningu (`scripts/train_ctl.sh status`, komunikaty `mltk train`, krzywe loss/eval).
- Aktualna konfiguracja z `config-planner`.

## Warunki wyjścia

- Zidentyfikowana przyczyna źródłowa (nie tylko objaw).
- Zastosowana i zapisana poprawka w konfiguracji lub danych oraz zweryfikowany krótki bieg kontrolny.

## Procedura dla typowych awarii

### 1. Out of Memory (OOM)

Stosuj zawsze tę samą, deterministyczną kolejność kroków (zgodną z `apply_oom_step` w `src/mltk/planner.py`) i zapisuj każdą zmianę w dzienniku eksperymentu:

1. Zmniejsz `micro_batch_size` (np. o połowę, do minimum 1).
2. Zwiększ `grad_accum_steps`, aby zachować efektywny batch size.
3. Włącz `gradient_checkpointing`.
4. Skróć `seq_len` (po sprawdzeniu rozkładu długości z `dataset-gate`, żeby nie ucinać etykiet).
5. Obniż rank LoRA (`lora_r`) lub przejdź na kwantyzację 4-bit (QLoRA) / Unsloth.

Jeśli po wszystkich krokach model nadal nie mieści się w VRAM, przerwij próby siłowe i zaproponuj mniejszy model (`model-selector`) albo chmurę (`cloud-gpu-budget`).

### 2. `loss = NaN` lub `Inf`

1. Sprawdź typ precyzji: na starszych kartach bez natywnego `bf16` przełącz z `bf16` na `fp16` z grad scalerem lub `fp32` w małych eksperymentach.
2. Obniż `learning_rate` (np. 2-5x), wydłuż `warmup_ratio` i włącz `max_grad_norm` (np. 1.0).
3. Sprawdź dane z `dataset-gate` pod kątem pustych sekwencji lub rekordów ze wszystkimi tokenami zamaskowanymi (`-100`).

### 3. Brak spadku loss

1. Sprawdź na 10 rekordach zdekodowany prompt i maskowanie etykiet (czy loss liczy się wyłącznie na odpowiedzi, a nie na pustych tokenach).
2. Zweryfikuj, czy warstwy docelowe LoRA (`target_modules`) pasują do architektury modelu i czy parametry rzeczywiście mają `requires_grad=True`.
3. Zrób test overfit na 8-16 przykładach: model MUSI zbić loss prawie do zera; jeśli nie, błąd jest w danych, tokenizacji lub pętli uczenia.

### 4. Overfitting (spadek `train_loss`, wzrost `val_loss`)

1. Wróć do najlepszego checkpointu walidacyjnego zamiast ostatniego kroku.
2. Zmniejsz liczbę epok, obniż `learning_rate`, zwiększ regularyzację (`weight_decay`, `lora_dropout`) lub zwiększ różnorodność danych w `dataset-builder`.

### 5. Błąd wznowienia (`ResumeError`)

1. Nigdy nie wymuszaj cichego startu od kroku 0 w tym samym katalogu `run_dir`.
2. Sprawdź, czy zmienił się dataset lub plik konfiguracyjny (rozjazd fingerprintu) albo czy plik checkpointu został przerwany; jeśli potrzebujesz nowego biegu, utwórz nowy `run_dir`.
