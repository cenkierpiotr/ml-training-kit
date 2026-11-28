---
name: config-planner
description: Buduje powtarzalną konfigurację treningu dopasowaną do sprzętu, profilu jakości, czasu i budżetu przy użyciu mltk plan, z jawnym oznaczeniem niepewności i kolejnością reakcji na OOM.
---

# Planowanie konfiguracji treningu (`config-planner`)

Ten skill zamienia wynik diagnozy sprzętu, wybór metody i ograniczenia czasu w konkretny plik konfiguracyjny oraz realistyczny plan uruchomienia.

## Warunki wejścia

- Raport sprzętowy z `hardware-doctor` (`mltk doctor`).
- Rekomendacja metody i modelu z `method-selector` i `model-selector`.
- Przejście bramki danych z `dataset-gate` (`gotowy` albo zaakceptowane `z zastrzeżeniami`).
- Cel jakościowy, limit czasu w godzinach oraz limit kosztu (domyślnie `0 USD` dla sprzętu lokalnego).

## Warunki wyjścia

- Plan z `mltk plan` oraz gotowy plik konfiguracyjny (na bazie szablonu z `configs/llm/`, `configs/vision/` lub `configs/tabular_signals/`).
- Jawna informacja o niepewności szacunku przed kalibracją, lista kompromisów (gdy sprzęt lub czas nie wystarczą) oraz zapisana kolejność kroków awaryjnych dla OOM.

## Procedura

1. Wybierz jeden z trzech profili jakości:
   - `szybki test`: minimalna liczba kroków/epok, weryfikacja pipeline i baseline,
   - `zbalansowany`: domyślny profil roboczy z konserwatywnymi hiperparametrami,
   - `najlepsza jakość`: dłuższy trening, częstsza ewaluacja, ostrożny learning rate.
2. Uruchom `mltk plan` z parametrami sprzętu, rozmiarem modelu, liczbą wierszy, średnią długością tokenów, limitem czasu i budżetu.
3. Sprawdź flagi bezpieczeństwa w wyniku:
   - jeśli `cloud_gate_required=true`, natychmiast przekieruj do `cloud-gpu-budget` po jawną zgodę i twardy limit kosztu,
   - jeśli `fits_hardware=false` lub `fits_time=false`, powiedz to użytkownikowi wprost i przedstaw konkretne kompromisy (mniejszy model, QLoRA 4-bit, krótsze `seq_len`, mniejszy profil albo wynajęcie GPU).
4. Podkreśl zawsze, że przedstartowe szacunki VRAM i czasu (`uncertainty_note`) są przybliżone. Dokładny czas i koszt policz dopiero po krótkim biegu kalibracyjnym z realnym `sec/step` i szczytowym VRAM.
5. Wybierz odpowiedni szablon z `configs/` i zaznacz jego pole `verification_status`:
   - `configs/llm/cpu_tiny_lora_e2e.yaml` (przetestowane lokalnie na CPU),
   - szablony GPU Axolotl/Unsloth oraz szablony `configs/vision/` i `configs/tabular_signals/` są oznaczone jako `szablon nieprzetestowany` do weryfikacji na docelowym sprzęcie.
6. Zapisz konfigurację w pliku z przypiętym ziarnem (`seed`) oraz ustal częstotliwość ewaluacji i atomowych checkpointów (retencja 3 ostatnich). Przejdź do `training-runner`.
