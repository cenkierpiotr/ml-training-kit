---
name: evaluation-and-export
description: Ocenia wytrenowany model względem baseline na zbiorze testowym (nigdy po samym loss), a następnie eksportuje i weryfikuje świeże wczytanie oraz inferencję przez mltk export.
---

# Ewaluacja i eksport modelu (`evaluation-and-export`)

Spadek `train_loss` nie oznacza dobrego modelu. Ten skill sprawdza realną jakość na danych, których model nie widział, a potem przygotowuje działający artefakt do wdrożenia.

## Warunki wejścia

- Ukończony trening (plik `DONE` lub wybrany najlepszy checkpoint walidacyjny) oraz zapisany wynik baseline sprzed kroku 1.
- Zamrożony zbiór `test` zweryfikowany wcześniej przez `dataset-gate`.

## Warunki wyjścia

- Raport ewaluacji porównujący model po treningu z modelem bazowym (baseline) na metrykach zadania oraz analiza błędów.
- Wyeksportowany model (`mltk export`) w docelowym formacie, przetestowany przez świeże wczytanie i próbną inferencję.

## Procedura

1. **Ewaluacja względem baseline** (we współpracy z `evaluation-reviewer`):
   - uruchom ocenę na zbiorze `val` i raz na zamrożonym zbiorze `test` z dokładnie tą samą metryką co baseline (np. accuracy, F1, exact match, zgodność schematu JSON, BLEU/ROUGE lub ocena domenowa),
   - sprawdź regresje na przypadkach podstawowych i przeanalizuj co najmniej 10-20 konkretnych błędów modelu,
   - sprawdź, czy nie doszło do wycieku lub degradacji formatu odpowiedzi.
2. **Decyzja o akceptacji**:
   - jeśli model nie bije baseline albo łamie krytyczne wymagania, nie eksportuj go jako gotowego; wróć do `dataset-builder`, `config-planner` lub `training-debugger`.
3. **Eksport i weryfikacja uruchomienia** (we współpracy z `export-deployment-engineer`):
   - uruchom `mltk export`, aby scalić adapter LoRA z modelem bazowym (albo zapisać adapter + pełną kartę konfiguracji), zapisać wagi `safetensors`, tokenizer oraz raport eksportu,
   - zweryfikuj, że wyeksportowany katalog ładuje się na czysto w osobnym procesie i generuje poprawną odpowiedź na próbnym zapytaniu,
   - jeśli użytkownik potrzebuje uruchomienia lokalnego w narzędziach typu llama.cpp / LM Studio, opisz opcjonalną konwersję do GGUF (z odpowiednią kwantyzacją, np. `Q4_K_M` lub `Q8_0`, oraz ponownym testem jakości po kwantyzacji).
4. **Publikacja i prywatność**:
   - automatyczna wysyłka na Hugging Face Hub jest domyślnie wyłączona (`MLTK_AUTO_PUSH_TO_HUB=0`),
   - przed jakąkolwiek publikacją uzyskaj jawną zgodę użytkownika i upewnij się z `privacy-guardian`, że w karcie modelu, logach i przykładach nie ma wrażliwych danych ani sekretów (`mltk secret-scan`).
