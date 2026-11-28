---
name: method-selector
description: Dobiera właściwą metodę treningu na podstawie katalogu metod i reguł decyzyjnych w repozytorium. Zawsze sprawdza najpierw alternatywy bez treningu (prompting, RAG).
---

# Dobór metody treningu (`method-selector`)

Ten skill opiera się wyłącznie na jawnych plikach `catalog/methods.yaml` oraz `catalog/decision_rules.yaml`, a nie na intuicji z pamięci modelu.

## Warunki wejścia

- Zdefiniowany cel biznesowy lub techniczny zadania.
- Raport sprzętowy z `hardware-doctor` (lub jawne parametry VRAM, liczby GPU i budżetu).

## Warunki wyjścia

- Wynik z `mltk select` (decyzja: `train`, `dont_train`, `fix_data_first` albo `insufficient_resources`).
- Rekomendacja z uzasadnieniem, tańszą alternatywą, odrzuconymi opcjami, listą ryzyk, numerami zastosowanych reguł oraz statusem karty metody (`przetestowane`, `szablon nieprzetestowany` lub `tylko opis`).

## Procedura

1. Zbierz od użytkownika wymagane dane wejściowe i dopytaj wyłącznie o braki:
   - cel i mierzalna miara sukcesu,
   - typ danych (tekst/LLM, obrazy, tabele, sygnały, audio, multimodalne) oraz liczba przykładów,
   - czy są etykiety i jakiego typu (instrukcje/czat, pary preferencji, klasy, maski, brak),
   - sprzęt (VRAM, liczba kart) z `mltk doctor`,
   - dostępny czas, budżet w USD oraz czy użytkownik wyraził jawną zgodę na koszty,
   - wymagania prywatności i ograniczenia licencyjne,
   - czy wcześniej przetestowano prompting lub RAG,
   - status bramki danych (`dataset-gate`), jeśli dane już istnieją.
2. Zawsze sprawdź najpierw alternatywy bez treningu (`non_training_alternatives` w `catalog/methods.yaml`). Jeśli zadanie ma mało przykładów i nie przetestowano promptingu ani RAG, zaakceptuj decyzję `dont_train` („nie trenuj”).
3. Uruchom `mltk catalog` (w celu podglądu kart i statusów) oraz `mltk select` z zebranymi parametrami.
4. Przedstaw użytkownikowi pełny wynik:
   - główna rekomendacja i jej status weryfikacji,
   - tańsza lub prostsza alternatywa,
   - odrzucone opcje i powód ich odrzucenia,
   - konkretne ryzyka (w tym ryzyka prywatności, licencji lub regulacyjne, np. przy danych wrażliwych).
5. Jeśli wynik to `fix_data_first`, przekieruj do `dataset-builder` i `dataset-gate`. Jeśli `insufficient_resources`, pokaż konkretne kompromisy lub przejdź do `cloud-gpu-budget`. Jeśli `train`, przejdź do `model-selector`.
