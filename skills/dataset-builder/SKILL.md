---
name: dataset-builder
description: "Prowadzi przez projektowanie i przygotowanie zbioru danych: definicję zadania, format pod metodę, czyszczenie, deduplikację, bezpieczny podział train/val/test, wersjonowanie i kartę datasetu."
---

# Budowa zbioru danych (`dataset-builder`)

Jakość danych decyduje o wyniku treningu bardziej niż strojenie hiperparametrów. Ten skill pomaga zbudować powtarzalny, czysty zbiór zanim uruchomisz bramkę `dataset-gate`.

## Warunki wejścia

- Wybrana metoda i model bazowy z `method-selector` oraz `model-selector`.
- Ustalony status prywatności danych z `privacy-guardian` (dane publiczne, syntetyczne albo lokalne prywatne bez wysyłki poza maszynę).

## Warunki wyjścia

- Zbiór podzielony na `train`, `val` i `test` w formacie zgodnym z metodą (np. JSONL/CSV).
- Karta datasetu opisująca źródła, licencje, definicję etykiet, reguły podziału, wersję i znane ograniczenia.
- Zbiór gotowy do uruchomienia twardej bramki `dataset-gate` (`mltk dataset-eval`).

## Procedura

1. **Definicja zadania i instrukcja etykietowania**: zapisz krótko, co jest wejściem, co jest poprawnym wyjściem oraz jak rozstrzygać przypadki brzegowe.
2. **Źródła, licencje i prywatność**: sprawdź prawo do użycia danych w treningu. Surowych danych wrażliwych nie umieszczaj w repozytorium ani nie wysyłaj do chmury czy MCP; trzymaj je lokalnie (katalog `private_data/` jest dodatkowo pilnowany przez hook `hooks/privacy-guard.py`, co stanowi wyłącznie pomocniczą barierę, nie gwarancję prawną).
3. **Format pod wybraną metodę** (zgodnie z `catalog/methods.yaml`):
   - SFT / czat: spójna struktura wiadomości (`messages` lub `prompt`/`completion` z poprawnym szablonem czatu modelu),
   - DPO / ORPO / IPO / SimPO: trójki `prompt`, `chosen`, `rejected`,
   - klasyfikacja / ekstrakcja / tabele: jawny schemat pól i jednoznaczny zbiór klas lub typów.
4. **Etykietowanie, dane syntetyczne i augmentacja**: jeśli wspomagasz się modelem do generowania lub wstępnego etykietowania, wyraźnie oznacz źródło każdego rekordu i zawsze zostaw czysty, ręcznie zweryfikowany zbiór `test`.
5. **Czyszczenie i deduplikacja**: usuń uszkodzone rekordy, puste etykiety, dokładne duplikaty i znormalizowane bliskie duplikaty przed podziałem.
6. **Podział `train` / `val` / `test`**:
   - dla danych z grupami (użytkownik, dokument, grupa, wątek) stosuj podział grupowy,
   - dla danych zależnych od czasu stosuj podział czasowy (przeszłość w `train`, przyszłość w `val`/`test`),
   - zbiór `test` pozostaje zamrożony wyłącznie do końcowej oceny w `evaluation-and-export`.
7. **Wersjonowanie i karta datasetu**: zapisz sumę kontrolną lub wersję zbioru (wykorzystywaną też do fingerprintu checkpointów) i natychmiast przejdź do `dataset-gate`.
