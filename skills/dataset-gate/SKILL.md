---
name: dataset-gate
description: Przeprowadza twardą ocenę jakości datasetu przez mltk dataset-eval (schemat, duplikaty, wycieki między podziałami, rozkład klas, PII) i wydaje werdykt gotowy, z zastrzeżeniami albo nie trenować.
---

# Bramka jakości danych (`dataset-gate`)

Żaden trening nie powinien ruszyć na niesprawdzonych danych. Ten skill uruchamia zautomatyzowaną ocenę oraz krótki przegląd jakościowy i blokuje trening przy błędach krytycznych.

## Warunki wejścia

- Pliki podziałów `train`, `val` (oraz opcjonalnie `test`) w formacie JSONL lub CSV.
- Lista wymaganych pól schematu, nazwa pola tekstowego oraz opcjonalnie pole etykiety.

## Warunki wyjścia

- Raport `mltk dataset-eval` z jednym z trzech werdyktów:
  - `gotowy`: można przejść do `config-planner`,
  - `z zastrzeżeniami`: można trenować po świadomej akceptacji ryzyk lub drobnych poprawkach,
  - `nie trenować`: twarda blokada do czasu usunięcia błędów krytycznych.

## Procedura

1. Uruchom `mltk dataset-eval` wskazując pliki `train`, `val`, `test` oraz wymagane pola schematu.
2. Przeanalizuj wszystkie sekcje raportu:
   - **Schemat i braki (`schema_errors`, `missing_values`)**: błędy parsowania lub brak wymaganych pól blokują trening.
   - **Wycieki między podziałami (`split_leaks`)**: nakładanie się rekordów między `train` a `val`/`test` (zarówno dokładne, jak i po normalizacji wielkości liter oraz białych znaków) zawsze daje werdykt `nie trenować`.
   - **Duplikaty i bliskie duplikaty (`exact_duplicates`, `near_duplicates`)**: usuń przed startem, bo zniekształcają loss i zawyżają metryki.
   - **Dane osobowe i sekrety (`pii_findings`)**: wykryte adresy e-mail, numery PESEL, telefony lub wzorce kluczy API wymagają natychmiastowej oceny przez `privacy-guardian`.
   - **Rozkład klas i długości (`class_distribution`, `length_stats`)**: wykryj silne niezbalansowanie klas oraz obcięte przykłady przekraczające planowane `seq_len`.
3. Dopełnij kontrolę o ocenę jakościową:
   - ręczny przegląd losowej próbki 20-50 przykładów pod kątem poprawności etykiet (i zgodności anotatorów, jeśli etykietowało kilka osób),
   - sprawdzenie ryzyka skażenia publicznymi benchmarkami,
   - przy małych zbiorach zaplanuj w ewaluacji krzywą uczenia, aby sprawdzić, czy problemem jest brak danych.
4. Jeśli wynik to `nie trenować`, zatrzymaj przepływ i wróć do `dataset-builder`. Nie wolno omijać krytycznej blokady wycieku do zbioru testowego.
