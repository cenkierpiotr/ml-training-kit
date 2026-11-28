---
name: training-runner
description: "Uruchamia i wznawia trening zgodnie z twardymi zasadami niezawodności: baseline, smoke test, test przerwij-i-wznów, atomowe checkpointy, obsługa SIGTERM kodem 75 i praca w tle przez train_ctl.sh."
---

# Uruchamianie i wznawianie treningu (`training-runner`)

Ten skill odpowiada za bezpieczne wykonanie treningu bez utraty postępu i bez ryzyka cichego restartu od kroku 0.

## Warunki wejścia

- Zatwierdzona konfiguracja z `config-planner` i zweryfikowany dataset (`dataset-gate` bez statusu `nie trenować`).
- Jeśli używasz płatnego GPU w chmurze: zatwierdzona zgoda i twardy limit z `cloud-gpu-budget`.

## Warunki wyjścia

- Zapisany wynik baseline (przed krokiem 1), zaliczony smoke test i zaliczony test wznowienia (`mltk resume-test`).
- Działający w tle lub ukończony trening z atomowymi checkpointami (ostatnie 3), plikiem `DONE` po zakończeniu i kompletnym logiem.

## Twarde zasady wykonania

1. **Baseline przed krokiem 1**: zmierz metrykę walidacyjną modelu bazowego przed pierwszą aktualizacją wag.
2. **Smoke test**: uruchom kilka kroków (`--smoke-test`) na małej próbce, sprawdź VRAM, tempo (`sec/step`) i przekalibruj estymację czasu/kosztu.
3. **Test „przerwij i wznów”**: przed każdym dłuższym biegiem uruchom `mltk resume-test` i potwierdź zgodność biegu przerwanego i wznowionego z biegiem ciągłym.
4. **Atomowe checkpointy z pełnym stanem**: zapisuj wagi/adapter, stan optymalizatora, schedulera, stany RNG, epokę, krok, pozycję w danych, najlepszą metrykę oraz fingerprint danych i konfiguracji. Zapis odbywa się atomowo przez katalog tymczasowy i zmianę nazwy; trzymane są 3 ostatnie checkpointy.
5. **Obsługa `SIGTERM` i `SIGINT`**: czyste zatrzymanie zapisuje checkpoint i kończy proces kodem wyjścia `75` (pauza do wznowienia). Pełne ukończenie tworzy plik znacznika `DONE`.
6. **Zakaz cichego startu od zera**: uruchomienie z `--resume` bez ważnego checkpointu, z uszkodzonym plikiem albo ze zmienionym fingerprintem danych/konfigu MUSI zakończyć się błędem (`ResumeError`).

## Procedura

1. Uruchom smoke test przez `mltk train --smoke-test` (lub krótki bieg kalibracyjny docelowego frameworka) i zapisz obserwowane `sec/step` oraz szczytowy VRAM.
2. Uruchom `mltk resume-test`, aby sprawdzić poprawność zapisu i wznowienia na docelowym środowisku.
3. Dla długich treningów użyj skryptu `scripts/train_ctl.sh`, dzięki czemu proces działa w tle niezależnie od sesji Claude:
   - start: `scripts/train_ctl.sh start ...`
   - podgląd stanu i logów: `scripts/train_ctl.sh status ...`
   - kontrolowana pauza (`SIGTERM`, kod `75`): `scripts/train_ctl.sh stop ...`
   - wznowienie z ostatniego checkpointu: `scripts/train_ctl.sh resume ...`
4. Monitoruj logi (loss, gradient norm, learning rate, metryki walidacyjne, temperaturę i VRAM). Przy dowolnej anomalii natychmiast przejdź do `training-debugger`.
5. Po pojawieniu się pliku `DONE` przekaż artefakty do `evaluation-and-export`.
