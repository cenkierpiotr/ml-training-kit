# Kontrola kosztów i wynajem GPU w chmurze

Wynajem płatnego GPU w chmurze jest opcjonalny i podlega twardym zasadom bezpieczeństwa finansowego. Paczka nigdy nie uruchamia płatnych zasobów automatycznie.

## Zasada dwóch bramek przed startem

Przed wynajęciem lub uruchomieniem jakiejkolwiek płatnej instancji GPU (np. przez RunPod MCP lub panel dostawcy) muszą być spełnione **oba** warunki jednocześnie:

1. **Jawna zgoda użytkownika**: użytkownik potwierdza wprost typ karty GPU, szacowaną stawkę godzinową i orientacyjny koszt całkowity.
2. **Twardy limit kosztu**: ustawiony jawny limit w USD (`MLTK_CLOUD_BUDGET_LIMIT_USD` > 0 w lokalnym `.env` oraz potwierdzony w rozmowie). Domyślna wartość w `.env.example` to `0`, co blokuje płatne uruchomienia.

Brak któregokolwiek z tych dwóch warunków wymusza blokadę (w `mltk select`, `mltk plan` jako `cloud_gate_required=true`, w skillu `cloud-gpu-budget` oraz przez personę `cloud-cost-controller`).

## Obowiązkowa kalibracja kosztu

- Przedstartowe szacunki czasu i kosztu są zawsze przybliżone (zależą od długości sekwencji, IO dysku, pobierania wag i realnej przepustowości karty).
- Po uruchomieniu maszyny wykonaj najpierw krótki **smoke test** (kilka kroków) i zmierz rzeczywiste `sec/step` oraz szczytowy VRAM.
- Przelicz koszt pełnego biegu z realnego tempa. Jeśli przekracza ustalony limit `MLTK_CLOUD_BUDGET_LIMIT_USD`, **natychmiast przerwij i zatrzymaj instancję**, zamiast przekraczać budżet.

## Zatrzymywanie instancji i ochrona checkpointów

1. Zapisuj atomowe checkpointy co kilka-kilkanaście minut na trwałym wolumenie lub synchronizuj je poza tymczasowy dysk kontenera.
2. Natychmiast po zakończeniu biegu (pojawienie się pliku `DONE`), kontrolowanej pauzie (kod wyjścia `75` po `SIGTERM`) albo błędzie **zatrzymaj lub usuń instancję GPU**.
3. Bezczynna instancja nalicza opłaty za każdą minutę działania: zawsze sprawdź status zasobów w panelu dostawcy lub przez MCP i potwierdź ich wyłączenie.
4. Pamiętaj o kosztach pobocznych: przechowywanie dużych wolumenów po zatrzymaniu poda również może być płatne.

## Prywatność przed wysłaniem danych do chmury

Zanim prześlesz jakikolwiek zbiór danych na wynajęte GPU, skonsultuj się z personą `privacy-guardian`. Jeśli dane są wrażliwe lub osobowe i brakuje podstawy prawnej albo umowy powierzenia przetwarzania danych z dostawcą chmury, nie uruchamiaj treningu w chmurze.
