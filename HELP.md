# ml-training-kit: samouczek dla początkujących

Ten samouczek wyjaśnia prostym językiem, jak korzystać z paczki ml-training-kit. To narzędzie, które prowadzi Cię krok po kroku przez trening własnego modelu ML: od sprawdzenia sprzętu, przez ocenę danych, po trening i eksport gotowego modelu. Nie potrzebujesz karty graficznej, bo edukacyjna ścieżka działa na zwykłym procesorze (CPU). Nic nie kosztuje i nie uruchomi płatnej usługi bez Twojej wyraźnej zgody, a komendy zapisują pliki tylko w katalogach, które sam im wskażesz.

Wróć do [README](README.md), jeśli szukasz ogólnego opisu projektu.

## Od czego zacząć (5 minut)

Trzy komendy i wiesz, czy wszystko działa oraz jak wygląda cały proces:

```bash
mltk doctor
```
Sprawdza Twój sprzęt i środowisko Python: procesor, kartę graficzną (jeśli jest), pamięć RAM, dysk i zainstalowane pakiety. To zawsze pierwszy krok.

```bash
mltk e2e --work-dir ./tmp_e2e_demo
```
Przeprowadza pełny przykład na CPU od początku do końca: przygotowuje mały zbiór edukacyjny, ocenia dane, robi smoke test, przerywa i wznawia trening, trenuje, ocenia wynik i eksportuje model. Nie rusza Twoich plików, wszystko zostaje w podanym katalogu.

```bash
mltk catalog --count
```
Pokazuje, ile metod treningu jest w katalogu. Jeśli chcesz je przejrzeć, użyj `mltk catalog` (lista) albo `mltk catalog --family adaptation` (tylko jedna rodzina).

## Najczęstsze pytania

**Czy potrzebuję karty graficznej (GPU)?**
Nie. Pełna ścieżka edukacyjna działa na zwykłym CPU. GPU przyda się przy większych modelach, ale na start nie jest potrzebne.

**Czy to coś kosztuje?**
Nie. Wszystkie komendy działają lokalnie na Twoim komputerze. Płatne wynajęcie karty w chmurze wymaga Twojej wyraźnej zgody i ustalonego limitu kosztu w dolarach, inaczej paczka odmówi.

**Czy coś mi nadpisze albo uszkodzi?**
Komendy zapisują pliki tylko w katalogach, które im wskażesz (katalog biegu, katalog eksportu). Checkpointy treningu zapisywane są atomowo: najpierw do pliku tymczasowego, dopiero potem następuje zamiana. Przerwany zapis nigdy nie psuje ostatniego dobrego stanu.

**Co się stanie, jeśli przerwę trening?**
Nic złego. Wciśnięcie Ctrl+C (albo wysłanie sygnału przerwania) pauzuje trening z kodem 75 i zapisuje checkpoint. Ponowne uruchomienie z flagą `--resume` kontynuuje dokładnie od miejsca przerwania, bez cichego zaczynania od zera.

**Nie działa, wyskakuje błąd o braku biblioteki. Co robić?**
Uruchom `mltk doctor`. Pokaże, których pakietów brakuje. Instalator `bash scripts/install.sh cpu` zainstaluje przypięte wersje w osobnym środowisku wirtualnym.

**Czy moje dane są bezpieczne? Czy coś wychodzi do internetu?**
Obliczenia działają lokalnie. Telemetria jest domyślnie wyłączona. Mimo to nie wkładaj danych wrażliwych do logów ani eksperymentów bez podstawy prawnej, bo paczka nie rozstrzyga kwestii RODO. Sekrety w repozytorium sprawdzisz komendą `mltk secret-scan .`.

**Ile trzeba umieć programowania?**
Wystarczą podstawy obsługi terminala i umiejętność przygotowania prostego pliku z danymi (format JSONL). Jeśli pracujesz w Claude Code, możesz po prostu rozmawiać z agentem: napisz na przykład "Pomóż mi wytrenować własny model, zacznijmy w trybie nauki", a skill `ml-guide` poprowadzi Cię za rękę i wyjaśni każde pojęcie.

## Czym to się różni od zwykłego trenowania

- **Czytelne pliki zamiast logów do parsowania**: każdy bieg zostawia za sobą pliki JSON, między innymi `baseline.json` (punkt startowy), `best_metric.json` (najlepszy wynik), `latest.json` (aktualny stan) i plik `DONE` po zakończeniu. Nie musisz nic wyciągać z konsoli.
- **Przerwanie nie niszczy pracy**: atomowe checkpointy i tryb pauzy sprawiają, że trening można przerwać i wznowić bez utraty godzin pracy. Wznowienie weryfikuje zgodność danych i konfiguracji (fingerprint), więc nigdy nie zacznie po cichu od zera.
- **Bramki przed treningiem, nie po fakcie**: komenda `dataset-eval` potrafi powiedzieć "nie trenować", jeśli dane mają wycieki albo duplikaty, a `select` najpierw sprawdza, czy w ogóle nie wystarczy zwykłe odpytywanie modelu (prompting) albo RAG. Trenowanie na złych danych to najczęstszy błąd, więc paczka zatrzymuje Cię przed nim.
- **Eksport bez przywiązania do narzędzia**: gotowy model zapisywany jest w standardowym formacie safetensors razem z tokenizeriem. Wyeksportowany model ładuje się zwykłym kodem transformers, bez żadnych zależności od tej paczki. Eksport sam zresztą testuje świeże wczytanie i inferencję.

## Ścieżki krok po kroku

### Ścieżka 1: Zobacz cały proces na własnym komputerze

1. Sprawdź środowisko:

```bash
mltk doctor
```

2. Uruchom pełny przykład na CPU (kilka minut):

```bash
mltk e2e --work-dir ./tmp_e2e_demo
```

3. Otwórz plik `tmp_e2e_demo/e2e_summary.json`. Znajdziesz tam podsumowanie każdego etapu: decyzję bramki danych (`dataset_gate`), wynik smoke testu, wynik testu "przerwij i wznów" (`resume_parity`), porównanie treningu z punktem startowym (`evaluation`) oraz potwierdzenie eksportu (`export`).

4. Ta sama komenda z flagą `--json` wypisze podsumowanie w jednym obiekcie JSON, wygodnym do dalszej obróbki.

### Ścieżka 2: Sprawdź sprzęt i dobierz metodę

1. Zrób diagnozę:

```bash
mltk doctor
```

2. Przejrzyj gotowe przykłady zapytań w [examples/README.md](examples/README.md). To 11 scenariuszy gotowych do skopiowania.

3. Wybierz najbliższy scenariusz i uruchom selektor, na przykład:

```bash
mltk select --request-json examples/request_cpu_tiny_edu.json
```

4. Przeczytaj odpowiedź. Selektor może zwrócić konkretne polecenie ("nie trenuj, wystarczy prompting"), ostrzeżenie o danych albo konkretną metodę z katalogu. To normalne, że pierwsza odpowiedź brzmi "nie trenuj": sprawdzenie, czy trening jest w ogóle potrzebny, to cel tej komendy.

### Ścieżka 3: Sprawdź swój dataset przed treningiem

1. Przygotuj pliki JSONL z danymi: po jednym rekordzie na linię. Domyślnie bramka oczekuje pól `text` i `label`, na przykład:

```json
{"text": "Przykładowy tekst rekordu", "label": "klasa_a"}
```

Potrzebujesz co najmniej dwóch plików: treningowego i testowego. Trzeci, walidacyjny, jest opcjonalny, ale zalecany.

2. Uruchom ocenę:

```bash
mltk dataset-eval --train dane/train.jsonl --test dane/test.jsonl --val dane/val.jsonl
```

3. Przeczytaj wynik i kod wyjścia komendy:
   - `0` oznacza "gotowy", możesz iść dalej.
   - `1` oznacza "z zastrzeżeniami", trening możliwy, ale przeczytaj ostrzeżenia.
   - `2` oznacza "nie trenować", dane mają blokery do naprawienia.

4. Jeśli Twoje dane mają inne pola, powiedz to bramce. Na przykład dla pól `prompt` i `completion` bez etykiet:

```bash
mltk dataset-eval --train dane/train.jsonl --test dane/test.jsonl --required-fields "prompt,completion" --text-field prompt
```

### Ścieżka 4: Zaplanuj konfigurację treningu

1. Uruchom planer z opisem swojego przypadku. Profile to "szybki test", "zbalansowany" albo "najlepsza jakość":

```bash
mltk plan --profile zbalansowany --model-params-b 3 --method qlora --dataset-rows 2000 --avg-tokens 512 --time-budget-hours 4 --vram-gb 8
```

2. Bez karty graficznej podaj ręcznie pamięć dostępną dla planera: flagi `--ram-gb` i `--vram-gb` (domyślnie 16 i 0).

3. Przeczytaj w odpowiedzi pole `uncertainty_note`: szacunki pamięci i czasu są przybliżone. Pole `oom_fallback_order` podaje kolejność reakcji, gdy zabraknie pamięci.

### Ścieżka 5: Wytrenuj model i bezpiecznie go przerwij

1. Uruchom trening. Minimalna komenda wymaga katalogu biegu i dwóch plików danych:

```bash
mltk train --run-dir runs/moj_bieg --train-file dane/train.jsonl --val-file dane/val.jsonl
```

Domyślnie robi 10 kroków, co wystarcza na pierwszy raz. Do dłuższego treningu dodaj `--max-steps`.

2. Kiedy chcesz przerwać, wciśnij Ctrl+C. Trening zatrzyma się z kodem 75 i zapisanym checkpointiem.

3. Wznów dokładnie od miejsca przerwania:

```bash
mltk train --run-dir runs/moj_bieg --train-file dane/train.jsonl --val-file dane/val.jsonl --resume
```

4. Dłuższe treningi wygodniej prowadzić kontrolerem w tle, który przeżyje zamknięcie terminala:

```bash
scripts/train_ctl.sh start  --run-dir runs/moj_bieg -- --train-file dane/train.jsonl --val-file dane/val.jsonl --max-steps 200
scripts/train_ctl.sh status --run-dir runs/moj_bieg
scripts/train_ctl.sh stop   --run-dir runs/moj_bieg
scripts/train_ctl.sh resume --run-dir runs/moj_bieg
```

5. Po zakończeniu zajrzyj do katalogu biegu. Znajdziesz tam checkpointy, katalog `best_adapter` z najlepszymi wagami, `final_adapter` z ostatnimi oraz plik `DONE` jako potwierdzenie pełnego wykonania.

6. Przed poważnym wielogodzinnym treningiem przetestuj mechanizm wznowienia na małym przykładzie:

```bash
mltk resume-test --work-dir ./tmp_resume_demo
```

Komenda porównuje wagi z biegu przerwanego i wznowionego z biegiem ciągłym i wypisuje "SPASOWANY", jeśli są zgodne.

### Ścieżka 6: Wyeksportuj gotowy model

1. Wyeksportuj wynik treningu do osobnego katalogu:

```bash
mltk export --run-dir runs/moj_bieg --export-dir eksport/moj_model
```

2. Komenda scala adapter LoRA z modelem bazowym, zapisuje wagi w formacie safetensors razem z tokenizerem, a na koniec testuje świeże wczytanie modelu i wygenerowanie odpowiedzi na prompt kontrolny.

3. Własny prompt kontrolny podasz flagą `--sample-prompt`.

### Ścieżka 7: Narzędzia pomocnicze

- Sprawdzenie, czy w projekcie nie ma przypadkowo zapisanych kluczy i haseł:

```bash
mltk secret-scan .
```

Kod wyjścia `0` oznacza czysto, `1` oznacza trafienia do przejrzenia.

- Przejrzenie metod jednej rodziny z katalogu, na przykład adaptacji:

```bash
mltk catalog --family adaptation
```

## Gdy coś nie działa

**Zabrakło pamięci (OOM) podczas treningu.**
Zmniejsz `--batch-size`, skróć `--max-seq-len` albo zmniejsz `--lora-r`. Kolejność zalecanych reakcji znajdziesz w polu `oom_fallback_order` planu z `mltk plan`. Uwaga: zmiana konfiguracji po błędzie OOM zmienia fingerprint biegu, więc kontynuację prowadź w nowym katalogu `--run-dir`, a nie w starym z `--resume`.

**Przerwałem trening i chcę wznowić.**
Uruchom tę samą komendę z flagą `--resume`. Jeśli trening zakończył się kodem 75, checkpoint jest zapisany i gotowy. Jeśli dostaniesz kod 2 i błąd wznowienia, oznacza to niezgodność fingerprintu danych albo konfiguracji: celowa zmiana wymaga świadomego startu od zera albo nowego katalogu biegu.

**`mltk dataset-eval` zwraca "nie trenować".**
To nie porażka, tylko ochrona. Przeczytaj pole `blockers` w odpowiedzi: najczęstsze przyczyny to duplikaty, wycieki tych samych przykładów między podziałami, brakujące wartości w wymaganych polach albo wzorce danych osobowych. Popraw dane i uruchom ocenę ponownie.

**Brakuje mi jakiegoś modułu Pythona.**
Uruchom `mltk doctor`, sekcja o pakietach pokaże dokładnie czego brakuje. Potem uruchom `bash scripts/install.sh cpu` (albo profil dla swojego sprzętu), który stworzy środowisko wirtualne z przypiętymi wersjami bibliotek.

**Boję się, że commitowałem sekrety do projektu.**
Uruchom `mltk secret-scan .` w katalogu projektu. Skaner wypisze trafienia, a kod wyjścia `1` podpowie, że coś znaleziono. Znalezione klucze unieważnij i wymień, a nie tylko usuń z historii.

## Mini-słowniczek

- **Dataset**: zbiór przykładów, na których model się uczy i jest sprawdzany. Jakość datasetu zwykle ważniejsza niż jego rozmiar.
- **Split train/val/test**: podział danych na część treningową (uczenie), walidacyjną (strojenie) i testową (końcowa ocena). Test nie może przeciekać do treningu, bo ocena byłaby zawyżona.
- **Bramka (gate)**: automatyczna decyzja "gotowy / z zastrzeżeniami / nie trenować" wydawana na podstawie oceny danych.
- **Checkpoint**: zapisany stan treningu (wagi, optymalizator, pozycja w danych), pozwalający wznowić bieg od tego miejsca.
- **Baseline**: punkt odniesienia mierzony przed treningiem. Bez niego nie wiesz, czy trening cokolwiek poprawił.
- **Smoke test**: krótki trening na kilku krokach, który szybko wykrywa błędy konfiguracji i danych, zanim uruchomisz długi bieg.
- **LoRA**: metoda dostrajania modelu przez trenowanie tylko małych macierzy zamiast wszystkich wag. Wymaga dużo mniej pamięci niż pełny fine-tuning.
- **Adapter**: mały zestaw wytrenowanych wag LoRA, które można scalić z modelem bazowym przy eksporcie.
- **VRAM**: pamięć karty graficznej. To ona, a nie dysk, zwykle ogranicza rozmiar modelu, który zmieścisz.
- **Safetensors**: bezpieczny i szybki format zapisu wag modelu, bez wykonywania ukrytego kodu, w przeciwieństwie do starego pickle.

## Gdzie szukać dalej

- [Słowniczek pojęć treningu](docs/glossary.md): 39 haseł od podstaw uczenia po LoRA, QLoRA, GRPO i GGUF.
- [Przykłady zapytań do selektora](examples/README.md): 11 gotowych scenariuszy JSON.
- [Konfiguracja MCP i bezpieczeństwo](docs/mcp-setup.md): Hugging Face MCP, lokalny MLflow, opcjonalnie W&B i RunPod.
- [Koszty i wynajem GPU w chmurze](docs/cost-and-cloud-gpu.md): zasady zgody i limitów kosztu.
- [Status weryfikacji](docs/verification-status.md): uczciwa tabela, co jest przetestowane, a co tylko szablonem.
- [README](README.md): pełny opis projektu, także w wersji angielskiej.
