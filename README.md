# ml-training-kit

Plugin do Claude Code, który uczy i prowadzi krok po kroku przez trening własnych modeli ML/LLM: od diagnozy sprzętu i wyboru metody, przez bramkę jakości danych i planowanie konfiguracji, po bezpieczny trening z atomowymi checkpointami, ewaluację i eksport gotowego modelu.

## Problem i rozwiązanie

### Problem

Coraz więcej osób sprawnie pracuje z agentami AI w Claude Code: pisze skille, komendy i pipeline'y. Ale gdy przychodzi moment na wytrenowanie własnego modelu, brakuje mapy. Pytań jest mnóstwo: LoRA czy QLoRA, Unsloth czy Axolotl, ile VRAM, jaki learning rate, kiedy SFT, a kiedy DPO. Konsekwencje bywają kosztowne:

- **Pieniądze za okno**: wynajem chmurowego GPU bez realnej potrzeby, bo nikt nie sprawdził, że prompting i RAG w tym przypadku wystarczą.
- **Utrata pracy**: wielogodzinny trening pada po przerwaniu, bo zabrakło checkpointów albo zapis uciął się w połowie i zepsuł ostatni dobry stan.
- **Wyciek danych**: dane wrażliwe przez nieuwagę trafiają do logów, narzędzi do trackingu albo do chmury bez podstawy prawnej.
- **Trenowanie z rozpędu**: bardzo często trenowanie modelu to po prostu błąd, a najpierw trzeba poprawić dane albo dopracować prompty.

### Rozwiązanie

Plugin prowadzi krok po kroku przez cały cykl życia własnego modelu: diagnoza sprzętu, dobór metody, bramka jakości danych, plan konfiguracji, trening z atomowymi checkpointami, ewaluacja i eksport. Twardo pilnuje bezpieczeństwa, kosztów i jakości danych. Mówi wprost, kiedy **NIE trenować** i kiedy **najpierw poprawić dane**. Główne wejście `ml-guide` orkiestruje pozostałe 10 skillów i 9 person w dwóch trybach: **tryb nauki** (tłumaczy pojęcia i sens każdego kroku przed jego wykonaniem, z pomocą słowniczka) i **tryb prowadzenia** (sprawnie przechodzi przez procedurę i pilnuje twardych bramek).

## Co to jest i jak działa

- **Co:** plugin do Claude Code, który zamienia niepewność w powtarzalny proces treningowy: katalog 96 metod w 13 rodzinach, twarda bramka jakości danych, planer konfiguracji i silnik treningowy z bezpiecznym wznowieniem.
- **Po co:** żeby nie tracić pieniędzy na zbędne GPU, nie tracić godzin pracy przez brak checkpointów i nie narażać danych wrażliwych.
- **Dlaczego:** większość porażek z własnymi modelami wynika z decyzji podjętych na starcie, nie z samego treningu. Dlatego paczka wymusza kolejność: najpierw sprawdź, czy trening w ogóle jest potrzebny, potem zabezpiecz dane, dopiero na końcu trenuj.
- **Dla kogo:** dla osób znających pracę z agentami w Claude Code, które nigdy wcześniej nie trenowały modeli. Nie musisz znać skilli paczki ani bibliotek: wystarczy jedno główne wejście `ml-guide`, które samo dobiera kolejne etapy i persony. Testowana ścieżka uruchomieniowa obejmuje modele LLM (w tym lokalny przykład edukacyjny na CPU), klasyfikację tekstu na enkoderach, obrazy, tabele i sygnały.
- **Jak działa:** w sesji Claude wywołujesz skill `ml-guide`. On prowadzi przez 5 kroków cyklu (opisanych niżej), w razie potrzeby delegując do wyspecjalizowanych skillów (diagnoza sprzętu, selektor metod, bramka danych, planer konfiguracji, trening, ewaluacja, budżet chmurowy) i person (mentor, architekt modeli, inżynier danych, inżynier treningu, detektyw od debugowania, recenzent ewaluacji, inżynier eksportu, kontroler kosztów, strażnik prywatności). Tryb nauki tłumaczy przed każdym krokiem, tryb prowadzenia skupia się na sprawnym wykonaniu.

## Szybki start

Trzy sposoby instalacji:

```bash
# 1. Klonowanie repo i instalacja skryptem (venv + przypięte zależności)
git clone <adres-repozytorium> ml-training-kit
cd ml-training-kit
bash scripts/install.sh
```

```bash
# 2. Instalacja jako plugin Claude Code (2.1.275+)
/plugin install ml-training-kit --marketplace twoj-github-user/ml-training-kit
```

```bash
# 3. Uruchomienie z katalogu lokalnego bez instalacji
claude --plugin-dir /sciezka/do/ml-training-kit
```

Po instalacji:

```bash
cp .env.example .env    # opcjonalnie; domyślnie telemetria i auto-push wyłączone
mltk doctor             # diagnoza sprzętu: CPU, CUDA, ROCm, MPS, VRAM, RAM, dysk, pakiety
mltk e2e --work-dir ./tmp_e2e_demo   # pełny deterministyczny przykład na CPU
```

`mltk e2e` przeprowadzi pełną ścieżkę end-to-end na małym modelu edukacyjnym na CPU: bramka datasetu, baseline, smoke test, test „przerwij i wznów”, trening, ewaluacja względem baseline, eksport i test inferencji. Bez płacenia za GPU zobaczysz, jak wygląda cały proces.

W sesji Claude wystarczy napisać, np.: „Pomóż mi wytrenować własny model, zacznijmy w trybie nauki”.

## Cykl pracy w pięciu krokach

1. **Diagnoza sprzętu**: `mltk doctor` rozpoznaje akcelerator (CPU, NVIDIA CUDA, AMD ROCm, Apple Silicon MPS), realny budżet VRAM, RAM, dysk i pakiety. Na Apple Silicon szacuje pamięć współdzieloną jako ułamek RAM. Wynik to profil sprzętowy, z którego korzystają kolejne kroki.
2. **Dobór metody**: `mltk select` najpierw sprawdza prompting i RAG (czy trening jest w ogóle potrzebny), potem reguły z `catalog/decision_rules.yaml` pod sprzęt, cel i dane. Może zwrócić „nie trenuj”, „najpierw popraw dane” albo konkretną metodę z katalogu. Obsługuje GPU CUDA/ROCm, Apple MPS i sam CPU, ma gałęzie dla małych kart (< 8 GB VRAM), klasyfikacji tekstu na enkoderach z PEFT, preferencji przy niskim VRAM, danych tabelarycznych, obrazów i sygnałów.
3. **Bramka jakości danych**: `mltk dataset-eval` weryfikuje schemat, braki, duplikaty, bliskie duplikaty, wycieki między podziałami (także po zmianie wielkości liter/spacji), rozkład klas, długości i wzorce PII. Bez zielonego światła nie ma treningu.
4. **Plan i trening**: `mltk plan` dobiera konfigurację pod sprzęt, cel, czas i profil (szybki test, zbalansowany, najlepsza jakość), z jawną niepewnością, kolejnością reakcji na OOM i ostrzeżeniem, że zmiana konfiguracji po OOM wymaga nowego katalogu biegu (fingerprint). Potem `mltk train` lub `scripts/train_ctl.sh` prowadzą trening z atomowymi checkpointami i obsługą pauzy.
5. **Ewaluacja i eksport**: wynik porównywany z baseline; `mltk export` scala adapter LoRA, zapisuje `safetensors` + tokenizer i testuje świeże wczytanie z inferencją.

## Katalog metod: 96 kart w 13 rodzinach

Każda karta w `catalog/methods.yaml` opisuje: kiedy używać, kiedy **nie** używać, format danych, podpowiedź wolumenu, wymagany sprzęt, narzędzie, metryki, częste błędy, źródło i status weryfikacji (przetestowane / szablon nieprzetestowany / tylko opis).

- **Adaptacja**: LoRA, QLoRA, DoRA, VeRA, LongLoRA, warianty LoRA (rsLoRA, LoRA+, PiSSA), full fine-tuning, zamrażanie warstw, prompt/prefix tuning, IA³, transfer learning, linear probing, adapters.
- **Alignment**: SFT, DPO, IPO, KTO, ORPo, SimPO, RLHF (PPO), GRPO, RLVR, model nagrody, RLAIF, NEFTune.
- **Efektywność**: destylacja, pruning, kwantyzacja, QAT, merge modeli, MoE.
- **Frameworki**: Unsloth, Axolotl, TRL, LLaMA-Factory, `peft`, MLX, lm-eval, serwowanie (vLLM, llama.cpp, TGI), sędzia LLM.
- **Schematy uczenia**: półnadzorowane, aktywne, curriculum, federated, differentially private, etykietowanie przez duży model, multi-task, continual, meta few-shot.
- **Skalowanie**: DDP, FSDP, DeepSpeed ZeRO, mixed precision, gradient accumulation, gradient checkpointing, stabilność treningu, optymalizatory i schedulery.
- **Typy modeli**: LLM, embeddings i rerankery, klasyfikatory, VLM, klasyfikacja/detekcja/segmentacja obrazów, dyfuzyjne, audio/mowa, szeregi czasowe i sygnały, tabele (GBDT), reinforcement learning.
- **Ponadto**: pretraining (od zera, SSL, continued, rozszerzanie tokenizera), generative adversarial, metric learning, imitation, reasoning, alternatywy bez treningu (prompting, RAG).

## Skille, persony i CLI

**11 skilli**: `ml-guide` (główne wejście) + `hardware-doctor`, `method-selector`, `model-selector`, `dataset-builder`, `dataset-gate`, `config-planner`, `training-runner`, `training-debugger`, `evaluation-and-export`, `cloud-gpu-budget`.

**9 person**: `ml-mentor`, `model-architect`, `data-engineer`, `training-engineer`, `debugging-detective`, `evaluation-reviewer`, `export-deployment-engineer`, `cloud-cost-controller`, `privacy-guardian`.

**Komendy CLI (`mltk`)**: `doctor`, `catalog`, `select`, `dataset-eval`, `plan`, `train`, `resume-test`, `export`, `secret-scan`.

Przykładowe zapytania do selektora znajdziesz w `examples/` (11 gotowych scenariuszy JSON) z mapą w `examples/README.md`.

## Twarde zasady bezpieczeństwa treningu

- **Atomowe checkpointy**: zapis przez plik tymczasowy z `fsync` i `os.replace`; przerwany zapis nigdy nie uszkodzi ostatniego dobrego stanu; retencja 3 ostatnich; osierocone pliki tymczasowe są sprzątane przy starcie.
- **Pełny stan wznowienia**: wagi, optymalizator, scheduler, stany RNG (CPU i CUDA), pozycja w danych, najlepsza metryka, fingerprint danych i konfiguracji oraz wersja kodu trenera. Wznowienie weryfikuje zgodność fingerprintu i wersji; niezgodność kończy się `ResumeError`, nigdy cichym restartem od zera.
- **Kontrola procesu**: `SIGTERM`/`SIGINT` pauzują trening (kod wyjścia `75`), plik `DONE` oznacza zakończenie; drugi sygnał w trakcie zapisu checkpointu jest ignorowany, żeby nie uszkodzić zapisu.
- **Zmiana konfiguracji po OOM** (mniejszy batch, akumulacja, checkpointing, krótszy kontekst, mniejsza ranga LoRA) zmienia fingerprint: uruchom kontynuację w nowym katalogu `run_dir` albo świadomie zacznij od zera.

## Kontrola kosztów i chmura

Wynajem płatnego GPU wymaga **jawnej zgody użytkownika** oraz **twardego limitu kosztu w USD** przed startem. Czas na instancji kalibruje się na smoke teście, a po zakończeniu lub pauzie instancja **musi** zostać zatrzymana. Szczegóły: `docs/cost-and-cloud-gpu.md`.

## Prywatność

Domyślnie używaj danych publicznych lub syntetycznych. Nie umieszczaj wrażliwych danych w logach, nazwach eksperimentów, checkpointach, serwerach MCP ani chmurze bez podstawy prawnej. Wbudowany hook prywatności (blokujący oczywiste odczyty katalogu `private_data/`) jest wyłącznie **dodatkowym zabezpieczeniem** i **nie stanowi gwarancji prawnej ani bezpieczeństwa**. `mltk secret-scan` skanuje repozytorium pod kątem przypadkowo zapisanych kluczy. Paczka nie wykonuje anonimizacji i **nie rozstrzyga podstawy prawnej RODO ani regulacji branżowych**.

## Uczciwość co do weryfikacji

**Przetestowane** (88 testów automatycznych + żywe uruchomienia): pełna ścieżka CPU end-to-end, selektor reguł, bramka danych, planer, trener (w tym test „przerwij i wznów”), eksport z inferencją.

**Nieprzetestowane lokalnie**: szablony treningu na GPU NVIDIA/AMD i Apple MPS (oparte na przypiętej dokumentacji; wymagają smoke testu i `mltk resume-test` na docelowym sprzęcie), moduł obrazów i tabel poza ścieżką LLM, zdalne MCP. Pełna tabela: `docs/verification-status.md`.

## Dokumentacja i przykłady

- [Słowniczek pojęć treningu](docs/glossary.md) - 39 haseł od podstaw uczenia po LoRA, QLoRA, GRPO i GGUF.
- [Przykłady zapytań do selektora](examples/README.md) - 11 scenariuszy JSON: QLoRA na 8/24 GB, DPO, klasyfikacja tekstu, obrazy, tabele, LoRA na CPU, Apple MPS, „nie trenuj”, „nie wynajmuj GPU bez zgody”.
- [Konfiguracja MCP i bezpieczeństwo](docs/mcp-setup.md) - Hugging Face MCP, lokalny MLflow MCP, opcjonalnie W&B i RunPod.
- [Koszty i wynajem GPU w chmurze](docs/cost-and-cloud-gpu.md)
- [Status weryfikacji](docs/verification-status.md)

Zacznij od `mltk doctor`.
