# ml-training-kit: projekt paczki startowej

Status: zaakceptowany (2026-11-28).

## Cel i powód
Plugin do Claude Code, który uczy i prowadzi trening własnych modeli. Odbiorca zna agentów, subagentów, worktrees i MCP, ale nie zna treningu modeli. Rdzeń procesu jest wspólny dla różnych danych, a typ danych zmienia moduł (bibliotekę, model, metryki). Sprzęt odbiorcy jest nieznany, więc paczka najpierw go diagnozuje.

## Cele
- Przeprowadzić początkującego przez cały cykl: sprzęt, model i strategia, dane, konfig, trening, monitoring, ewaluacja, eksport.
- Tryb nauki (wyjaśnia każdy krok) i tryb prowadzenia (wykonuje ustaloną procedurę).
- Powtarzalność: przypięte wersje, jawne konfigi, baseline, checkpointy, test wznowienia.
- Płatne zasoby tylko po zgodzie, z limitem kosztu.
- Samodzielna paczka, bez zależności od czyjejkolwiek prywatnej infrastruktury.

## Czego nie robimy
Własnego frameworka ani MCP treningowego, GUI, orkiestracji klastrów, anonimizacji, ustalania podstawy prawnej ani oceny zgodności regulacyjnej.

## Czego unikać (porażka, nawet gdy działa)
- Wyniku nie da się odtworzyć z zapisanej konfiguracji.
- Auto-resume po cichu zaczyna od zera.
- Sukces mierzony tylko spadkiem loss, bez baseline i metryk zadania.
- Niezweryfikowany konfig idzie od razu na pełną skalę.
- Przykład działa tylko na maszynie autora.
- Fragmenty wrażliwych danych w logach, nazwach eksperymentów lub checkpointach.
- Płatne GPU bez zgody albo limitu.
- Początkujący przytłoczony liczbą skilli.
- Hook prywatności przedstawiany jako gwarancja.

## Ograniczenia
- Domyślne ustawienia konserwatywne i łatwe do nadpisania.
- Wersje frameworków, ich zgodność oraz dostępność i konfiguracja MCP: do weryfikacji w dokumentacji.
- Zewnętrzne frameworki zmieniają API, więc moduły wymagają utrzymania.
- Nie da się przetestować każdej konfiguracji sprzętu.

## Podejścia
- **A (wybrane):** plugin na gotowych frameworkach, wspólny rdzeń i wymienne moduły. Tekstowy konfig agent łatwo tworzy i sprawdza, a własnego kodu jest mało. Zależy od cudzych frameworków.
- **B:** własny framework i MCP. Pełna kontrola, wysoki koszt utrzymania.
- **C:** skille i szablony na LLaMA-Factory. Najszybsze, z GUI, słabsza automatyzacja.

## Składniki
**Rdzeń:** diagnoza sprzętu, dane, konfig, uruchomienie i wznowienie, monitoring, ewaluacja, eksport.

**Twarde zasady treningu**
- Atomowe checkpointy z pełnym stanem, obsługa SIGTERM.
- Auto-resume nigdy po cichu nie zaczyna od zera.
- Przed długim treningiem test „przerwij i wznów” porównany z biegiem ciągłym.
- Przed pełnym treningiem smoke test na kilku krokach i baseline.

**Moduły**
- LLM (pierwszy): Axolotl domyślnie, Unsloth na słabą kartę, pod spodem TRL/PEFT. LoRA, QLoRA, pełny fine-tuning, continued pretraining, SFT, DPO, GRPO, destylacja, mały trening od zera w celach edukacyjnych.
- Obrazy: PyTorch, timm, MONAI (wolumeny 3D).
- Tabele i sygnały: lekki szablon startowy.

## Katalog metod treningu
Cel to pełne pokrycie głównych rodzin metod. „Wszystkie” nie da się zagwarantować, bo powstają nowe, więc katalog ma jeden format karty i łatwo go rozszerzać.
- **Od zera i pretraining:** trening od zera, self-supervised (masked, contrastive, autoregresyjny), continued i domain pretraining, rozszerzanie tokenizera.
- **Adaptacja:** transfer learning, linear probe, zamrażanie warstw, pełny fine-tuning, PEFT (LoRA, QLoRA, DoRA, adaptery, prompt i prefix tuning, IA3).
- **Strojenie zachowania:** nadzorowane i SFT, DPO, IPO, KTO, ORPO, SimPO, reward model, RLHF z PPO, GRPO, RLAIF.
- **Efektywność i łączenie:** destylacja, pruning, kwantyzacja (w tym QAT), model merging, MoE.
- **Schematy uczenia:** nienadzorowane, półnadzorowane, active, multi-task, curriculum, continual, meta i few-shot, federacyjne, z prywatnością różnicową.
- **Skala:** jedno GPU, DDP, FSDP, DeepSpeed ZeRO; mixed precision, gradient accumulation i checkpointing.
- **Typy modeli:** LLM, embeddingi i rerankery, klasyfikatory, multimodalne i VLM, obrazy (klasyfikacja, detekcja, segmentacja, dyfuzja), audio i mowa, szeregi czasowe i sygnały, tabele (w tym gradient boosting), RL.
- **Generatywne i adwersarialne:** GAN, trening odporny na ataki, denoising/score matching, flow matching, modele spójności.
- **Uczenie metryk i ranking:** triplet, ArcFace i CosFace, InfoNCE, funkcje rankingowe (dla embeddingów i rerankerów).
- **Naśladowanie:** behavioral cloning, DAgger, odwrotne RL, GAIL.
- **Modele rozumujące:** process reward model, rejection sampling fine-tuning, STaR.
- **Alternatywy bez treningu:** prompting i RAG. Agent sprawdza je najpierw.

**Karta metody:** kiedy używać i kiedy nie, wymagane dane (format, orientacyjna ilość), sprzęt, narzędzie, szablon konfigu, metryki, typowe błędy, źródło i status: „przetestowane”, „szablon nieprzetestowany” albo „tylko opis”. W pierwszym wydaniu każda metoda ma kartę, ale nie każda uruchamialny szablon.

## Dobór treningu
Agent zbiera: cel i miarę sukcesu, typ i ilość danych, etykiety, sprzęt, dostępny czas, budżet, licencję i wymagania prywatności. Braki dopytuje. Reguły są zapisane w plikach (tabele decyzyjne), nie w pamięci modelu. Wynik to rekomendacja z uzasadnieniem, tańsza alternatywa, odrzucone opcje i ryzyka. Może brzmieć „nie trenuj” albo „najpierw popraw dane”. Zestaw scenariuszy testowych sprawdza, czy agent dobiera zgodnie z regułami.

## Datasety
- **Budowa:** definicja zadania i instrukcja etykietowania, źródła i licencje, ekstrakcja i czyszczenie, formaty pod metodę (np. czat, pary preferencji), etykietowanie ręczne i wspomagane modelem, dane syntetyczne, augmentacja, balansowanie, deduplikacja, podział na train, val i test (grupowy lub czasowy), wersjonowanie, karta datasetu.
- **Ocena:** schemat i braki, duplikaty i bliskie duplikaty, wycieki między podziałami i skażenie benchmarkami, rozkład klas i długości, jakość etykiet (zgodność anotatorów, próbka do przeglądu), reprezentatywność i bias, dane osobowe, krzywa uczenia pokazująca, czy brakuje danych.
- **Bramka:** raport z wynikiem „gotowy”, „z zastrzeżeniami” albo „nie trenować”. Błędy krytyczne (np. wyciek do testu) blokują trening.

## Konfiguracja pod cel, czas i sprzęt
- Wejście: wynik doctor (GPU, VRAM, RAM, dysk, liczba kart), cel jakościowy, limit czasu i kosztu.
- Profile: „szybki test”, „zbalansowany”, „najlepsza jakość”.
- Planer dobiera model, metodę, precyzję, batch, akumulację, długość sekwencji, learning rate i scheduler, liczbę epok lub kroków, częstość ewaluacji i checkpointów.
- Szacunek VRAM i czasu przed startem jest przybliżony; po krótkim biegu kalibracyjnym agent liczy czas i koszt z realnego tempa.
- Gdy cel nie mieści się w czasie lub sprzęcie, agent mówi to wprost i proponuje kompromisy.
- Przy OOM stosuje ustaloną kolejność kroków i zapisuje każdą zmianę.

**Skille:** katalog metod i dobór treningu; budowa datasetu; ocena datasetu; planer konfiguracji; przewodnik krok po kroku; diagnoza sprzętu; dobór modelu (licencja, VRAM); dobór strategii; dane (podział, wycieki, duplikaty); konfig; uruchomienie i wznowienie; błędy (OOM, loss NaN, brak spadku, overfitting); ewaluacja; eksport (np. GGUF); wypożyczone GPU z limitem kosztów.

**Persony:** mentor ML, inżynier danych, inżynier treningu, recenzent ewaluacji, strażnik prywatności, architekt modeli i metod, kontroler kosztów GPU, detektyw błędów treningu, inżynier eksportu i wdrożenia.

**MCP (tylko gotowe):** Hugging Face, śledzenie eksperymentów (np. W&B lub MLflow), opcjonalnie dostawca GPU (np. RunPod). Bez sekretów w paczce, tylko `.env.example`.

**Narzędzia:** skrypt doctor, instalator z przypiętymi wersjami, szablony konfigów, przykład end-to-end na małym publicznym zbiorze.

**Prywatność:** surowe wrażliwe dane nie trafiają do Claude, MCP ani chmury bez podstawy prawnej. Domyślnie dane publiczne lub syntetyczne, telemetria i wysyłka modeli wyłączone. Hook blokujący odczyt katalogu z danymi to tylko dodatkowe zabezpieczenie. Dane wrażliwe podlegają RODO; paczka tego nie rozstrzyga.

## Decyzje po kontroli projektu (zaakceptowane)
- **Pierwsze wydanie:** uruchamialne ścieżki tylko dla LLM. Obrazy, tabele i sygnały mają karty metod i szablony oznaczone jako nieprzetestowane.
- **Sprzęt (po weryfikacji dokumentacji):** trening wspierany na GPU NVIDIA (CUDA; Ampere+ dla bf16 i Flash Attention) oraz AMD (ROCm w Axolotl i Unsloth), a na Apple Silicon (Mac) przez Unsloth (MPS/MLX, oznaczone jako nieprzetestowane lokalnie). Na samym CPU działają dobór, praca na danych, planowanie oraz mały przykład edukacyjny/testy wznowienia, a doctor wskazuje ścieżkę do GPU lokalnego lub w chmurze.
- **Uruchamianie:** długi trening działa w tle, niezależnie od sesji Claude, ze skryptem start, status, stop i wznowienie oraz logiem.
- **Obsługa:** jedno główne wejście (przewodnik), które samo wybiera pozostałe skille i persony.

## Co zostawiamy wykonawcy
Układ katalogów, treść skilli, implementację doctor, instalatora i testów, publiczny zbiór i metryki przykładu, domyślne śledzenie eksperymentów, zakres integracji z dostawcą GPU, działanie hooka, wersje pakietów po weryfikacji, hiperparametry przykładu.

## Kryteria ukończenia
- Świeża instalacja przechodzi doctor, który jasno mówi, czego brakuje.
- Przykład end-to-end kończy się eksportem i uruchomieniem modelu.
- Smoke test, baseline i test wznowienia działają; brak cichego startu od zera jest pokryty testem.
- Skille i persony mają opisy oraz warunki wejścia i wyjścia.
- MCP opisane, brak sekretów w repo sprawdzony.
- Płatne zasoby wymagają zgody i limitu.
- Paczka działa bez prywatnej infrastruktury autora.
- To, czego nie dało się przetestować, jest oznaczone w dokumentacji.
- Każda metoda z katalogu ma kartę ze statusem.
- Scenariusze doboru (w tym „nie trenuj” i „za mało sprzętu lub czasu”) dają oczekiwane wyniki.
- Ocena datasetu wykrywa celowo wprowadzone duplikaty, wycieki i błędy schematu.
- Planer na przykładowych profilach sprzętu daje konfig z szacunkiem i oznaczeniem niepewności.
