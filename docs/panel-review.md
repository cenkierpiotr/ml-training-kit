# Panel 5 person: czy paczka wystarcza na start (2026-11-28)

Metodologia: 5 równoległych subagentów (fork, pełny kontekst paczki), każda persona czytała inne pliki źródłowe i oceniała wystarczalność z własnej perspektywy. Dodatkowo persona inżyniera treningu zorganizowała rundę dyskusji krzyżowej (4 rundy) z ostrymi pytaniami między personami. Realne konteksty oceny: odbiorca zna agenty/MCP, nie zna treningu; możliwe dane wrażliwe z własnym sofcie do anonimizacji; prawdopodobnie brak własnego GPU.

## Werdykty (5 niezależnych ocen)

| Persona | Werdykt | Najostrzejsza luka |
|---|---|---|
| Mentor ML | Wystarcza po drobnych poprawkach | Ścieżki GPU nieprzetestowane |
| Inżynier treningu | Wystarcza po poprawkach | Twarde zasady poza CPU to procedura, nie kod |
| Inżynier danych | Po poprawkach | Fałszywe poczucie bezpieczeństwa przy danych wrażliwych |
| Strażnik prywatności | Po poprawkach; dla danych wrażliwych bez bramki = niewystarcza | Brak twardej bramki "dane wrażliwe" na starcie |
| Architekt modeli i metod | Po poprawkach | 3 dziury w tabeli decyzyjnej |

Kontekst krzyżowy (runda dyskusji): 4/5 "wystarcza po poprawkach", strażnik prywatności eskalował do "niewystarcza" dla danych wrażliwych (art. 9 RODO, transfer do chmury bez DPA, brak NER PII PL).

## Porozumienia (konsensus 5/5 lub 4/5)

1. Rdzeń CPU wzorcowy: atomowe checkpointy (tmp+os.replace), ResumeError zamiast cichego restartu od 0, SHA256 weryfikowany przy odczycie, DONE, SIGTERM->75, test przerwij-i-wznów. "Odmowa zamiast cichego restartu to rzadkość."
2. Największy problem strukturalny: twarde zasady egzekwuje tylko mini-silnik CPU. Poza nim (axolotl/unsloth/trl, chmura) obowiązują jako procedura agenta, nie jako kod: brak stop-lossa GPU (padnięta sesja = żywy pod, 36-72 USD/dobę), brak watchdogu zabijającego pod po DONE/błędzie.
3. Katalog 12 rodzin bez kuracji przytłacza początkującego; odbiorca potrzebuje jednej odpowiedzi ("SFT+QLoRA"), nie menu z GAN-ami i destylacją. ml-guide jako jedno wejście łagodzi to, ale słowniczek pojęć i przykłady wejść (examples/request_*.json) by pomogły.
4. Brak mostu "TWOJE dane -> JSONL -> szablon axolotl": e2e trenuje mini-model od zera (zabawka edukacyjna), a dane odbiorcy to własne dokumenty PDF/OCR. To miejsce, gdzie na pewno utknie.
5. Szablony GPU "nieprzetestowane lokalnie" = przeniesienie ryzyka na odbiorcę; pierwsza awaria to dependency hell (flash_attn/bnb vs torch/CUDA), nie trening. Oznaczenie jest uczciwe (verification-status), ale ryzyko realne.

## Odkryte luki per persona (TOP 3 kazdej)

### Mentor ML (dydaktyka)
1. Ścieżka GPU to jedyny etap bez zweryfikowanej drogi; wymagania wersji (py>=3.12, Ampere+ dla bf16/FA) wywalą się dopiero na karcie kolegi.
2. Brak gotowych przykładów wejść do mltk select/plan (JSON do skopiowania); osoba z 1998 nie wie, skąd wziąć avg_tokens.
3. Brak słownika pojęć (bf16/QLoRA/DPO jednym miejscem); katalog metod za gęsty na pierwszy kontakt.
Uspokajające: ml-guide jako jedno wejście, pełny przetestowany cykl CPU, twarde bramki w kodzie, uczciwy verification-status.

### Inzynier treningu (wiarygodnosc produkcyjna)
1. Handler SIGTERM nie maskuje drugiego sygnału (systemd po grace period daje SIGKILL) i nie sprząta sierot tmp.
2. OOM_FALLBACK_ORDER koliduje z fingerprintem: obcięcie batch po OOM = zmieniony konfig = wznowienie odmówi (reguła powinna jawnie mówić: zmiana po OOM = nowy run_dir).
3. RNG: brak torch.cuda.get_rng_state_all(); fingerprint bez wersji kodu trainera.
TOP 3 pułapki GPU: dependency hell; mltk nie otacza axolotla (cichy restart, rzadkie checkpointy); budget_consent bez watchdogu (może ustawić sam agent).

### Inzynier danych (dane wrażliwe)
1. Anonimizacja wyłączona z zakresu (świadomie), ale bez wskazania żadnej ścieżki/narzędzia (Presidio, NER) dla kogoś, kto chce je budować.
2. PII wolnotekstowe PL: nazwiska, adresy, identyfikatory spraw, NIP: regexy (PESEL/email/telefon) tego nie łapią; paczka nie sygnalizuje tego jako ograniczenia skanera.
3. Wyciek grupowy po ID encji niewykrywalny: bramka porównuje treść, nie encje; ta sama jednostka w train i test przejdzie. Brak kontroli "czy jest kolumna grupy i czy została użyta".
Dodatkowo: Jaccard 0.85 przepuszcza parafrazy i fleksję PL; near-dup tylko 5000 unikalnych rekordów; brak k-anonymity; detekcja skażenia benchmarkami nie istnieje.

### Straznik prywatnosci (dane wrażliwe)
1. Kanał ludzki i chmurowy niepilnowany: wklejanie rekordów do rozmowy (hook chroni tylko private_data/), MCP HF/RunPod gotowe do wysyłki danych/checkpointów zanim ktokolwiek zauważy (MLTK_AUTO_PUSH_TO_HUB=0 chroni tylko Hub).
2. Checkpointy i logi: trening na danych wrażliwych wypala PII do wag (memorization); sample_prompt loguje output inferencji, który może zwrócić zapamiętane dane treningowe.
3. Disclaimer uczciwy (brak anonimizacji powtarzany konsekwentnie), ale brak twardej bramki "dane wrażliwe -> dostęp tylko lokalnie, DPIA, art. 9 RODO, DPA przed chmurą" na samym starcie.
Hook i PII-scan: "realnie mało, ale nie zero": chroni przed wpadką, nie przed wyciekiem datasetu wrażliwego.

### Architekt modeli i metod (pokrycie decyzyjne)
1. Klasyfikacja tekstu: has_labels=true na tekście ląduje w SFT+QLoRA (generatywnie): brak gałęzi "enkoder-klasyfikator (BERT+PEFT)".
2. Mac/Apple Silicon: doctor sonduje tylko nvidia/rocm -> vram=0 -> R04D insufficient_resources, choć katalog zna Unsloth-MLX; tabela nie ma gałęzi MPS/MLX.
3. Pary preferencji przy <8GB VRAM i budżecie 0: R05A/R06 wymagają >=8GB, R05B >=16GB -> spada do R99_NO_MATCH zamiast "mały model 4-bit / SFT na chosen".
Dodatkowo: brak uruchamialnej ścieżki embeddings/rerankers; brak ewaluacji beyond eval_loss (benchmarki/sędzia/win-rate); brak multi-GPU w planerze. Katalog uczciwy co do statusów (1x przetestowane, 5x szablon, reszta tylko opis).

## Spory i pytania miedzy personami (runda krzyzowa)

- Straznik -> kontroler kosztow: "kto i na jakiej umowie powierzenia wrzuci wrażliwe dane na cudze GPU, gdy limit ktoś podniesie o 3 w nocy?": potwierdzone: zgoda (--budget-consent, MLTK_CLOUD_BUDGET_LIMIT_USD) może być nadana przez samego agenta, nie jest powiązana z człowiekiem.
- Kontroler -> inzynier treningu: "ile płatnych minut GPU kosztuje sekwencja baseline+smoke+przerwij-i-wznów i dlaczego nie robić jej na CPU/mini-modelu, skoro sprawdza logikę wznawiania, a nie przepustowość GPU?": mocny argument: test wznowienia weryfikuje logikę stanu, nie wymaga CUDA.
- Inzynier treningu -> kontroler: "który proces fizycznie tnie instancję o 4 rano?": nikt, brak watchdog; train_ctl.sh kończy się kodem wyjścia, ale nikt nie zabija poda.
- Inzynier danych -> straznik: "ile wierszy twojego anonimowego datasetu jest unikalnych po trójce (wiek, powiat, rok wizyty)?": zgoda: SHA256 to pseudonimizacja, nie anonimizacja.
- Straznik vs reszta: jedyna eskalacja do "niewystarcza" (dla danych wrażliwych). Argumenty: art. 9 RODO, pipeline domyślnie lokuje realne dane w train/val.jsonl w repo, brak NER PII PL, brak k-anonymity, sample_prompt loguje outputy.

## Odkryte bledy techniczne (do weryfikacji/naprawy)

1. OOM vs fingerprint: zmiana konfigu po OOM rozjeżdża fingerprint -> wznowienie odmówi. Reguła powinna jawnie mówić: zmiany OOM = nowy run_dir albo wyłączenie kluczy OOM z fingerprintu.
2. RNG GPU: mini-silnik zapisuje torch.get_rng_state() (CPU), ale nie torch.cuda.get_rng_state_all().
3. SIGTERM: brak maskowania drugiego sygnału i sprzątania sierot tmp przy zapisie checkpointu.
4. Fingerprint nie zawiera wersji kodu trainera.
5. Near-dup: limit 5000 unikalnych rekordów + pomijanie tokenów z posting list >200 = smoke test na większych zbiorach (jawnie ostrzeżone, ale warto podkreślić w skillu).
6. Secret-scan łapie klucze, ale nic nie blokuje commita train.jsonl (danych): brak pre-commit na pliki danych.
7. Selector: brak gałęzi klasyfikacji tekstu (enkoder+PEFT), Mac/MPS/MLX, preferencje <8GB VRAM budżet 0.

## Priorytety poprawek przed oddaniem koledze

1. Stop-loss GPU w kodzie (nie procedura): watchdog z deadline = budżet/stawka, licznik skumulowanego kosztu per run, automatyczny stop poda po DONE/75/błędzie, zgoda wymagająca potwierdzenia człowieka (nie agenta).
2. Pakiet "dane wrażliwe": group-split po ID encji, NER PII dla PL (nazwiska, adresy, identyfikatory spraw), k-anonymity na quasi-identyfikatorach, komunikat o art. 9 RODO/DPIA/DPA przed transferem do chmury, MCP HF wyłączone domyślnie przy danych wrażliwych, pre-commit na pliki danych.
3. Most demo -> własne dane: skill/skrypt "twoje pliki -> JSONL (format czatu) -> szablon axolotl", kuracja katalogu do domyślnej rekomendacji "SFT+LoRA (QLoRA na 8-12GB)".
4. Gałęzie decyzyjne: klasyfikacja tekstu (BERT+PEFT), Mac/MPS/MLX, preferencje <8GB VRAM budżet 0.
5. Uzupełnienia dydaktyczne: examples/request_*.json do select/plan, słowniczek pojęć, komunikat "e2e to zabawka edukacyjna, Twoja droga to fine-tuning LLM przez axolotl".
6. Drobiazgi: maskowanie drugiego SIGTERM, fingerprint z wersją kodu, nie logować outputów sample_prompt przy danych wrażliwych, gałąź embeddings/ewaluacji beyond-loss.

## Wniosek zbiorczy

4/5 person: paczka wystarcza po poprawkach; strażnik prywatności: dla danych wrażliwych bez twardej bramki i stop-lossa NIEWYSTARCZA. Wspólny mianownik: rdzeń (CPU, bramki, checkpointy, uczciwość oznaczeń) jest solidny; ryzyko koncentruje się w (a) pierwszym prawdziwym biegu GPU, (b) transferze wrażliwych danych do czegokolwiek, (c) przepaści demo -> własne dane. Priorytet 1-2 z listy wyżej to minimum przed oddaniem, jeśli odbiorca zacznie od danych wrażliwych.
