# Słowniczek pojęć treningu modeli

Krótki przewodnik dla osób, które znają programowanie i pracę z agentami AI, ale po raz pierwszy podchodzą do trenowania własnych modeli. Każde hasło tłumaczy pojęcie prostym językiem, bez żargonu. Gdy któreś hasło pojawi się w rozmowie z głównym skillem `ml-guide`, agent wyjaśni je w miejscu, bez konieczności otwierania tego pliku.

## 1. Podstawy uczenia

- **Dataset**: zbiór przykładów używanych do uczenia lub sprawdzania modelu. Może zawierać teksty, pytania i odpowiedzi albo inne dane zależne od zadania. Jakość i różnorodność datasetu są często ważniejsze niż sama liczba przykładów.
- **Split train/val/test**: podział danych na część treningową, walidacyjną i testową. Model uczy się na train, val służy do strojenia i wyboru wariantów, a test do końcowej oceny. Testu nie powinno się używać do codziennego poprawiania modelu.
- **Etykieta**: oczekiwany wynik lub odpowiedź dla danego przykładu. W LLM etykietą może być kolejny token albo pełna odpowiedź asystenta. Model uczy się przewidywać etykietę na podstawie danych wejściowych.
- **Epoka**: jedno pełne przejście przez cały zbiór treningowy. Model może zobaczyć ten sam dataset wiele razy w kolejnych epokach. Zbyt wiele epok zwiększa ryzyko przeuczenia.
- **Krok i batch**: batch to grupa przykładów przetwarzana razem, a krok to jedna aktualizacja parametrów modelu. Jeden krok zwykle odpowiada jednemu batchowi. Większy batch daje stabilniejszy gradient, ale zużywa więcej pamięci.
- **Gradient**: informacja o tym, w którą stronę i jak mocno zmienić parametry, aby zmniejszyć loss. Liczy się go podczas przejścia wstecznego. Optymalizator używa gradientu do aktualizacji wag modelu.
- **Loss**: liczba opisująca, jak bardzo przewidywania modelu różnią się od oczekiwań. Trening polega na zmniejszaniu loss. Niska wartość loss nie gwarantuje dobrego zachowania w praktyce.
- **Learning rate**: rozmiar kroku, jaki optymalizator wykonuje przy aktualizacji parametrów. Zbyt duży powoduje niestabilność, zbyt mały sprawia, że trening jest bardzo wolny. Często dobiera się go eksperymentalnie.
- **Overfitting**: model bardzo dobrze radzi sobie na danych treningowych, ale słabo na nowych. Zaczyna pamiętać przykłady zamiast uczyć się ogólnych wzorców. Pomagają walidacja, regularyzacja i więcej różnorodnych danych.
- **Underfitting**: model jest zbyt prosty albo trening jest niewystarczający. Słabo radzi sobie zarówno na danych treningowych, jak i nowych. Warto wtedy zwiększyć model, wydłużyć trening lub poprawić dane.
- **Baseline**: prosty punkt odniesienia dla wyników, np. model domyślny, reguła albo wcześniejszy wariant. Bez baseline trudno ocenić, czy nowy trening rzeczywiście coś poprawił.

## 2. Model i trening

- **Model bazowy**: gotowy model przed dodatkowym treningiem na konkretnym zadaniu. Zwykle powstał w wyniku dużego pretrainingu. Fine-tuning i adaptery najczęściej zaczynają od modelu bazowego.
- **Parametry modelu**: wagi i inne liczby, których model uczy się podczas treningu. To one przechowują wiedzę i zdolności modelu. Liczbę parametrów podaje się często w miliardach.
- **Tokenizer**: narzędzie dzielące tekst na tokeny i zamieniające je na identyfikatory liczbowe. Model widzi tokeny, a nie surowe znaki. Tokenizer musi pasować do modelu, bo inaczej tokeny będą miały inne znaczenie.
- **Fine-tuning**: dodatkowy trening gotowego modelu na mniejszym, wyspecjalizowanym zbiorze danych. Ma dopasować model do zadania, stylu lub formatu odpowiedzi. Zwykle jest tańszy niż pretraining od zera.
- **Pretraining**: wstępny, duży trening modelu na ogromnych ilościach tekstu, zwykle w klastrach GPU i kosztem milionów dolarów. Pojedynczy użytkownik praktycznie nigdy nie trenuje modelu od zera, tylko startuje od modelu bazowego.
- **Seed i determinizm**: wartość startowa generatora liczb pseudolosowych. Ten sam seed i te same dane dają ten sam przebieg treningu, co ułatwia powtórzenie biegu i szukanie błędów. Paczka zapisuje pełne stany RNG w checkpointach, aby wznowienie było zgodne z biegiem ciągłym.

## 3. Efektywność

- **LoRA**: metoda trenowania małych bloków wag (tzw. adapterów) zamiast całego modelu. Trenuje się ułamek parametrów, a resztę wag pozostawia zamrożoną. Wynik jest lżejszy do zapisania i łatwiejszy do wymiany.
- **QLoRA**: LoRA na modelu skwantyzowanym do 4 bitów. Pozwala trenować duże modele na małych kartach (nawet 8 GB VRAM), płacąc niewielkim spadkiem jakości. Wymaga GPU obsługującego bibliotekę bitsandbytes (nie działa na CPU ani na Apple MPS).
- **PEFT**: rodzina metod efektywnego dostrojenia parametrów (Parameter-Efficient Fine-Tuning), do której należy LoRA. Wspólna idea: zmieniać jak najmniej parametrów, żeby oszczędzić pamięć i czas.
- **Adapter**: mały dodatkowy moduł wag wyuczony podczas treningu. Bazowe wagi modelu pozostają niezmienione, więc jeden model bazowy może mieć wiele wymiennej adapterów do różnych zadań.
- **Kwantyzacja**: zapisanie wag w mniejszej precyzji (np. 4 lub 8 bitów zamiast 16), żeby zmieściły się w mniejszej pamięci. Zmniejsza też szybkość inferencji na słabym sprzęcie, ale może pogorszyć jakość.
- **fp32/fp16/bf16**: formaty liczb zmiennoprzecinkowych używane przez model. fp32 to pełna precyzja i podwójne zużycie pamięci; fp16 oszczędza pamięć, ale bywa niestabilny; bf16 łączy oszczędność z odpornością na przepełnienia i wymaga nowszych kart (NVIDIA Ampere i nowsze).
- **Mixed precision**: trening, w którym część obliczeń idzie w połowie precyzji (fp16/bf16), a kluczowe w pełnej. Standardowe podejście na GPU z bf16: szybsze i oszczędniejsze przy minimalnej utracie jakości.
- **Gradient accumulation**: dzielenie dużego batcha na kilka mniejszych kroków, które sumują gradient przed aktualizacją. Pozwala symulować duży batch na małej ilości pamięci, kosztem dłuższego czasu.
- **Gradient checkpointing**: rezygnacja z przechowywania części wyników pośrednich i liczenie ich ponownie w razie potrzeby. Wymienia czas na pamięć; najczęstszy ratunek przy OOM.
- **VRAM**: pamięć karty graficznej, w której mieszczą się wagi modelu, gradienty, stany optymalizatora i dane batcha. To VRAM, nie RAM, jest zwykle wąskim gardłem treningu.
- **OOM (Out-Of-Memory)**: błąd wyczerpania VRAM. Paczka ma ustaloną kolejność reakcji: mniejszy batch, akumulacja gradientów, checkpointing, krótszy kontekst, mniejsza ranga LoRA. Po każdej zmianie konfiguracji wznowienie wymaga nowego katalogu biegu (fingerprint chroni przed cichym miksowaniem konfigów).

## 4. Strojenie zachowania

- **SFT (Supervised Fine-Tuning)**: trening na parach wejście-wyjście, np. instrukcja i oczekiwana odpowiedź. Podstawa nauczenia modelu reagowania w pożądany sposób; to zwykle pierwszy trening po promptingu.
- **Format czatu**: struktura przykładów jako listy wiadomości z rolami (system, user, assistant). Frameworki konwertują takie listy do tokenów wg wzorca modelu; źle dopasowany szablon potrafi zepsuć cały trening.
- **DPO (Direct Preference Optimization)**: trening bezpośrednio na parach preferencji (lepsza i gorsza odpowiedź) bez osobnego modelu nagrody. Prostszy i tańszy niż klasyczny RLHF.
- **Pary preferencji**: przykłady zawierające to samo pytanie i dwie odpowiedzi oznaczone jako chosen (wybrana) i rejected (odrzucona). Źródłem bywa ranking ludzki albo model. Kwalitas tych par decyduje o skuteczności DPO.
- **Reward model**: model wyuczony do oceniania odpowiedzi punktacją. Używany w klasycznym RLHF jako "krytyk", który nagradza lepsze odpowiedzi. Jego błędy przenoszą się na trenowany model (reward hacking).
- **RLHF**: strojenie modelu metodą uczenia ze wzmocnieniem na sygnał ludzkiej preferencji, zwykle przez reward model i algorytm PPO. Skuteczne, ale wymagające: dwa dodatkowe modele i duża niestabilność.
- **GRPO**: wariant RL bez osobnego modelu wartości; grupa odpowiedzi na to samo pytanie porównywana jest między sobą. Popularne w treningu modeli rozumujących (np. matematyka).
- **Destylacja**: trening małego modelu (uczeń) do naśladowania dużego (nauczyciel). Sposób na przeniesienie części jakości dużego modelu do lekkiego, tańszego w użyciu.

## 5. Ewaluacja i eksport

- **Metryka**: liczba opisująca jakość modelu na zadaniu, np. F1, AUC, dokładność top-1. Powinna pochodzić z domeny zadania i być liczona na oddzielnym zbiorze testowym względem baseline.
- **Benchmark**: publiczny, standaryzowany zbiór testów porównujących modele (np. zestawy zadań z rozumienia tekstu). Pozwala porównać się z innymi, ale nie zastępuje ewaluacji na własnych danych.
- **Sędzia LLM (LLM-as-a-judge)**: ocenianie odpowiedzi modelu przez inny, mocniejszy model według rubryki. Szybkie i skalowalne, ale podatne na własne błędy i uprzedzenia; wyniki traktuj jako przybliżenie.
- **Win-rate**: odsetek przypadków, w których odpowiedź nowego modelu wygrywa porównanie (ludzkie lub sędziowskie) z odpowiedzią modelu bazowego. Naturalna miara sukcesu strojenia preferencji.
- **Perplexity**: miara, jak bardzo model jest "zaskoczony" tekstem; im niższa, tym lepiej model przewiduje tokeny. Dobrze mierzy dopasowanie do stylu korpusu, ale nie mówi, czy odpowiedzi są użyteczne ani poprawne.
- **Safetensors**: nowoczesny, bezpieczny format pliku wag (bez wykonywania kodu przy wczytywaniu). Standard zapisu modeli i adapterów w tej paczce.
- **GGUF**: format pliku modelu dla narzędzi inferencji lokalnej (np. llama.cpp/LM Studio). Umożliwia uruchomienie skwantyzowanego modelu na zwykłym laptopie bez Pythona.
- **Merge adaptera**: scalenie wag adaptera (np. LoRA) z bazowymi wagami modelu do jednego pliku. Po merge model działa samodzielnie, bez osobnego ładowania adaptera.

## 6. Sprzęt i chmura

- **CPU vs GPU**: procesor ogólnego przeznaczenia vs układ o tysiącach rdzeni wykonujących te same operacje równolegle. Trening i inferencja sieci neuronowych opierają się na mnożeniu macierzy, więc na GPU idą o rzędy wielkości szybciej.
- **CUDA**: platforma obliczeń równoległych NVIDIA; de facto standard treningu. Wersja sterownika, wersja torch i wersja CUDA muszą do siebie pasować, inaczej instalacja się rozjedzie.
- **ROCm**: odpowiednik CUDA dla kart AMD. Wspierany przez główne frameworki (Axolotl, Unsloth), ale ścieżka jest mniej testowana niż NVIDIA; wymagany smoke test przed długim biegiem.
- **Apple MPS i MLX**: backendy treningu na układach Apple Silicon (M1-M4). MPS działa z torch (fp32/fp16, bez bitsandbytes 4-bit), MLX to natywny framework Apple wykorzystywany m.in. przez Unsloth.
- **Pamięć współdzielona**: w Apple Silicon i niektórych laptopach VRAM nie jest osobna, tylko współdzieli RAM z systemem. Realny budżet treningowy to ułamek RAM (orientacyjnie 0.75), bo system też potrzebuje pamięci.
- **Instancja chmurowa**: wynajęta maszyna z GPU rozliczana godzinowo (RunPod, Lambda itp.). Pamiętaj: instancja działa i kosztuje także wtedy, gdy trening się zawiesi albo sesja z agentem padnie. Paczka wymaga zgody, twardego limitu kosztu i zatrzymania maszyny po zakończeniu.
- **Stawka godzinowa GPU**: koszt wynajmu karty za godzinę, od kilkunastu centów (starsze karty) do kilku dolarów (H100). Planer szacuje czas biegów, a rzeczywisty koszt liczy z realnego tempa po biegu kalibracyjnym; szacunki przed startem są przybliżone (±50%).

## Czym NIE jest

- **Komplet `mltk e2e` nie czyni modelu "wytrenowanym produkcyjnie"**: to edukacyjny mini-silnik na CPU, który uczy procedury (bramki, checkpointy, wznowienie, eksport). Prawdziwy fine-tuning LLM uruchamia się frameworkiem (Axolotl/Unsloth/TRL/LLaMA-Factory) na GPU wg szablonów z `configs/`.
- **Adapter to nie pełny model**: plik adaptera LoRA jest bezużyteczny bez bazowych wag. Do samodzielnej dystrybucji zrób merge (albo eksport do GGUF) i sprawdź świeże wczytanie.
- **Perplexity nie mierzy użyteczności**: niska wartość oznacza tylko dobre przewidywanie tokenów. O sukcesie decyduje metryka zadaniowa i win-rate względem baseline, nie loss na walidacji.
