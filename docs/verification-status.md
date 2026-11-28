# Status weryfikacji komponentów

Ten dokument jawnie rozdziela elementy przetestowane na żywo na maszynie CPU bez GPU od elementów, których nie można było zweryfikować bez docelowego sprzętu GPU, systemu macOS lub płatnych kont chmurowych.

## Tabela weryfikacji

| Obszar / Komponent | Status | Zakres weryfikacji i uwagi |
|---|---|---|
| `mltk doctor` (diagnoza środowiska) | Przetestowane (CPU + testy jednostkowe) | Przetestowane na żywo na Linux CPU; ścieżki NVIDIA CUDA, AMD ROCm, Apple Silicon MPS oraz braki dysku/pakietów pokryte testami jednostkowymi z wstrzykiwanymi profilami. |
| `catalog/methods.yaml` i `mltk select` | Przetestowane | Zweryfikowane testami automatycznymi: wszystkie 13 rodzin metod (96 kart, w tym rodzina narzędziowa `frameworks`), karty ze statusem oraz scenariusze decyzyjne (w tym `nie trenuj`, `najpierw popraw dane`, `za mało sprzętu`, brak zgody na koszt). |
| Karty frameworków i technik dodatkowych (Unsloth, Axolotl, TRL, LLaMA-Factory, `peft`, MLX, lm-eval, serwowanie, sędzia LLM; techniki: LongLoRA, VeRA, warianty LoRA, NEFTune, QAT, RLVR, etykietowanie przez duży model, stabilność, optymalizatory) | **Tylko opis** | Karty opisowe oparte na publicznej dokumentacji i paperach; bez szablonów config i testów lokalnych. |
| Nowe gałęzie decyzyjne selektora (R05C preferencje < 8 GB, R06B klasyfikacja tekstu enkoder+PEFT, R06M Apple MPS) i pole `accelerator` | Przetestowane | Reguły pokryte testami jednostkowymi oraz gotowymi zapytaniami w `examples/` (mapa scenariuszy w `examples/README.md`). Rzeczywiste zachowanie na fizycznym Macu MPS wymaga smoke testu na miejscu. |
| `mltk dataset-eval` (bramka jakości danych) | Przetestowane | Zweryfikowane testami na celowo wprowadzonych błędach schematu, dokładnych i bliskich duplikatach, wyciekach między podziałami (także po zmianie wielkości liter/spacji), niezbalansowaniu klas i wzorcach PII. |
| `mltk plan` (planer konfiguracji i OOM fallback) | Przetestowane | Zweryfikowane na profilach sprzętu (CPU, 8 GB, 24 GB, 80 GB), 3 profilach jakości, rekalibracji z realnego `sec/step`, kolejności reakcji na OOM i bramce kosztowej chmury. |
| `mltk train`, `mltk resume-test`, `scripts/train_ctl.sh` | Przetestowane (CPU) | Zweryfikowane: baseline przed krokiem 1, smoke test, atomowe checkpointy (retencja 3), `SIGTERM` -> kod `75`, znacznik `DONE`, blokada cichego startu od zera (`ResumeError`) i parytet wag między biegiem ciągłym a przerwanym. Po poprawkach panelu: wersja kodu trenera w checkpoincie i fingerprint (`TRAINER_CODE_VERSION`), stany RNG CUDA w checkpoincie, ignorowanie drugiego sygnału w trakcie zapisu oraz sprzątanie osieroconych plików tymczasowych (ścieżki GPU pokryte testami jednostkowymi, nie żywym biegiem na karcie). |
| `mltk export` i przykład `mltk e2e` (`configs/llm/cpu_tiny_lora_e2e.yaml`) | Przetestowane (CPU) | Przetestowane na żywo end-to-end na małym modelu edukacyjnym na CPU wraz ze świeżym wczytaniem i próbną inferencją. |
| Hook prywatności (`hooks/privacy-guard.py`) i `scripts/secret_scan.py` | Przetestowane | Zweryfikowane testami blokowania `private_data/` (dla `Read` i `Bash`), przepuszczania zwykłych plików oraz wykrywania wstrzykniętych wzorców kluczy. |
| Struktura pluginu (11 skilli, 9 person, manifest, `claude plugin validate .`) | Przetestowane | Zweryfikowane przez `pytest tests/test_plugin_structure.py` oraz `claude plugin validate .`. |
| Materiały dydaktyczne (`docs/glossary.md`, `examples/` z 11 scenariuszami) | Przetestowane (testy struktury) | Wszystkie przykładowe zapytania JSON przechodzą walidację schematu `SelectionRequest` i są objęte testami braku śladów prywatnych; treść merytoryczna zweryfikowana review, bez żywego uruchomienia każdego scenariusza na docelowym sprzęcie. |
| Trening LLM na GPU NVIDIA (CUDA, Ampere+, `bf16`, Flash Attention, Axolotl, Unsloth) | **Nieprzetestowane lokalnie** | Szablony w `configs/llm/` oparte na zweryfikowanej dokumentacji i przypiętych wersjach pakietów; wymagają smoke testu i `mltk resume-test` na docelowej karcie NVIDIA. |
| Trening LLM na GPU AMD (ROCm: Axolotl, Unsloth) | **Nieprzetestowane lokalnie** | Wspierane przez dokumentację Axolotl i Unsloth, lecz nieuruchamiane na fizycznej karcie AMD. Wymagany smoke test przed pełnym treningiem. |
| Trening LLM na Apple Silicon / Mac (MPS: LoRA fp32/fp16, bez QLoRA 4-bit; MLX przez Unsloth) | **Nieprzetestowane lokalnie** | Sonda `mltk doctor` (MPS, pamięć współdzielona ~0.75 RAM) i gałąź decyzyjna R06M selektora są przetestowane testami jednostkowymi; sam trening na docelowym Macu wymaga smoke testu, `mltk resume-test` i weryfikacji pamięci zunifikowanej. |
| Moduł obrazów (`configs/vision/`, PyTorch, `timm`, `MONAI`) | **Nieprzetestowane** | W pierwszym wydaniu dostępne są karty metod i szablony startowe oznaczone jako `szablon nieprzetestowany`. |
| Moduł tabel i sygnałów (`configs/tabular_signals/`) | **Nieprzetestowane** | W pierwszym wydaniu dostępne są karty metod i lekkie szablony startowe oznaczone jako `szablon nieprzetestowany`. |
| Zdalne MCP (Hugging Face OAuth, W&B MCP, RunPod MCP) oraz eksport GGUF | **Nieprzetestowane lokalnie** | Adresy i wymagania zweryfikowane w dokumentacji dostawców (`docs/mcp-setup.md`), ale nieuruchamiane na żywo z prywatnymi kontami ani płatnymi podami. |

## Jak korzystać z elementów nieprzetestowanych

Dla każdej pozycji oznaczonej jako **Nieprzetestowane** lub **Nieprzetestowane lokalnie** zachowaj pełną ostrożność:

1. Zacznij od `mltk doctor` na docelowej maszynie.
2. Uruchom krótki smoke test na kilku krokach przed długim biegiem.
3. Wykonaj test „przerwij i wznów” na docelowym środowisku.
4. W przypadku chmury pilnuj zgody, limitu kosztu i zatrzymania instancji (`docs/cost-and-cloud-gpu.md`).
