---
name: model-selector
description: Dobiera konkretny model bazowy pod wybraną metodę, język, licencję komercyjną, długość kontekstu i dostępny VRAM, z zachowaniem ostrożności przy modelach wymagających akceptacji licencji.
---

# Dobór modelu bazowego (`model-selector`)

Ten skill zawęża rekomendowaną metodę do konkretnej rodziny i rozmiaru modelu bazowego, który zmieści się w sprzęcie i wymogach licencyjnych.

## Warunki wejścia

- Pozytywna decyzja treningowa z `method-selector` (`train`) oraz raport sprzętowy z `hardware-doctor`.
- Znane ograniczenia: język danych, wymagana długość kontekstu, użytek komercyjny vs badawczy, docelowe miejsce uruchomienia modelu.

## Warunki wyjścia

- Wybrany model bazowy (nazwa, rozmiar w miliardach parametrów, licencja, wymagany VRAM dla wybranej metody) oraz 1-2 modele zapasowe (mniejszy i większy).
- Zapisana lista założeń wejściowych gotowa dla `config-planner`.

## Procedura

1. Zweryfikuj budżet pamięci z `hardware-doctor` i orientacyjne progi dla LLM:
   - CPU (edukacyjny E2E): minimalny model testowy z `mltk e2e` lub bardzo małe modele do kilkuset milionów parametrów.
   - 8-12 GB VRAM: modele 1B-4B (QLoRA 4-bit, Unsloth lub TRL/PEFT).
   - 16-24 GB VRAM: modele 3B-8B (QLoRA 4-bit, opcjonalnie LoRA bf16 dla mniejszych modeli).
   - 48-80 GB VRAM: modele 7B-32B (QLoRA/LoRA) lub mniejsze modele z pełnym fine-tuningiem.
2. Sprawdź jakość obsługi docelowego języka (np. języka polskiego) oraz typ modelu:
   - do SFT z gotowym formatem czatu wybieraj warianty instrukcyjne lub bazowe zgodnie z celem zadania i metodą z `catalog/methods.yaml`,
   - dla zadań klasyfikacji, embeddingów, rerankingu, obrazów (`timm`/`MONAI`) lub tabel (`LightGBM`/`XGBoost`/`CatBoost`) dobierz odpowiednią klasę modelu zamiast domyślnie używać dużego LLM.
3. Zweryfikuj licencję modelu (Apache-2.0, MIT, licencje z ograniczeniami komercyjnymi lub wymogiem akceptacji warunków na Hugging Face). Jeśli model wymaga `HF_TOKEN`, wskaż konfigurację przez `.env` z `.env.example` i `docs/mcp-setup.md`.
4. Jeśli dostępny jest serwer MCP Hugging Face, możesz wyszukać aktualne karty modeli bez przesyłania żadnych danych użytkownika.
5. Zawsze wskaż mniejszą i szybszą alternatywę na wypadek przekroczenia czasu lub VRAM w `config-planner`.
