---
name: cloud-gpu-budget
description: Kontroluje wynajem płatnych GPU w chmurze. Egzekwuje obowiązkową jawną zgodę użytkownika, twardy limit kosztu przed startem oraz zatrzymywanie instancji po zakończeniu lub pauzie.
---

# Budżet i wynajem GPU w chmurze (`cloud-gpu-budget`)

Ten skill chroni użytkownika przed niekontrolowanymi rachunkami za chmurę. Żadna płatna instancja nie może zostać uruchomiona automatycznie bez dwóch warunków: jawnej zgody i twardego limitu kosztu.

## Warunki wejścia

- Diagnoza `hardware-doctor` lub plan z `config-planner` wskazujące, że lokalny sprzęt nie wystarcza, a użytkownik rozważa płatne GPU w chmurze.
- Przeczytane zasady z `docs/cost-and-cloud-gpu.md` i opcjonalnie skonfigurowany dostęp do dostawcy (np. RunPod MCP w `docs/mcp-setup.md`).

## Warunki wyjścia

- Udokumentowana zgoda użytkownika oraz ustawiony twardy limit kosztu (`MLTK_CLOUD_BUDGET_LIMIT_USD` > 0).
- Szacunek kosztu z zaznaczeniem niepewności przed kalibracją, plan zatrzymania instancji po biegu oraz checklista czyszczenia zasobów.

## Procedura

1. **Sprawdź, czy chmura jest naprawdę potrzebna**: przed wynajęciem GPU upewnij się, że sprawdziłeś tańsze opcje lokalne (mniejszy model, QLoRA 4-bit, Unsloth, krótszy kontekst lub brak treningu).
2. **Twarda bramka zgody i limitu**:
   - podaj typ karty GPU, stawkę godzinową, szacowany czas i maksymalny koszt całkowity (z buforem na pobieranie wag i ewaluację),
   - poproś użytkownika o **jawną pisemną zgodę** oraz **twardy limit kosztu w USD** (`MLTK_CLOUD_BUDGET_LIMIT_USD`),
   - bez obu tych elementów odmów uruchomienia płatnej instancji i zablokuj dalszy krok (zgodnie z `cloud-cost-controller`).
3. **Prywatność danych w chmurze**: skonsultuj z `privacy-guardian`, czy dane wolno przesłać na zewnętrzny serwer GPU. Jeśli dane są wrażliwe i brak podstawy prawnej lub umowy powierzenia, zatrzymaj wynajem chmury.
4. **Krótka kalibracja przed długim biegiem**:
   - na wynajętej maszynie uruchom najpierw smoke test (kilka kroków) i policz realny koszt z faktycznego `sec/step`,
   - jeśli realny koszt przekracza ustalony limit, natychmiast zatrzymaj instancję i zaproponuj mniejszy zakres zamiast przekraczać budżet.
5. **Obowiązkowe zatrzymanie instancji i checkpointy**:
   - upewnij się, że checkpointy zapisują się na trwałym wolumenie lub są pobierane przed usunięciem poda,
   - natychmiast po pojawieniu się pliku `DONE`, pauzie (kod `75`) albo błędzie zatrzymaj lub usuń instancję GPU, aby uniknąć opłat za bezczynność,
   - potwierdź użytkownikowi status zatrzymania instancji i szacowany zużyty budżet.
