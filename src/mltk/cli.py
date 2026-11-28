"""Wspólny interfejs CLI pakietu ml-training-kit.

Każda podkomenda ma flagę ``--json``: wypisuje dokładnie jeden obiekt JSON
na stdout. Bez flagi wypisywany jest czytelny dla człowieka raport po polsku.
Kody wyjścia są jawne: 0 = sukces, 1 = ostrzeżenia, 2 = błąd danych wejściowych
lub bramka „nie trenować”, 75 = trening wstrzymany (SIGTERM).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import sys
from pathlib import Path
from typing import Any

try:
    from pydantic import ValidationError
except ImportError:  # pragma: no cover - pydantic jest wymagany w requirements
    ValidationError = Exception  # type: ignore[assignment,misc]

PROFILE_ALIASES: dict[str, str] = {
    "szybki test": "szybki test",
    "szybki_test": "szybki test",
    "szybki": "szybki test",
    "zbalansowany": "zbalansowany",
    "najlepsza jakość": "najlepsza jakość",
    "najlepsza_jakosc": "najlepsza jakość",
    "jakosc": "najlepsza jakość",
}

GATE_EXIT_CODES: dict[str, int] = {
    "gotowy": 0,
    "z zastrzeżeniami": 1,
    "nie trenować": 2,
}


def _print_json(obj: Any) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=2, default=str))


def _fail(message: str) -> int:
    print(message, file=sys.stderr)
    return 2


def _cmd_doctor(args: argparse.Namespace) -> int:
    from mltk.doctor import format_doctor_report, run_doctor

    report = run_doctor()
    if args.json:
        payload: dict[str, Any] = {
            "hardware": report.hardware.to_dict(),
            "packages": report.packages,
            "status": report.status,
            "missing": report.missing,
            "recommendations": report.recommendations,
        }
        _print_json(payload)
    else:
        print(format_doctor_report(report))
    return 0 if report.status != "fail" else 1


def _cmd_catalog(args: argparse.Namespace) -> int:
    from mltk.catalog import load_catalog

    cards = load_catalog()
    if args.family:
        cards = [c for c in cards if c.family == args.family]
    if args.count:
        print(len(cards))
        return 0
    if args.json:
        _print_json([c.model_dump() for c in cards])
        return 0
    for card in cards:
        print(f"{card.id} | {card.family} | {card.status}")
    return 0


def _cmd_select(args: argparse.Namespace) -> int:
    from mltk.selector import SelectionRequest, select_training

    try:
        raw = json.loads(Path(args.request_json).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return _fail(f"Nie można odczytać pliku żądania: {exc}")
    fields = SelectionRequest.model_fields
    filtered = {k: v for k, v in raw.items() if k in fields}
    try:
        request = SelectionRequest(**filtered)
    except ValidationError as exc:
        return _fail(f"Nieprawidłowe żądanie: {exc}")
    result = select_training(request)
    if args.json:
        _print_json(result.model_dump())
    else:
        print(json.dumps(result.model_dump(), ensure_ascii=False, indent=2, default=str))
    return 0


def _cmd_dataset_eval(args: argparse.Namespace) -> int:
    from mltk.dataset_eval import evaluate_dataset

    splits: dict[str, Path | str] = {"train": args.train, "test": args.test}
    if args.val:
        splits["val"] = args.val
    report = evaluate_dataset(
        splits=splits,
        required_fields=[f.strip() for f in args.required_fields.split(",") if f.strip()],
        text_field=args.text_field,
        label_field=args.label_field,
        near_dup_threshold=args.near_dup_threshold,
    )
    payload = report.model_dump()
    if args.json:
        _print_json(payload)
    else:
        print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))
    return GATE_EXIT_CODES.get(payload.get("gate", "nie trenować"), 2)


def _cmd_plan(args: argparse.Namespace) -> int:
    from mltk.doctor import HardwareProfile
    from mltk.planner import PlanRequest, build_training_plan

    profile = PROFILE_ALIASES.get(args.profile.strip().lower(), args.profile)
    hardware = HardwareProfile(
        os_name=platform.system(),
        python_version=platform.python_version(),
        cpu_cores=os.cpu_count() or 1,
        ram_gb=args.ram_gb,
        free_disk_gb=args.free_disk_gb,
        accelerator="cpu",
        gpu_count=0,
        gpu_name=None,
        vram_gb=args.vram_gb,
        bf16_supported=False,
    )
    try:
        request = PlanRequest(
            hardware=hardware,
            profile=profile,
            model_params_b=args.model_params_b,
            method=args.method,
            dataset_rows=args.dataset_rows,
            avg_tokens=args.avg_tokens,
            time_budget_hours=args.time_budget_hours,
            cost_budget_usd=args.cost_budget_usd,
            budget_consent=args.budget_consent,
        )
    except ValidationError as exc:
        return _fail(f"Nieprawidłowe parametry planu: {exc}")
    plan = build_training_plan(request)
    payload = plan.model_dump()
    # Fallback tylko gdyby planer nie ustawił pól; listy pochodzą z planera, by uniknąć rozjazdu.
    if not payload.get("uncertainty_note"):
        payload["uncertainty_note"] = (
            "Szacunki VRAM i czasu są przybliżone (±50%); po biegu kalibracyjnym przelicz."
        )
    if not payload.get("oom_fallback_order"):
        from mltk.planner import OOM_FALLBACK_ORDER

        payload["oom_fallback_order"] = list(OOM_FALLBACK_ORDER)
    if args.json:
        _print_json(payload)
    else:
        print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    import mltk.trainer as trainer

    return trainer.main(args.rest)


def _cmd_resume_test(args: argparse.Namespace) -> int:
    from mltk.examples.run_e2e_tiny import run_e2e_example

    summary = run_e2e_example(Path(args.work_dir))
    parity = summary.get("resume_parity", {})
    payload = {
        "parity_ok": bool(parity.get("passed", False)),
        "paused_exit_code": parity.get("pause_exit_code"),
        "max_abs_diff": parity.get("max_weight_diff"),
        "summary": summary,
    }
    if args.json:
        _print_json(payload)
    else:
        status = "SPASOWANY" if payload["parity_ok"] else "NIEZGODNY"
        print(f"Test wznowienia: {status}")
        print(f"Kod pauzy: {payload['paused_exit_code']}")
        print(f"Maksymalna różnica wag: {payload['max_abs_diff']}")
    return 0 if payload["parity_ok"] else 1


def _cmd_export(args: argparse.Namespace) -> int:
    from mltk.exporter import export_and_verify

    payload = export_and_verify(
        run_dir=args.run_dir,
        export_dir=args.export_dir,
        sample_prompt=args.sample_prompt,
    )
    if args.json:
        _print_json(payload)
    else:
        print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))
    return 0


def _cmd_secret_scan(args: argparse.Namespace) -> int:
    script = Path(__file__).resolve().parents[2] / "scripts" / "secret_scan.py"
    if not script.exists():
        return _fail(f"Brak skryptu skanera: {script}")
    spec = importlib.util.spec_from_file_location("mltk_secret_scan", script)
    if spec is None or spec.loader is None:  # pragma: no cover
        return _fail("Nie można załadować skanera sekretów.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    findings = module.scan_directory(Path(args.root))
    payload = {"findings": findings}
    if args.json:
        _print_json(payload)
    else:
        print(f"Sekrety: {len(findings)} trafień")
        for finding in findings:
            print(json.dumps(finding, ensure_ascii=False))
    return 0 if not findings else 1


def _cmd_e2e(args: argparse.Namespace) -> int:
    from mltk.examples.run_e2e_tiny import run_e2e_example

    payload = run_e2e_example(Path(args.work_dir))
    if args.json:
        _print_json(payload)
    else:
        print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mltk",
        description=(
            "Narzędzia paczki ml-training-kit: diagnoza sprzętu, dobór metody, "
            "ocena datasetu, planowanie konfiguracji, trening i eksport."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("doctor", help="Diagnoza sprzętu i środowiska Python.")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=_cmd_doctor)

    p = sub.add_parser("catalog", help="Katalog metod treningu.")
    p.add_argument("--count", action="store_true")
    p.add_argument("--family", default=None)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=_cmd_catalog)

    p = sub.add_parser("select", help="Dobór strategii treningu z reguł.")
    p.add_argument("--request-json", required=True)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=_cmd_select)

    p = sub.add_parser("dataset-eval", help="Ocena datasetu i decyzja bramki.")
    p.add_argument("--train", required=True)
    p.add_argument("--test", required=True)
    p.add_argument("--val", default=None)
    p.add_argument("--required-fields", default="text,label")
    p.add_argument("--text-field", default="text")
    p.add_argument("--label-field", default=None)
    p.add_argument("--near-dup-threshold", type=float, default=0.85)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=_cmd_dataset_eval)

    p = sub.add_parser("plan", help="Plan konfiguracji treningu.")
    p.add_argument("--profile", required=True)
    p.add_argument("--model-params-b", type=float, required=True)
    p.add_argument("--method", required=True)
    p.add_argument("--dataset-rows", type=int, required=True)
    p.add_argument("--avg-tokens", type=int, required=True)
    p.add_argument("--time-budget-hours", type=float, required=True)
    p.add_argument("--cost-budget-usd", type=float, default=0.0)
    p.add_argument("--budget-consent", action="store_true")
    p.add_argument("--ram-gb", type=float, default=16.0)
    p.add_argument("--free-disk-gb", type=float, default=20.0)
    p.add_argument("--vram-gb", type=float, default=0.0)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=_cmd_plan)

    p = sub.add_parser(
        "train", help="Pełny trening (argumenty jak w mltk.trainer)."
    )
    p.add_argument("rest", nargs=argparse.REMAINDER)
    p.set_defaults(func=_cmd_train)

    p = sub.add_parser("resume-test", help="Test przerwij-i-wznów vs bieg ciągły.")
    p.add_argument("--work-dir", required=True)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=_cmd_resume_test)

    p = sub.add_parser("export", help="Scala adapter i eksportuje model.")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--export-dir", required=True)
    p.add_argument("--sample-prompt", default="Pytanie: Czym jest LoRA?\nOdpowiedź:")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=_cmd_export)

    p = sub.add_parser("secret-scan", help="Skan repo pod kątem sekretów.")
    p.add_argument("root", nargs="?", default=".")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=_cmd_secret_scan)

    p = sub.add_parser("e2e", help="Pełny przykład end-to-end na CPU.")
    p.add_argument("--work-dir", default="runs/e2e_tiny_demo")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=_cmd_e2e)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except KeyboardInterrupt:
        print("Przerwano przez użytkownika.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
