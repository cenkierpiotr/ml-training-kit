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
    from mltk.contracts import write_json_atomic
    from mltk.dataset_eval import build_gate_artifact, evaluate_dataset

    splits: dict[str, Path | str] = {"train": args.train, "test": args.test}
    if args.val:
        splits["val"] = args.val
    report = evaluate_dataset(
        splits=splits,
        required_fields=[f.strip() for f in args.required_fields.split(",") if f.strip()],
        text_field=args.text_field,
        label_field=args.label_field,
        near_dup_threshold=args.near_dup_threshold,
        group_field=args.group_field,
        time_field=args.time_field,
    )
    if args.write_artifact:
        split_policy = "time" if args.time_field else ("group" if args.group_field else "random")
        gate_art = build_gate_artifact(
            report,
            splits=splits,
            modality=args.modality,
            split_policy=split_policy,
        )
        write_json_atomic(Path(args.write_artifact), gate_art.model_dump())

    payload = report.model_dump()
    if args.json:
        _print_json(payload)
    else:
        print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))
    return GATE_EXIT_CODES.get(payload.get("gate", "nie trenować"), 2)


def _cmd_plan(args: argparse.Namespace) -> int:
    from mltk.doctor import HardwareProfile, run_doctor
    from mltk.planner import PlanRequest, build_training_plan

    profile = PROFILE_ALIASES.get(args.profile.strip().lower(), args.profile)
    detected = run_doctor().hardware
    accel = args.accelerator if args.accelerator is not None else detected.accelerator
    vram_gb = args.vram_gb if args.vram_gb is not None else detected.vram_gb
    if args.gpu_count is not None:
        gpu_count = args.gpu_count
    elif accel != "cpu" and detected.gpu_count == 0:
        gpu_count = 1
    else:
        gpu_count = detected.gpu_count
    bf16 = bool(args.bf16) if args.bf16 is not None else (
        detected.bf16_supported if accel != "cpu" else False
    )

    hardware = HardwareProfile(
        os_name=detected.os_name or platform.system(),
        python_version=detected.python_version or platform.python_version(),
        cpu_cores=detected.cpu_cores or (os.cpu_count() or 1),
        ram_gb=args.ram_gb if args.ram_gb is not None else (detected.ram_gb or 16.0),
        free_disk_gb=args.free_disk_gb if args.free_disk_gb is not None else (detected.free_disk_gb or 20.0),
        accelerator=accel,
        gpu_count=gpu_count,
        gpu_name=detected.gpu_name if accel == detected.accelerator else (f"{accel.upper()} GPU" if accel != "cpu" else None),
        vram_gb=vram_gb,
        bf16_supported=bf16,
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


def _cmd_adapters(args: argparse.Namespace) -> int:
    from mltk.adapters import get_default_registry

    registry = get_default_registry()
    items = [a.info() for a in registry.list_adapters()]
    if args.json:
        _print_json(items)
    else:
        for item in items:
            print(f"{item['adapter_id']} | {item['trust_tier']} | {','.join(item['modalities'])} | {item['runtime_env']}")
    return 0


def _cmd_frameworks(args: argparse.Namespace) -> int:
    from mltk.catalog import load_frameworks

    cards = load_frameworks()
    if args.category:
        cards = [c for c in cards if c.category == args.category]
    if args.json:
        _print_json([c.model_dump() for c in cards])
    else:
        for c in cards:
            print(f"{c.id} | {c.category} | {c.trust_tier} | {c.runtime_isolation}")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    from mltk.adapters import RunSpec, get_default_registry
    from mltk.contracts import StopLossPolicy
    from mltk.doctor import run_doctor
    from mltk.supervisor import run_supervised

    try:
        raw_spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
        if "adapter_id" not in raw_spec:
            raw_spec["adapter_id"] = args.adapter
        spec = RunSpec.model_validate(raw_spec)
    except Exception as exc:
        return _fail(f"Nieprawidlowa specyfikacja RunSpec: {exc}")

    registry = get_default_registry()
    try:
        adapter = registry.get(args.adapter)
    except KeyError as exc:
        return _fail(str(exc))

    hw = run_doctor().hardware
    val = adapter.validate(spec, hw)
    if not val.ok:
        if args.json:
            _print_json({"status": "validation_failed", "errors": val.errors, "warnings": val.warnings})
        else:
            for err in val.errors:
                print(err, file=sys.stderr)
        return 2

    run_dir = Path(args.run_dir)
    if not args.resume:
        adapter.materialize(spec, run_dir)

    stop_loss = StopLossPolicy(
        max_wall_seconds=args.max_wall_s if args.max_wall_s is not None else spec.stop_loss.max_wall_seconds,
        max_cost_usd=args.max_cost_usd if args.max_cost_usd is not None else spec.stop_loss.max_cost_usd,
        hourly_rate_usd=spec.stop_loss.hourly_rate_usd,
        max_nan_events=spec.stop_loss.max_nan_events,
    )
    try:
        cmd = adapter.build_command(run_dir, resume=args.resume)
    except NotImplementedError as exc:
        return _fail(str(exc))

    manifest = run_supervised(
        command=cmd,
        run_dir=run_dir,
        adapter_id=adapter.adapter_id,
        method=spec.method,
        modality=spec.modality,
        config_fingerprint=f"{adapter.adapter_id}:{spec.method}:{spec.seed}",
        stop_loss=stop_loss,
        require_dataset_gate=not args.skip_gate,
    )
    payload = manifest.model_dump()
    if args.json:
        _print_json(payload)
    else:
        print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))
    return manifest.exit_code


def _cmd_loop(args: argparse.Namespace) -> int:
    from mltk.loop import run_experiment_loop

    summary = run_experiment_loop(
        target=args.target,
        work_dir=Path(args.work_dir),
        train_file=Path(args.train),
        val_file=Path(args.val),
        budget_iters=args.budget_iters,
        budget_seconds=args.budget_seconds,
        modality=args.modality,
        target_field=args.target_field,
        text_field=args.text_field,
    )
    if args.json:
        _print_json(summary)
    else:
        print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
    return 0


def _cmd_eject(args: argparse.Namespace) -> int:
    from mltk.eject import eject_run_project

    try:
        summary = eject_run_project(Path(args.run_dir), Path(args.out_dir))
    except FileNotFoundError as exc:
        return _fail(str(exc))
    if args.json:
        _print_json(summary)
    else:
        print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
    return 0


def _cmd_matrix(args: argparse.Namespace) -> int:
    from mltk.matrix import build_matrix_rows, render_matrix_html, render_matrix_markdown

    rows = build_matrix_rows(
        modality=args.modality,
        paradigm=args.paradigm,
        tier=args.tier,
    )
    if args.format == "md":
        rendered = render_matrix_markdown(rows)
    elif args.format == "html":
        rendered = render_matrix_html(rows)
    else:
        rendered = json.dumps(rows, ensure_ascii=False, indent=2)

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered, encoding="utf-8")
    else:
        print(rendered)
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
    p.add_argument("--group-field", default=None)
    p.add_argument("--time-field", default=None)
    p.add_argument("--modality", default="text")
    p.add_argument("--write-artifact", default=None)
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
    p.add_argument("--ram-gb", type=float, default=None)
    p.add_argument("--free-disk-gb", type=float, default=None)
    p.add_argument("--vram-gb", type=float, default=None)
    p.add_argument("--accelerator", default=None, choices=["cpu", "cuda", "rocm", "mps"])
    p.add_argument("--gpu-count", type=int, default=None)
    p.add_argument("--bf16", action="store_true", default=None)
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

    p = sub.add_parser("adapters", help="Lista zarejestrowanych adapterow i pakietow domenowych.")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=_cmd_adapters)

    p = sub.add_parser("frameworks", help="Katalog frameworkow OSS i srodowisk runtime.")
    p.add_argument("--category", default=None)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=_cmd_frameworks)

    p = sub.add_parser("run", help="Uruchomienie adaptera pod nadzorem mltk-supervisor.")
    p.add_argument("--adapter", required=True)
    p.add_argument("--spec", required=True)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--skip-gate", action="store_true")
    p.add_argument("--max-wall-s", type=float, default=None)
    p.add_argument("--max-cost-usd", type=float, default=None)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=_cmd_run)

    p = sub.add_parser("loop", help="Autonomiczna petla eksperymentalna (prompt lub wagi).")
    p.add_argument("--target", required=True, choices=["prompt", "weights"])
    p.add_argument("--work-dir", required=True)
    p.add_argument("--train", required=True)
    p.add_argument("--val", required=True)
    p.add_argument("--budget-iters", type=int, default=3)
    p.add_argument("--budget-seconds", type=float, default=60.0)
    p.add_argument("--modality", default=None)
    p.add_argument("--target-field", default="label")
    p.add_argument("--text-field", default="text")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=_cmd_loop)

    p = sub.add_parser("eject", help="Eksportuje czysty projekt bez lock-inu na mltk.")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=_cmd_eject)

    p = sub.add_parser("matrix", help="Generuje macierz metod, paradygmatow i Trust Tiers.")
    p.add_argument("--modality", default=None)
    p.add_argument("--paradigm", default=None)
    p.add_argument("--tier", default=None, choices=["verified_cpu", "verified_gpu", "runnable", "reference"])
    p.add_argument("--format", default="json", choices=["json", "md", "html"])
    p.add_argument("--out", default=None)
    p.set_defaults(func=_cmd_matrix)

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
