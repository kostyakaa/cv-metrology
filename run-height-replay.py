"""Пересчёт карт высот из архивных сканов без подключения оборудования."""

import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import subprocess
import sys
import tomllib
from zipfile import BadZipFile

import numpy as np

from scripts.height_replay import single_archive
from scripts.height_replay.fuse_repeats import same_grid
from z.part_mask import object_mask
from z.stereo import MATCH_METRICS


REPO = Path(__file__).resolve().parent
DEFAULT_CONFIG = REPO / "height-replay.toml"
PART_EXPORT = REPO / "scripts" / "height_replay" / "export_part.py"
DATUM_FIELDS = ("normal", "distance", "ref_position", "table_reference")
SWEEP_FIELDS = {
    "match_metric": "--match-metric", "below_mm": "--below", "max_height_mm": "--max-height",
    "cell_mm": "--cell-mm", "min_map_views": "--min-map-views", "references": "--references",
}
SWEEP_PROFILE_FIELDS = set(SWEEP_FIELDS) - {"references"}
OPTIONAL_SETTINGS = {"run": {"scan"}, "sweep": set(SWEEP_FIELDS) | {"area_mm", "detail_region", "datum_from", "floor_cutoff_mm"}}
MATCHING_FIELDS = {"peak_margin", "texture_ratio", "min_score", "min_texture"}
REQUIRED_SETTINGS = {
    "run": {"scans_dir", "output_root", "all", "allow_base_only", "preview", "experimental_relaxed", "recovery"},
    "sweep": {"area_margin_mm", "supplemental_references", "relaxed_supplemental_references"},
    "archive_defaults": SWEEP_PROFILE_FIELDS,
    "validated_sweep": SWEEP_PROFILE_FIELDS,
    "matching": MATCHING_FIELDS,
    "relaxed_matching": MATCHING_FIELDS,
    "preview": {"max_z_jump_mm", "knn_k"},
}


def run(script, *args):
    print(f"\n--- {script.name} ---", flush=True)
    subprocess.run([sys.executable, "-u", str(script), *map(str, args)], cwd=REPO, check=True)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def load_settings(custom):
    settings = {section: {} for section in REQUIRED_SETTINGS}
    files = (DEFAULT_CONFIG,) if custom is None else (DEFAULT_CONFIG, custom.resolve())
    path_fields = {("run", "scans_dir"), ("run", "output_root"), ("sweep", "datum_from")}
    for path in files:
        with path.open("rb") as stream:
            loaded = tomllib.load(stream)
        for section, values in loaded.items():
            if section not in REQUIRED_SETTINGS or not isinstance(values, dict):
                raise ValueError(f"{path.name}: неизвестный раздел [{section}]")
            unknown = values.keys() - REQUIRED_SETTINGS[section] - OPTIONAL_SETTINGS.get(section, set())
            if unknown:
                raise ValueError(f"{path.name}: неизвестная настройка [{section}] {', '.join(sorted(unknown))}")
            for key, value in values.items():
                if (section, key) in path_fields:
                    if not isinstance(value, str) or not value.strip():
                        raise ValueError(f"{path.name}: [{section}] {key} должен быть путём в кавычках")
                    value = (path.parent / value).resolve()
                settings[section][key] = value
    for section, required in REQUIRED_SETTINGS.items():
        missing = required - settings[section].keys()
        if missing:
            raise ValueError(f"В настройках нет [{section}] {', '.join(sorted(missing))}")
    return settings


def finite_number(number, low, high=math.inf):
    return type(number) in (float, int) and math.isfinite(number) and low <= number <= high


def validate_sweep(sweep):
    if sweep["match_metric"] not in MATCH_METRICS:
        raise ValueError(f"[sweep] match_metric должен быть одним из: {', '.join(MATCH_METRICS)}")
    for key in ("below_mm", "area_margin_mm", "max_height_mm", "cell_mm"):
        positive = key in {"max_height_mm", "cell_mm"}
        if not finite_number(sweep[key], 0) or (positive and sweep[key] == 0):
            operator = ">" if positive else "≥"
            raise ValueError(f"[sweep] {key} должен быть конечным числом {operator} 0")
    for key, lower in (("min_map_views", 1), ("supplemental_references", 0), ("relaxed_supplemental_references", 0),
                       ("references", 2)):
        if key in sweep and (type(sweep[key]) is not int or sweep[key] < lower):
            raise ValueError(f"[sweep] {key} должен быть целым числом ≥ {lower}")
    for key, size in (("area_mm", 2), ("detail_region", 4)):
        value = sweep.get(key)
        if value is not None and (not isinstance(value, (list, tuple)) or len(value) != size
                                  or not all(finite_number(x, -math.inf) for x in value)
                                  or min(value[-2:]) <= 0):
            raise ValueError(f"[sweep] {key} должен содержать {size} чисел и положительные размеры")
    cutoff = sweep.get("floor_cutoff_mm")
    if cutoff is not None and not finite_number(cutoff, 0):
        raise ValueError("--floor-cutoff must be finite and nonnegative")


def validate_settings(settings):
    run_options, sweep, preview = (settings[name] for name in ("run", "sweep", "preview"))
    if any(type(run_options[key]) is not bool for key in ("all", "preview", "allow_base_only", "experimental_relaxed")):
        raise ValueError("Логические настройки [run] должны быть true или false")
    if "scan" in run_options and (not isinstance(run_options["scan"], str) or not run_options["scan"].strip()):
        raise ValueError('[run] scan должен быть именем или путём в кавычках')
    if run_options["recovery"] not in ("auto", "on", "off"):
        raise ValueError('recovery должен быть "auto", "on" или "off"')
    for source in ("archive_defaults", "validated_sweep"):
        validate_sweep(settings[source] | sweep)
    for section in ("matching", "relaxed_matching"):
        for key, low, high in (("peak_margin", 0, 2), ("texture_ratio", 0, 1),
                               ("min_score", -1, 1), ("min_texture", 0, math.inf)):
            if not finite_number(settings[section][key], low, high):
                raise ValueError(f"[{section}] Недопустимое значение {key}")
    if not finite_number(preview["max_z_jump_mm"], 0) or type(preview["knn_k"]) is not int or preview["knn_k"] == 1 or preview["knn_k"] < 0:
        raise ValueError("[preview] Задайте неотрицательный max_z_jump_mm и knn_k (0 или ≥ 2)")


def options_to_args(options):
    return tuple(arg for key, value in options.items() for arg in ("--" + key.replace("_", "-"), value))


def scan_sweep(scan, settings, validated, relaxed):
    if validated or relaxed:
        return settings["validated_sweep"] | settings["sweep"], "validated" if validated else "experimental"
    metadata = json.loads((scan / "scan.json").read_text(encoding="utf-8-sig"))
    archived = metadata.get("height_settings") or {}
    inherited = {}
    for key, flag in SWEEP_FIELDS.items():
        field = flag.removeprefix("--").replace("-", "_")
        if archived.get(field) is not None:
            inherited[key] = archived[field]
    return settings["archive_defaults"] | inherited | settings["sweep"], "archive" if inherited else "archive-defaults"


def compare_to_saved_map(scan, result, *, part_only=False, cutoff=None):
    """Use the saved area only as a coverage benchmark for the fresh calculation."""
    saved = scan / "area"
    if not (saved / "area.npz").is_file() or not (result / "area.npz").is_file():
        return None
    comparison = {"source": str(saved / "area.npz"), "status": "unavailable"}
    try:
        with (np.load(saved / "area.npz", allow_pickle=False) as old,
              np.load(result / "area.npz", allow_pickle=False) as new):
            if not same_grid(old, new):
                return dict(comparison, reason="Новая и сохранённая карты используют разные сетки XY")
            before = old["confirmed"] & np.isfinite(old["height_mm"])
            if part_only:
                meta = json.loads((saved / "area.json").read_text(encoding="utf-8-sig"))
                before, _, _ = object_mask(old["height_mm"], before, old["xy_origin"], float(old["cell_mm"]),
                                           meta, cutoff)
            after = new["confirmed"] & np.isfinite(new["height_mm"])
            return dict(comparison, status="compared", before=int(before.sum()), after=int(after.sum()),
                        common=int((before & after).sum()), added=int((after & ~before).sum()),
                        lost=int((before & ~after).sum()))
    except (OSError, ValueError, KeyError, BadZipFile) as error:
        return dict(comparison, reason=str(error))


def run_archive(scan, output, settings):
    run_options = settings["run"]
    allow_base = run_options["allow_base_only"]
    relaxed = run_options["experimental_relaxed"]
    validated = single_archive.matches(scan)
    sweep, sweep_source = scan_sweep(scan, settings, validated, relaxed)
    validate_sweep(sweep)
    datum_path = sweep.get("datum_from")
    cutoff = sweep.get("floor_cutoff_mm")
    detail_region = sweep.get("detail_region")
    supplemental = sweep["relaxed_supplemental_references" if relaxed else "supplemental_references"]
    thresholds = settings["relaxed_matching" if relaxed else "matching"]
    recovery = not relaxed and (run_options["recovery"] == "on" or (
        run_options["recovery"] == "auto" and datum_path is None and cutoff is None
        and detail_region is None and validated))
    if recovery and detail_region is None and validated and sweep.get("area_mm") is None:
        detail_region = single_archive.DETAIL_REGION
    output.mkdir(parents=True, exist_ok=False)
    print(f"\nСкан: {scan}\nРезультаты: {output}", flush=True)
    print(f"Поиск Z: {-sweep['below_mm']:g}…{sweep['max_height_mm']:g} мм, "
          f"метрика {sweep['match_metric']}, минимум ракурсов {sweep['min_map_views']}", flush=True)
    if relaxed:
        print("WARNING: Experimental relaxed matching can accept false heights.", file=sys.stderr, flush=True)

    base = output / "base"
    datum_args = ("--datum-from", datum_path) if datum_path is not None else ("--floor-zero",)
    fallback_args = ("--allow-floor-fallback",) if allow_base else ()
    detail_args = ("--detail-region", *detail_region) if detail_region is not None else ()
    area_args = ("--area-mm", *sweep["area_mm"], "--area-margin", sweep["area_margin_mm"]) if "area_mm" in sweep else ()
    sweep_args = tuple(arg for key, flag in SWEEP_FIELDS.items() if key in sweep for arg in (flag, sweep[key]))
    run(REPO / "z" / "area_height.py", scan, *datum_args, *fallback_args, *sweep_args, *area_args,
        "--fusion", "robust", "--supplemental-references", supplemental, *detail_args,
        *options_to_args(thresholds), "--out", base)
    base_report = base / "area.json"
    base_stats = json.loads(base_report.read_text(encoding="utf-8"))
    applied_datum = {field: base_stats[field] for field in DATUM_FIELDS}
    write_json(output / "base-datum.json", applied_datum)
    floor_error = base_stats.get("floor_zero_error")
    replay = dict(mode="experimental-relaxed" if relaxed else "standard", matching_thresholds=thresholds,
                  requested_supplemental_references=supplemental,
                  datum=dict(source="explicit" if datum_path is not None else "archive" if floor_error else "floor-zero",
                             **applied_datum), supplemental_references=base_stats.get("supplemental_references", []),
                  supplemental_confirmed=base_stats.get("supplemental_confirmed", 0),
                  sweep={key: sweep[key] for key in SWEEP_FIELDS if key in sweep}, sweep_source=sweep_source)
    if "detail" in base_stats:
        replay["detail"] = base_stats["detail"]
    base_stats["replay"] = replay
    base_comparison = compare_to_saved_map(scan, base)
    if base_comparison is not None:
        base_stats["saved_map_comparison"] = base_comparison
    write_json(base_report, base_stats)
    if not base_stats["confirmed"]:
        print("No confirmed height cells at the selected matching thresholds.", flush=True)

    recovery = recovery and "floor_zero" in base_stats
    part = output / ("part-before-recovery" if recovery else "part-only")
    part.mkdir()
    cutoff_args = (cutoff,) if cutoff is not None else ()
    export_args = ("--skip-unavailable",) if allow_base else ()
    run(PART_EXPORT, base, part, *cutoff_args, *export_args)
    part_report = part / "area.json"
    stats = json.loads(part_report.read_text(encoding="utf-8"))
    status = stats.get("status", "complete")
    if status == "base-only":
        stats.update(replay=replay, base=str(base), confirmed=base_stats["confirmed"])
        write_json(part_report, stats)
        print(f"Базовая карта: {base}\nПричина: {stats['reason']}", flush=True)
        return dict(status=status, result=str(base), confirmed=base_stats["confirmed"], reason=stats["reason"])

    if recovery and stats["confirmed_in_part"]:
        try:
            part = single_archive.reconstruct(scan, output, part, run, thresholds, supplemental, sweep=sweep)
        except single_archive.InsufficientControls as error:
            if not allow_base:
                raise
            stats["recovery_skipped"] = str(error)
        else:
            part_report = part / "area.json"
            stats = json.loads(part_report.read_text(encoding="utf-8"))
    stats["replay"] = replay
    comparison = compare_to_saved_map(scan, part, part_only=True, cutoff=cutoff)
    if comparison is not None:
        stats["saved_map_comparison"] = comparison
        if comparison["status"] == "compared":
            print(f"Покрытие карты детали: {comparison['before']} → {comparison['after']} "
                  f"(+{comparison['added']} новых, {comparison['lost']} прежних ячеек не подтверждены)", flush=True)
    write_json(part_report, stats)
    if stats["confirmed_in_part"] and run_options["preview"]:
        preview = settings["preview"]
        run(REPO / "z" / "plot_3d_npz.py", part / "area.npz", "--mode", "confirmed",
            "--max-z-jump", preview["max_z_jump_mm"], "--knn-k", preview["knn_k"], "--out", part / "height_3d.png")
    elif not stats["confirmed_in_part"]:
        status = "empty"
        print("No confirmed part points. The exported map is empty.")
    print(f"\nResult: {part}", flush=True)
    return dict(status=status, result=str(part), confirmed=stats["confirmed_in_part"])


def find_scans(folder):
    return sorted(path.resolve() for path in folder.iterdir() if (path / "scan.json").is_file())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", help="Имя или путь скана можно передать без --scan")
    pick = parser.add_mutually_exclusive_group()
    pick.add_argument("--scan", help="Имя или путь одного архива")
    pick.add_argument("--all", action="store_true", help="Пересчитать все архивы из scans_dir")
    parser.add_argument("--scans-dir", type=Path, help="Папка архивов")
    parser.add_argument("--config", type=Path, help="Свой TOML с переопределениями height-replay.toml")
    parser.add_argument("--list", action="store_true", help="Показать доступные сканы")
    parser.add_argument("--dry-run", action="store_true", help="Показать выбранные сканы и папку, без расчёта")
    parser.add_argument("--out", type=Path, help="Новая папка результата или пакетного прогона")
    parser.add_argument("--no-preview", action="store_true", help="Пропустить создание PNG")
    parser.add_argument("--require-part", action="store_true", help="Считать ошибкой отсутствие надёжной маски детали")
    parser.add_argument("--floor-cutoff", type=float, help="Ручной порог над полом в мм")
    parser.add_argument("--datum-from", type=Path, help="Явная опорная плоскость JSON для одного скана")
    parser.add_argument("--experimental-relaxed", action="store_true", help="Режим со старыми ослабленными порогами")
    parser.add_argument("--baseline-only", action="store_true", help="Пропустить дополнительные проходы")
    parser.add_argument("--supplemental-references", type=int, help="Количество дополнительных опорных кадров")
    parser.add_argument("--area-mm", type=float, nargs=2, metavar=("WIDTH", "HEIGHT"), help="Область детали, мм")
    parser.add_argument("--detail-region", type=float, nargs=4, metavar=("DX", "DY", "WIDTH", "HEIGHT"),
                        help="Область для второго, более узкого окна стереосопоставления")
    args = parser.parse_args(argv)
    if args.archive and (args.scan or args.all):
        parser.error("Передайте один архив или --all")
    try:
        settings = load_settings(args.config)
        run_options, sweep = settings["run"], settings["sweep"]
        relaxed = args.experimental_relaxed or run_options["experimental_relaxed"]
        run_options["experimental_relaxed"] = relaxed
        if args.no_preview:
            run_options["preview"] = False
        if args.require_part:
            run_options["allow_base_only"] = False
        if args.baseline_only or (args.supplemental_references is not None and run_options["recovery"] == "auto"):
            run_options["recovery"] = "off"
        for key, value in (("floor_cutoff_mm", args.floor_cutoff), ("datum_from", args.datum_from), ("area_mm", args.area_mm),
                           ("detail_region", args.detail_region),
                           ("relaxed_supplemental_references" if relaxed else "supplemental_references", args.supplemental_references)):
            if value is not None:
                sweep[key] = value.resolve() if isinstance(value, Path) else value
        validate_settings(settings)
    except (OSError, ValueError, TypeError) as error:
        parser.error(str(error))
    if relaxed and (sweep.get("detail_region") is not None or run_options["recovery"] == "on"):
        parser.error("Дополнительные проходы и --detail-region требуют штатных порогов")

    scans_dir = args.scans_dir.resolve() if args.scans_dir else run_options["scans_dir"]
    cli_scan = args.scan or args.archive
    batch = args.all or (not cli_scan and run_options["all"])
    if args.list or batch or not (cli_scan or run_options.get("scan")):
        archives = find_scans(scans_dir)
        if args.list:
            print("\n".join(str(scan) for scan in archives) or f"В {scans_dir} нет архивов")
            return 0
        if not archives:
            parser.error(f"В {scans_dir} нет архивов со scan.json")
        scans = archives if batch else archives[-1:]
    else:
        selected = Path(cli_scan or run_options["scan"])
        if not selected.is_absolute() and not (selected / "scan.json").is_file():
            selected = scans_dir / selected
        scans = [selected.resolve()]
    for scan in scans:
        if not (scan / "scan.json").is_file():
            parser.error(f"В {scan} нет scan.json")
    if batch and sweep.get("datum_from") is not None:
        parser.error("Явную плоскость --datum-from задают для одного скана")
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output = (args.out or run_options["output_root"] / f"{'batch' if batch else scans[0].name}-{stamp}").resolve()
    if any(output.is_relative_to(scan) for scan in scans):
        parser.error("Выберите папку результата вне каталогов исходных сканов")
    if output.exists():
        parser.error(f"Папка результата уже существует: {output}")
    if args.dry_run:
        for scan in scans:
            print(f"{scan} -> {output / scan.name if batch else output}")
        return 0
    if not batch:
        run_archive(scans[0], output, settings)
        return 0

    output.mkdir(parents=True, exist_ok=False)
    results = []
    for index, scan in enumerate(scans, 1):
        print(f"[{index}/{len(scans)}] {scan.name}", flush=True)
        try:
            result = run_archive(scan, output / scan.name, settings)
        except (OSError, ValueError, subprocess.CalledProcessError) as error:
            print(f"Ошибка {scan.name}: {error}", file=sys.stderr, flush=True)
            result = dict(status="failed", reason=str(error))
        results.append(dict(scan=str(scan), **result))
        write_json(output / "batch-summary.json", results)
    failed = sum(result["status"] == "failed" for result in results)
    print(f"Готово: {len(results) - failed}/{len(scans)}. Отчёт: {output / 'batch-summary.json'}", flush=True)
    return int(failed > 0)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except subprocess.CalledProcessError as error:
        print(f"Replay stopped at {Path(error.cmd[2]).name} (exit code {error.returncode}).", file=sys.stderr)
        raise SystemExit(error.returncode)
    except (ValueError, OSError) as error:
        print(f"Replay stopped: {error}", file=sys.stderr)
        raise SystemExit(1)
