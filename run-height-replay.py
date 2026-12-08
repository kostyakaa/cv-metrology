"""Export a floor-free height map from confirmed points in an archived scan."""
import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import subprocess
import sys

from z.area_consensus import DEFAULT_SUPPLEMENTAL_REFERENCES
from scripts.height_replay import single_archive


REPO = Path(__file__).resolve().parent
PART_EXPORT = REPO / "scripts" / "height_replay" / "export_part.py"
DATUM_FIELDS = ("normal", "distance", "ref_position", "table_reference")


def run(script, *args):
    print(f"\n--- {script.name} ---", flush=True)
    subprocess.run([sys.executable, "-u", str(script), *map(str, args)], cwd=REPO, check=True)


def record_replay(report, stats, replay):
    stats["replay"] = replay
    report.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scan", type=Path, help="Archived scan folder (default: newest in scans/)")
    parser.add_argument("--out", type=Path, help="New output directory (default: timestamped in artifacts/height-replay)")
    parser.add_argument("--floor-cutoff", type=float, help="Optional minimum height above the floor, in mm")
    parser.add_argument("--datum-from", type=Path,
                        help="Base datum or area.json (default: estimate the floor outside the part)")
    parser.add_argument("--experimental-relaxed", action="store_true",
                        help="Use the old relaxed matching thresholds, which can accept false heights")
    parser.add_argument("--baseline-only", action="store_true",
                        help="Skip the additional matching passes for scan_20261207-161800")
    parser.add_argument("--supplemental-references", type=int,
                        help=f"Extra nearby reference frames (default: {DEFAULT_SUPPLEMENTAL_REFERENCES}, "
                             "or 0 with --experimental-relaxed)")
    parser.add_argument("--detail-region", type=float, nargs=4, metavar=("DX", "DY", "WIDTH", "HEIGHT"),
                        help="Use a second 7x7 window in this area, in command mm relative to the reference frame")
    args = parser.parse_args()
    if args.scan is None:
        archives = [
            path for path in (REPO / "scans").glob("scan_*") if (path / "scan.json").is_file()
        ]
        if not archives:
            parser.error("No archived scans found in scans/. Supply --scan with an archive folder.")
        scan = max(archives, key=lambda path: path.name).resolve()
    else:
        scan = args.scan.resolve()
    if not (scan / "scan.json").is_file():
        parser.error(f"scan.json is missing from {scan}")
    if args.floor_cutoff is not None and (not math.isfinite(args.floor_cutoff) or args.floor_cutoff < 0):
        parser.error("--floor-cutoff must be finite and nonnegative")
    supplemental = args.supplemental_references
    if supplemental is None:
        supplemental = 0 if args.experimental_relaxed else DEFAULT_SUPPLEMENTAL_REFERENCES
    if supplemental < 0:
        parser.error("--supplemental-references must be nonnegative")
    if args.detail_region is not None and args.experimental_relaxed:
        parser.error("--detail-region requires the standard matching thresholds")
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output = (args.out or REPO / "artifacts" / "height-replay" / f"{scan.name}-{stamp}").resolve()
    try:
        output.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error(f"Choose a new output directory. Already exists: {output}")

    base = output / "base"
    if args.datum_from is not None:
        datum_args = ("--datum-from", args.datum_from.resolve())
        datum_source = "explicit"
    else:
        datum_args = ("--floor-zero",)
        datum_source = "floor-zero"
    if args.experimental_relaxed:
        mode = "experimental-relaxed"
        thresholds = dict(peak_margin=0, texture_ratio=0, min_score=-1, min_texture=0.5)
        print("WARNING: Experimental relaxed matching can accept false heights.",
              file=sys.stderr, flush=True)
    else:
        mode = "standard"
        thresholds = dict(peak_margin=0.045, texture_ratio=0.045, min_score=0.5, min_texture=2.0)
    replay = dict(mode=mode, matching_thresholds=thresholds, requested_supplemental_references=supplemental)
    recovery = (not (args.baseline_only or args.experimental_relaxed or args.datum_from is not None
                     or args.floor_cutoff is not None or args.supplemental_references is not None
                     or args.detail_region is not None) and single_archive.matches(scan))
    detail_region = single_archive.DETAIL_REGION if recovery else args.detail_region
    detail_args = () if detail_region is None else ("--detail-region", *detail_region)
    run(
        REPO / "z" / "area_height.py", scan, *datum_args,
        "--match-metric", "gradient-census", "--below", 3, "--max-height", 10,
        "--fusion", "robust", "--cell-mm", 0.5, "--min-map-views", 2,
        "--supplemental-references", supplemental, *detail_args,
        "--peak-margin", thresholds["peak_margin"], "--texture-ratio", thresholds["texture_ratio"],
        "--min-score", thresholds["min_score"], "--min-texture", thresholds["min_texture"],
        "--out", base,
    )
    base_report = base / "area.json"
    base_stats = json.loads(base_report.read_text(encoding="utf-8"))
    applied_datum = {field: base_stats[field] for field in DATUM_FIELDS}
    (output / "base-datum.json").write_text(
        json.dumps(applied_datum, indent=2, ensure_ascii=False), encoding="utf-8")
    replay["datum"] = dict(source=datum_source, **applied_datum)
    replay["supplemental_references"] = base_stats.get("supplemental_references", [])
    replay["supplemental_confirmed"] = base_stats.get("supplemental_confirmed", 0)
    if "detail" in base_stats:
        replay["detail"] = base_stats["detail"]
    record_replay(base_report, base_stats, replay)
    if not base_stats["confirmed"]:
        print("No confirmed height cells at the selected matching thresholds.", flush=True)
    part = output / ("part-before-recovery" if recovery else "part-only")
    part.mkdir()
    cutoff_args = () if args.floor_cutoff is None else (args.floor_cutoff,)
    run(PART_EXPORT, base, part, *cutoff_args)
    if recovery:
        part = single_archive.reconstruct(scan, output, part, run, thresholds, supplemental)
    part_report = part / "area.json"
    stats = json.loads(part_report.read_text(encoding="utf-8"))
    record_replay(part_report, stats, replay)
    if stats["confirmed_in_part"]:
        run(
            REPO / "z" / "plot_3d_npz.py", part / "area.npz", "--mode", "confirmed",
            "--max-z-jump", 0.8, "--knn-k", 0,
            "--out", part / "height_3d.png",
        )
    else:
        print("No confirmed part points. The exported map is empty.")
    print(f"\nResult: {part}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        print(f"Replay stopped at {Path(error.cmd[2]).name} (exit code {error.returncode}).", file=sys.stderr)
        raise SystemExit(error.returncode)
    except (ValueError, FileNotFoundError) as error:
        print(f"Replay stopped: {error}", file=sys.stderr)
        raise SystemExit(1)
