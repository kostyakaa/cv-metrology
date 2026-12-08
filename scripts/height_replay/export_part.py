"""Export the raised part from the archived height map."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from z.part_mask import object_mask

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("source", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument("cutoff", nargs="?", type=float, help="Optional minimum height above the floor, in mm")
parser.add_argument("--skip-unavailable", action="store_true", help="Write the reason when the part cannot be isolated")
args = parser.parse_args()
source, output = args.source, args.output
if args.cutoff is not None and (not np.isfinite(args.cutoff) or args.cutoff < 0):
    parser.error("cutoff must be finite and nonnegative")
meta = json.loads((source / "area.json").read_text(encoding="utf-8"))
with np.load(source / "area.npz", allow_pickle=False) as data:
    height = data["height_mm"]
    confirmed = data["confirmed"].copy()
    origin = data["xy_origin"].copy()
    pitch = float(data["cell_mm"])
    saved_ambiguous = data["ambiguous_floor"].astype(bool) if "ambiguous_floor" in data else None

try:
    part, ambiguous, floor = object_mask(height, confirmed, origin, pitch, meta,
                                         args.cutoff, saved_ambiguous)
except ValueError as error:
    if args.skip_unavailable:
        (output / "area.json").write_text(json.dumps({"status": "base-only", "reason": str(error)},
                                                     ensure_ascii=False, indent=2), encoding="utf-8")
        parser.exit(0, f"Не удалось отделить пол: {error}\n")
    parser.exit(1, f"Не удалось отделить пол: {error}\n")
part_height = np.where(part, height, np.nan)
np.savez_compressed(
    output / "area.npz",
    height_mm=part_height,
    confirmed_height_mm=part_height,
    confirmed=part,
    ambiguous_floor=ambiguous,
    xy_origin=origin,
    cell_mm=pitch,
)
stats = {
    "source": str(source / "area.npz"),
    "part_only": True,
    "area_mm": meta["area_mm"],
    "ref_position": meta["ref_position"],
    "table_reference": meta.get("table_reference"),
    "confirmed_in_part": int(part.sum()),
    "removed_cells": int((confirmed & ~part).sum()),
    **floor,
    "ambiguous_floor_cells": int(ambiguous.sum()),
}
(output / "area.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
with np.load(output / "area.npz", allow_pickle=False) as result:
    np.testing.assert_array_equal(np.isfinite(result["height_mm"]), part)
    np.testing.assert_array_equal(result["height_mm"][part], height[part])
print(stats)

