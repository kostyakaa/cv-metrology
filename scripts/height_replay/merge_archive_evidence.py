"""Extend an archive map with verified stereo measurements from registered captures."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from scripts.height_replay.fuse_repeats import floor_height, grid_xy, load, part_region


def project_grid(target, source, source_floor, target_floor, rotation=None, offset=None):
    """Assign each measured source cell to a target XY cell, retaining its original height."""
    dx, dy = grid_xy(source)
    rows, cols = np.nonzero(source["confirmed"] & np.isfinite(source["height_mm"]))
    xy = np.column_stack((dx[cols], dy[rows]))
    if rotation is not None:
        xy = xy@rotation.T + offset
    lattice = (xy-target["xy_origin"])/float(target["cell_mm"])
    x,y = np.rint(lattice).astype(int).T
    h,w = target["height_mm"].shape
    valid = (x>=0)&(x<w)&(y>=0)&(y<h)
    y,x,rows,cols = y[valid],x[valid],rows[valid],cols[valid]
    measured = source["height_mm"][rows,cols]-source_floor[rows,cols]+target_floor[y,x]
    distance = np.linalg.norm(lattice[valid]-np.column_stack((x,y)),axis=1)
    cell = y*w+x
    rank = np.lexsort((distance,cell))
    first = rank[np.r_[True,np.diff(cell[rank])!=0]] if rank.size else rank
    heights = np.full((h,w),np.nan,np.float32)
    heights[y[first],x[first]] = measured[first]
    return heights


def calibrate_height(target, source_height, roi, tolerance):
    """Estimate a constant Z datum correction and verify it on separate common measurements."""
    overlap = target["confirmed"] & roi & np.isfinite(source_height)
    y,x = np.nonzero(overlap)
    delta = target["height_mm"][overlap] - source_height[overlap]
    validation = ((x + 3*y) % 4) == 0
    if len(delta) < 100 or validation.sum() < 20:
        raise ValueError("Too few common confirmed heights to validate the archive registration")
    bias = float(np.median(delta[~validation]))
    error = np.abs(delta[validation]-bias)
    if np.median(error) > tolerance/2 or np.mean(error<=tolerance) < .65:
        raise ValueError("Registered archive disagrees with the target on held-out confirmed heights")
    return bias, dict(common=len(delta), validation=int(validation.sum()), datum_correction_mm=bias,
                      median_abs_mm=float(np.median(error)), p90_abs_mm=float(np.percentile(error,90)),
                      within_tolerance=float(np.mean(error<=tolerance)))


def choose(values, capture_ids, verified, wide, tolerance, independent_direct=None):
    """Score alternative height groups by distinct raw captures, then by verified stereo."""
    candidates = np.flatnonzero(np.isfinite(values))
    indices = candidates[np.argsort(values[candidates],kind="stable")]
    if not indices.size:
        return None, False
    if independent_direct is None:
        independent_direct = np.zeros_like(verified)
    observed = wide[np.isfinite(wide)]
    sorted_z = values[indices]
    ends = np.searchsorted(sorted_z, sorted_z+tolerance, side="right")
    accepted = []
    for k,end in enumerate(ends):
        members = indices[k:end]
        z = values[members]
        has_native = verified[members].any()
        n_captures = np.unique(capture_ids[members]).size
        estimate = np.median(z)
        known_agree = np.abs(observed-estimate)<=tolerance
        if n_captures >= 2 and (has_native or independent_direct[members].any()):
            rank = 3
        elif (has_native and len(members) >= 2 and len(members) == len(candidates)
              and (not known_agree.size or known_agree.any())):
            rank = 2
        elif (has_native and len(members) == len(candidates) and known_agree.size
              and known_agree.any() and known_agree.all()):
            rank = 1
        elif (independent_direct[members].any() and len(members) == len(candidates)
              and known_agree.all()):
            rank = 1
        else:
            continue
        preferred = members[verified[members]]
        if not len(preferred):
            preferred = members[independent_direct[members]]
        selected = preferred[np.argmin(np.abs(values[preferred]-estimate))]
        accepted.append(((rank,n_captures), selected, members, estimate))
    if not accepted:
        return None, np.ptp(sorted_z)>tolerance
    rank = max(branch[0] for branch in accepted)
    best = [branch for branch in accepted if branch[0]==rank]
    if np.ptp([branch[3] for branch in best]) > tolerance/2:
        return None, True
    _,selected,members,_ = max(best,key=lambda branch:len(branch[2]))
    return (selected,members,rank[0]), False


def fuse(target, stack, capture_ids, verified, wide, roi, tolerance, direct=None):
    height = target["height_mm"].copy()
    confirmed = target["confirmed"].copy()
    review = target.get("review_required", np.zeros_like(confirmed))
    candidate_cells = roi & ~confirmed & ~review & np.isfinite(stack).any(axis=0)
    source = np.full(confirmed.shape,-1,np.int16)
    capture_support = np.zeros(confirmed.shape,np.uint8)
    basis = np.zeros(confirmed.shape,np.uint8)
    conflict = np.zeros_like(confirmed)
    for y,x in zip(*np.nonzero(candidate_cells)):
        independent = direct[:,y,x] if direct is not None else None
        selected,conflict[y,x] = choose(stack[:,y,x], capture_ids, verified, wide[:,y,x], tolerance, independent)
        if selected is None:
            continue
        key,members,rank = selected
        height[y,x] = stack[key,y,x]
        confirmed[y,x] = True
        source[y,x] = key
        capture_support[y,x] = len(np.unique(capture_ids[members]))
        basis[y,x] = rank
    return height,confirmed,source,capture_support,basis,conflict


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args(argv)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8-sig"))
    target,meta = load(Path(manifest["target"]))
    base,_ = load(Path(manifest["wide"]))
    roi = part_region(target,meta)
    target_floor = floor_height(target,meta)
    tolerance = float(meta["agreement_mm"])
    heights,ids,native,reports,direct = [],[],[],[],[]
    alignments = {}
    for item in manifest["maps"]:
        data,info = load(Path(item["path"]))
        rotation = offset = None
        if item.get("registration"):
            reg = json.loads(Path(item["registration"]).read_text(encoding="utf-8"))
            rotation = np.asarray(reg["rotation"])
            offset = np.asarray(reg["translation_mm"])
            if reg["heldout_median_mm"] > .2:
                raise ValueError("Registration median exceeds 0.2 mm")
            source_floor = np.zeros(data["height_mm"].shape)
        else:
            if item.get("floor_from"):
                _, reference = load(Path(item["floor_from"]))
            else:
                reference = info if "floor_zero" in info else meta
            source_floor = floor_height(data, reference)
        candidate = project_grid(target,data,source_floor,target_floor,rotation,offset)
        strong = np.zeros_like(roi)
        if rotation is not None and item.get("allow_direct_archive"):
            if item["verified_pairs"]:
                strong = np.isfinite(candidate)
            else:
                supported = ((data["agreeing_views"]>=3)
                             & np.isin(data["confirmation_method"],(1,2,4)))
                strong_grid = dict(data, confirmed=data["confirmed"]&supported)
                strong_height = project_grid(target,strong_grid,source_floor,target_floor,rotation,offset)
                strong = np.isclose(candidate,strong_height,rtol=0,atol=1e-6)
        if rotation is not None:
            name = item["capture"]
            if name not in alignments:
                alignments[name] = calibrate_height(target,candidate,roi,tolerance)
            candidate += alignments[name][0]
        candidate[~roi | (candidate-target_floor<=.12)] = np.nan
        heights.append(candidate)
        direct.append(strong & np.isfinite(candidate))
        ids.append(item["capture"])
        native.append(item["verified_pairs"])
        common = np.isfinite(candidate) & target["confirmed"]
        error = np.abs(candidate[common]-target["height_mm"][common])
        reports.append(dict(**item, measured=int(np.isfinite(candidate).sum()),
                            holes=int((np.isfinite(candidate)&~target["confirmed"]).sum()),
                            common=int(common.sum()), common_median_abs_mm=float(np.median(error)) if error.size else None))
    stack = np.stack(heights)
    height,confirmed,source,captures,basis,conflict = fuse(
        target,stack,np.asarray(ids),np.asarray(native),base["layer_height_mm"],roi,tolerance,np.stack(direct))
    added = confirmed & ~target["confirmed"]
    unresolved = roi & ~confirmed & (target["conflict"] | conflict)
    evidence = np.isfinite(stack).any(axis=0) & roi
    diagnostic_key = np.argmax(np.isfinite(stack),axis=0)[None]
    diagnostic = np.take_along_axis(stack,diagnostic_key,axis=0)[0]
    new_proposal = evidence & ~confirmed & ~np.isfinite(height)
    height[new_proposal] = diagnostic[new_proposal]
    arrays = dict(target)
    arrays.update(height_mm=height,confirmed=confirmed,confirmed_height_mm=np.where(confirmed,height,np.nan),
                  conflict=unresolved,archive_candidates_mm=stack,recovery_source=source,recovery_captures=captures,
                  recovery_basis=basis)
    votes = np.maximum(target["votes"],evidence)
    arrays["votes"] = np.where(unresolved,np.maximum(votes,2),votes)
    args.out.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(args.out/"area.npz",**arrays)
    x,y = grid_xy(target)
    cx,cy = meta["ref_position"]
    center = ((x-cx>=-4.5)&(x-cx<5.5))[None,:]&((y-cy>=-3.75)&(y-cy<5.25))[:,None]
    report = dict(meta,confirmed=int(confirmed.sum()),confirmed_in_part=int(confirmed.sum()),
                  conflicting=int((((arrays["votes"]>=2)&~confirmed)&roi).sum()),
                  recovery=dict(added=int(added.sum()),center_before=int((center&target["confirmed"]).sum()),
                                center_after=int((center&confirmed).sum()),center_cells=int(center.sum()),
                                independent_captures=int((captures>=2).sum()),
                                evidence_in_remaining_gaps=int((evidence&~confirmed).sum()),sources=reports,
                                alignment={name:report for name,(_,report) in alignments.items()}))
    (args.out/"area.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    with (args.out/"recovery.csv").open("w",encoding="utf-8",newline="") as file:
        writer=csv.writer(file)
        writer.writerow(["x_mm","y_mm","confirmed","source","archive_count","basis",*[item["path"] for item in reports]])
        for row,col in zip(*np.nonzero(added|unresolved|new_proposal)):
            writer.writerow([x[col],y[row],bool(confirmed[row,col]),source[row,col],captures[row,col],basis[row,col],
                             *stack[:,row,col]])
    print(json.dumps(report["recovery"],ensure_ascii=False))


if __name__ == "__main__":
    main()
