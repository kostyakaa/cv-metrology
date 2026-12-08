"""Reconcile per-pair results from several archive replays before counting independent cameras."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np

from network_height import consensus
from pair_geometry import Capture
from pair_height import foreground_occlusions


def reconcile(previous, next_result, tolerance=.35):
    """Keep one estimate per physical pair. Set aside conflicting method estimates."""
    z,sigma,xy,conflict = previous
    proposal,error,position = next_result
    valid = np.isfinite(proposal) & np.isfinite(error)
    both = valid & np.isfinite(z)
    conflict |= both & (np.abs(z-proposal)>tolerance)
    better = valid & (~np.isfinite(z) | (error<sigma)) & ~conflict
    z[better] = proposal[better]
    sigma[better] = error[better]
    xy[better] = position[better]
    z[conflict] = np.nan


def triangulations(record):
    if "sigma" in record:
        return record["height"], record["sigma"], record["native_xy"]
    method = record["verification_method"]
    sigma = record["sensitivity"]*np.where(method==2,.35,np.maximum(.2,record["reprojection_px"]))
    return record["height"],sigma,record["native_xy"]


def pool(cap, paths):
    estimates={}
    files=[cap.scan/"scan.json", *[cap.scan/f"frame_{i:02}.png" for i in range(len(cap.images))]]
    raw_hashes={file.name:sha256(file.read_bytes()).hexdigest() for file in files}
    for path in paths:
        meta = json.loads((path/"area.json").read_text(encoding="utf-8"))
        if meta["source_sha256"] != raw_hashes:
            raise ValueError(f"Pair archive belongs to a different capture: {path}")
        with np.load(path/"area.npz",allow_pickle=False) as data:
            if not (np.allclose(data["xy_origin"],cap.home+cap.origin)
                    and np.isclose(data["cell_mm"],cap.pitch)
                    and data["height_mm"].shape==cap.shape
                    and np.allclose(meta["normal"],cap.n) and np.isclose(meta["distance"],cap.d)):
                raise ValueError(f"Incompatible pair grid or datum: {path}")
            blocked = data["blocked_pairs"]
        for i,pair in enumerate(meta["pairs"]):
            key=tuple(sorted(pair))
            if key not in estimates:
                flat=np.full(cap.shape,np.nan,np.float32)
                estimates[key]=(flat,flat.copy(),np.full((*cap.shape,2),np.nan,np.float32),np.zeros(cap.shape,bool))
            with np.load(path/f"pair_{i:02}.npz",allow_pickle=False) as record:
                z,sigma,xy=triangulations(record)
                reconcile(estimates[key],(np.where(blocked[i],np.nan,z),sigma,xy))
    return estimates


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("scan",type=Path)
    p.add_argument("--datum-from",type=Path,required=True)
    p.add_argument("--maps",type=Path,nargs="+",required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--area-mm",type=float,nargs=2,required=True)
    p.add_argument("--area-margin",type=float,default=7)
    p.add_argument("--cell-mm",type=float,default=.5)
    args=p.parse_args(argv)
    start=time.monotonic()
    cap=Capture(args.scan,args.datum_from,args.area_mm,args.area_margin,args.cell_mm)
    estimates=pool(cap,args.maps)
    pairs=list(estimates)
    z,sigma,xy,conflicts=(np.stack(v) for v in zip(*estimates.values()))
    distance=np.linalg.norm(cap.positions[:,None]-cap.positions[None],axis=-1)
    step=np.median(np.where(distance>1e-6,distance,np.inf).min(axis=1))
    ij=np.rint((cap.positions-cap.positions.min(axis=0))/step).astype(int)
    ends=np.asarray(pairs)
    partitions=(*ij.T,ij.sum(axis=1))
    heights=[]; confirmations=[]; support_counts=[]; scatters=[]
    args.out.mkdir(parents=True,exist_ok=False)
    for index,color in enumerate(partitions):
        used=np.flatnonzero((color[ends[:,0]]-color[ends[:,1]])%2)
        if not len(used):
            continue
        compatible=[pairs[k] for k in used]
        observations=z[used]
        error=sigma[used]
        h,support,span,votes,discarded,confirmed=consensus(observations,error,compatible)
        blocked=foreground_occlusions(cap,h,confirmed,observations,compatible,.35,xy[used],support)
        h,support,span,votes,discarded,confirmed=consensus(np.where(blocked,np.nan,observations),error,compatible)
        heights.append(h)
        confirmations.append(confirmed)
        support_counts.append(support.sum(axis=0))
        scatters.append(span)
        np.savez_compressed(args.out/f"partition-{index}.npz",height_mm=h,confirmed=confirmed,
                            votes=votes,support=support,spread_mm=span,view_pairs=compatible,blocked_pairs=blocked)
        print("Partition",index,"pairs",len(used),"confirmed",int(confirmed.sum()),flush=True)
    candidates=np.stack(heights)
    accepted=np.stack(confirmations)
    strength=np.stack(support_counts)
    scatter=np.stack(scatters)
    score=np.where(accepted,strength-np.nan_to_num(scatter,nan=1.),-1)
    best=np.argmax(score,axis=0)[None]
    height=np.take_along_axis(candidates,best,axis=0)[0]
    contradiction=(accepted&(np.abs(candidates-height)>.35)).any(axis=0)
    confirmed=accepted.any(axis=0)&~contradiction
    np.savez_compressed(args.out/"area.npz",height_mm=height,confirmed=confirmed,conflict=contradiction,
                        votes=strength.max(axis=0),spread_mm=np.take_along_axis(scatter,best,axis=0)[0],
                        xy_origin=cap.home+cap.origin,cell_mm=cap.pitch,archive_pair_candidates_mm=z,
                        archive_pair_sigma_mm=sigma,archive_pair_xy_offset_mm=xy,
                        pair_conflict=conflicts,view_pairs=pairs,camera_positions_mm=cap.positions)
    report=dict(engine="pooled-reciprocal-pairs",scan=str(cap.scan),normal=cap.n.tolist(),distance=cap.d,
                ref_position=cap.home.tolist(),table_reference=cap.datum["table_reference"],area_mm=args.area_mm,
                area_margin=args.area_margin,cell_mm=cap.pitch,agreement_mm=.35,confirmed=int(confirmed.sum()),
                conflicting=int(contradiction.sum()),pair_disagreements=int(conflicts.sum()),
                pairs=len(pairs),scan_sha256=sha256((cap.scan/"scan.json").read_bytes()).hexdigest(),
                sources=[str(path) for path in args.maps],seconds=time.monotonic()-start)
    (args.out/"area.json").write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False),flush=True)


if __name__=="__main__":
    main()
