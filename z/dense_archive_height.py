"""Reconstruct archived height cells from reciprocal full-disparity epipolar matches."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

import cv2
import numpy as np

from epipolar_height import epipolar_pair
from network_height import bipartition, consensus
from pair_geometry import Capture
from pair_height import foreground_occlusions, verify_pair


def directional_pairs(positions, axis):
    """Include side and diagonal neighbours while keeping a bipartite camera graph."""
    i, j = np.triu_indices(len(positions), 1)
    delta = np.abs(positions[i] - positions[j])
    length = np.linalg.norm(delta, axis=1)
    step = length[length > 1e-6].min()
    keep = (np.abs(delta[:, axis] / step - 1) < .15) & (delta[:, 1 - axis] / step < 1.15)
    pairs = list(zip(i[keep].tolist(), j[keep].tolist()))
    bipartition(pairs)
    return pairs


def select_rays(cap, samples, below, above, tolerance=.35, min_rays=3):
    """Choose a real central ray from a unique majority depth group in each cell."""
    rays = np.full((*cap.shape, samples.shape[1]), np.nan, np.float32)
    competing = np.zeros(cap.shape, dtype=bool)
    indices = np.rint((samples[:, :2] - cap.origin) / cap.pitch).astype(int)
    x, y = indices.T
    valid = (x >= 0) & (y >= 0) & (x < cap.shape[1]) & (y < cap.shape[0])
    valid &= (samples[:, 2] >= -below) & (samples[:, 2] <= above)
    cell = y[valid] * cap.shape[1] + x[valid]
    points = samples[valid]
    order = np.lexsort((points[:, 2], cell))
    cell, points = cell[order], points[order]
    cuts = np.r_[0, np.flatnonzero(np.diff(cell)) + 1, len(cell)]
    for start, stop in zip(cuts[:-1], cuts[1:]):
        if stop - start < min_rays:
            continue
        rays_in_cell = points[start:stop]
        z = rays_in_cell[:, 2]
        end = np.searchsorted(z, z + tolerance, side="right")
        count = end - np.arange(len(z))
        width = count.max()
        yy, xx = divmod(int(cell[start]), cap.shape[1])
        winners = np.flatnonzero(count == width)
        middle = z[winners + (width - 1) // 2]
        if width < min_rays or 2 * width <= len(z) or np.ptp(middle) > tolerance / 2:
            competing[yy, xx] = True
            continue
        k = winners[np.argmin(z[end[winners] - 1] - z[winners])]
        cluster = rays_in_cell[k:end[k]]
        xy_distance = np.linalg.norm(cluster[:, :2] - cap.xy[yy, xx], axis=1)
        center = np.median(cluster[:, 2])
        # Compare actual pixels in the dominant cluster. No interpolation between depth groups.
        score = xy_distance + np.abs(cluster[:, 2] - center)
        pick = np.lexsort((-cluster[:, 4], score))[0]
        rays[yy, xx] = cluster[pick]
    return rays, competing


def distributed_rays(cap, samples, below, above, limit):
    """Keep candidate pixels from distinct parts of a cell for independent native checks."""
    relative=(samples[:,:2]-cap.origin)/cap.pitch
    ij=np.rint(relative).astype(int)
    valid=(ij>=0).all(axis=1)&(ij[:,0]<cap.shape[1])&(ij[:,1]<cap.shape[0])
    valid&=(samples[:,2]>=-below)&(samples[:,2]<=above)
    points,ij,relative=samples[valid],ij[valid],relative[valid]
    cell=ij[:,1]*cap.shape[1]+ij[:,0]
    quadrant=np.clip(np.floor((relative-ij+.5)*3).astype(int),0,2)
    subcell=quadrant[:,1]*3+quadrant[:,0]
    score=np.linalg.norm(relative-ij,axis=1)-.5*points[:,3]-.4*points[:,4]+.3*points[:,5]
    ranked=np.lexsort((score,subcell,cell))
    keys=cell[ranked]*9+subcell[ranked]
    first=ranked[np.r_[True,np.diff(keys)!=0]] if ranked.size else ranked
    order=first[np.lexsort((score[first],cell[first]))]
    cuts=np.r_[0,np.flatnonzero(np.diff(cell[order]))+1,len(order)]
    picked=np.concatenate([order[start:min(start+limit,end)] for start,end in zip(cuts[:-1],cuts[1:])])
    return points[picked],ij[picked]


def depth_branches(cap, points):
    """Keep up to two measured depth hypotheses from distinct native rays in a grid cell."""
    result=np.full((2,*cap.shape,points.shape[1]),np.nan,np.float32)
    if not len(points):
        return result
    x,y=np.rint((points[:,:2]-cap.origin)/cap.pitch).astype(int).T
    cell=y*cap.shape[1]+x
    rank=np.lexsort((points[:,2],cell))
    cell,points=cell[rank],points[rank]
    cuts=np.r_[0,np.flatnonzero(np.diff(cell))+1,len(cell)]
    for start,stop in zip(cuts[:-1],cuts[1:]):
        yy,xx=divmod(int(cell[start]),cap.shape[1])
        available=points[start:stop]
        for branch in range(2):
            if not len(available):
                break
            z=available[:,2]
            ends=np.searchsorted(z,z+.30,side="right")
            count=ends-np.arange(len(z))
            strongest=np.flatnonzero(count==count.max())
            mode=max((available[i:ends[i]] for i in strongest),key=lambda group:float(np.mean(group[:,4])))
            median=np.median(mode[:,2])
            best=np.argmin(np.abs(mode[:,2]-median)+.15*mode[:,10])
            result[branch,yy,xx]=mode[best]
            available=available[np.abs(z-median)>.35]
    return result


def verify_distributed(cap, pair, samples, args):
    points,cells=distributed_rays(cap,samples,args.below,args.above,args.rays_per_cell)
    proposed=points[:,2]
    depth,err,reverse,shift,sensitivity,x,y=verify_pair(
        cap,pair,proposed,points[:,:2],return_xy=True,tracking_window=args.window)
    xy=np.column_stack((x,y))
    valid=((np.abs(depth-proposed)<=.35)&(err<=.55)&(reverse<=.55)&(shift<=cap.pitch/2)
           &(depth>=-args.below)&(depth<=args.above))
    valid[valid]=np.all(np.rint((xy[valid]-cap.origin)/cap.pitch)==cells[valid],axis=1)
    verified=np.column_stack((xy[valid],depth[valid],points[valid,3:7],proposed[valid],
                              err[valid],reverse[valid],sensitivity[valid]*np.maximum(.2,err[valid])))
    picked,competing=select_rays(cap,verified,args.below,args.above,min_rays=1)
    result = dict(height=picked[...,2],proposal=picked[...,7],native_xy=picked[...,:2],competing=competing,
                sigma=picked[...,10],reverse_px=picked[...,9],reprojection_px=picked[...,8],
                score=picked[...,3],peak_gap=picked[...,4])
    if args.save_branches:
        result["branches"]=depth_branches(cap,verified)
    return result


def measure(cap, pair, args):
    extent = np.asarray(args.focus_mm or args.area_mm)/2 + cap.pitch
    samples = epipolar_pair(cap, pair, args.below, args.above, scale=args.scale, window=args.window,
                            core=max(3, args.window - 4), extent=extent,highpass=args.highpass_px)
    if args.rays_per_cell>1:
        return verify_distributed(cap,pair,samples,args)
    rays, competing = select_rays(cap, samples, args.below, args.above)
    raw = rays[..., 2]
    depth, err, reverse, shift, sigma, x, y = verify_pair(
        cap, pair, raw, rays[..., :2], return_xy=True, tracking_window=args.window)
    valid = ((np.abs(depth - raw) <= .35) & (err <= .55) & (reverse <= .55)
             & (shift <= cap.pitch / 2) & (depth >= -args.below) & (depth <= args.above))
    xy = np.stack((x, y), axis=-1)
    native = np.rint((xy[valid] - cap.origin) / cap.pitch)
    valid[valid] = np.all(native == np.column_stack(np.nonzero(valid)[::-1]), axis=1)
    return dict(height=np.where(valid, depth, np.nan), proposal=raw, native_xy=xy, competing=competing,
                sigma=sigma * np.maximum(.2, err), reverse_px=reverse, reprojection_px=err, score=rays[..., 3],
                peak_gap=rays[..., 4])


def run(args):
    start = time.monotonic()
    if args.focus_mm is not None and (not np.isfinite(args.focus_mm).all() or min(args.focus_mm)<=0):
        raise ValueError("Invalid focus region")
    if args.save_branches and args.rays_per_cell==1:
        raise ValueError("Multiple rays are necessary to verify alternative depths")
    if not np.isfinite(args.highpass_px) or args.highpass_px<0:
        raise ValueError("Invalid high-pass radius")
    cap = Capture(args.scan, args.datum_from, args.area_mm, args.area_margin, args.cell_mm,tone_gamma=args.gamma)
    pairs = directional_pairs(cap.positions, args.direction)
    if not pairs:
        raise ValueError("No compatible camera pairs")
    args.out.mkdir(parents=True, exist_ok=False)
    records = []
    for index, pair in enumerate(pairs):
        record = measure(cap, pair, args)
        records.append(record)
        np.savez_compressed(args.out / f"pair_{index:02}.npz", **record)
        print(pair, int(np.isfinite(record["proposal"]).sum()), int(np.isfinite(record["height"]).sum()), flush=True)

    z = np.stack([r["height"] for r in records])
    sigma = np.stack([r["sigma"] for r in records])
    native_xy = np.stack([r["native_xy"] for r in records])
    height, support, span, votes, rejected, confirmed = consensus(z, sigma, pairs)
    blocked = foreground_occlusions(cap, height, confirmed, z, pairs, .35, native_xy, support)
    active = np.where(blocked, np.nan, z)
    height, support, span, votes, rejected, confirmed = consensus(active, sigma, pairs)
    conflict = (votes > 0) & ~np.isfinite(height)
    if args.save_branches:
        branches=np.stack([r["branches"] for r in records])
        depths=branches[...,2].copy()
        for j in range(depths.shape[1]):
            reference_support=confirmed[None]&np.isfinite(depths[:,j])&(np.abs(depths[:,j]-height)<=.35)
            occluded=foreground_occlusions(cap,height,confirmed,depths[:,j],pairs,.35,
                                            branches[:,j,...,:2],reference_support)
            depths[:,j][occluded]=np.nan
        np.savez_compressed(args.out/"branches.npz",height_mm=depths,sigma_mm=branches[...,10],
                            native_xy_offset_mm=branches[...,:2],view_pairs=pairs)
    np.savez_compressed(args.out / "area.npz", height_mm=height, confirmed=confirmed, votes=votes, support=support,
                        spread_mm=span, conflict=conflict, rejected_observations=rejected,
                        xy_origin=cap.home+cap.origin, cell_mm=cap.pitch, blocked_pairs=blocked, view_pairs=pairs)
    raw = [cap.scan/"scan.json", *[cap.scan/f"frame_{i:02}.png" for i in range(len(cap.images))]]
    meta = dict(engine="dense-epipolar", scan=str(cap.scan), pairs=pairs, window=args.window, scale=args.scale,
                focus_mm=args.focus_mm,gamma=args.gamma,rays_per_cell=args.rays_per_cell,
                alternative_depths=args.save_branches,highpass_px=args.highpass_px,
                direction=args.direction, normal=cap.n.tolist(), distance=cap.d, ref_position=cap.home.tolist(),
                table_reference=cap.datum["table_reference"], area_mm=args.area_mm, area_margin=args.area_margin,
                cell_mm=cap.pitch, confirmed=int(confirmed.sum()), conflicting=int(conflict.sum()), agreement_mm=.35,
                seconds=time.monotonic()-start, source_sha256={f.name: sha256(f.read_bytes()).hexdigest() for f in raw})
    (args.out/"area.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Confirmed: {confirmed.sum()} of {confirmed.size}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("scan", type=Path)
    ap.add_argument("--datum-from", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--area-mm", type=float, nargs=2, required=True)
    ap.add_argument("--area-margin", type=float, default=7)
    ap.add_argument("--focus-mm",type=float,nargs=2,help="Search only the central region, keeping the full grid")
    ap.add_argument("--cell-mm", type=float, default=.5)
    ap.add_argument("--below", type=float, default=3)
    ap.add_argument("--above", type=float, default=10)
    ap.add_argument("--direction", type=int, choices=(0, 1), required=True)
    ap.add_argument("--scale", type=float, choices=(.75, 1.), default=1.)
    ap.add_argument("--window", type=int, choices=(5, 7, 9, 11), default=7)
    ap.add_argument("--gamma",type=float,default=1.,help="Monotonic intensity remapping for low-light texture")
    ap.add_argument("--highpass-px",type=float,default=0.,help="Remove broad illumination variation before matching")
    ap.add_argument("--rays-per-cell",type=int,choices=(1,3,7,9),default=1)
    ap.add_argument("--save-branches",action="store_true",help="Save separate verified depth hypotheses for each pair")
    run(ap.parse_args())
