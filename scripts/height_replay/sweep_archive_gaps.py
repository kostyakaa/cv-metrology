"""Sparse metric plane sweep and reciprocal triangulation for unresolved archive cells."""
import argparse
import csv
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

from scripts.height_replay.fuse_repeats import floor_height, grid_xy, load, part_region
from scripts.height_replay.joint_archive_pairs import resolve

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"z"))
from pair_geometry import Capture, camera_pairs
from pair_height import verify_pair


def correlate(left, right, valid):
    a=left-left.mean(axis=1,keepdims=True)
    b=right-right.mean(axis=1,keepdims=True)
    va=np.mean(a*a,axis=1)
    vb=np.mean(b*b,axis=1)
    rho=np.mean(a*b,axis=1)/np.sqrt(np.maximum(va,4)*np.maximum(vb,4))
    return np.where(valid&(va>4)&(vb>4),np.clip(rho,-1,1),-2)


def depth_peak(volume, levels):
    idx=volume.argmax(axis=0)
    columns=np.arange(volume.shape[1])
    best=volume[idx,columns].astype(float)
    left=volume[np.maximum(idx-1,0),columns].astype(float)
    right=volume[np.minimum(idx+1,len(levels)-1),columns].astype(float)
    curvature=2*best-left-right
    competitors=np.where(np.abs(levels[:,None]-levels[idx])>=.8,volume,-2)
    gap=best-competitors.max(axis=0)
    valid=(idx>0)&(idx<len(levels)-1)&(best>.65)&(gap>.065)&(curvature>.003)&(left>-1)&(right>-1)
    offset=np.clip(.5*(right-left)/np.maximum(curvature,.003),-.5,.5)*(levels[1]-levels[0])
    return np.where(valid,levels[idx]+offset,np.nan)


def competing_peaks(volume, levels):
    """Keep up to two credible local peaks for cross-capture disambiguation."""
    score=np.asarray(volume,dtype=np.float32)
    left=np.vstack((score[:1],score[:-1]))
    right=np.vstack((score[1:],score[-1:]))
    curvature=2*score-left-right
    valid=(score>left)&(score>=right)&(score>.65)&(curvature>.003)&(left>-1)&(right>-1)
    valid[[0,-1]]=False
    offset=np.clip(.5*(right-left)/np.maximum(curvature,.003),-.5,.5)*(levels[1]-levels[0])
    columns=np.arange(score.shape[1])
    first=np.argmax(np.where(valid,score,-2),axis=0)
    has_first=valid[first,columns]
    distinct=(np.abs(levels[:,None]-levels[first])>=.8)&valid
    distinct&=score>=score[first,columns]-.10
    second=np.argmax(np.where(distinct,score,-2),axis=0)
    return np.stack((np.where(has_first,levels[first]+offset[first,columns],np.nan),
                     np.where(has_first&distinct[second,columns],levels[second]+offset[second,columns],np.nan)))


def shared_depth(scores, levels, independent_sets):
    """Find a unique peak supported by several disjoint pairs before triangulating it."""
    volumes=[]
    for indices in independent_sets:
        if len(indices)<3:
            continue
        top=np.sort(scores[indices],axis=0)[-3:].astype(np.float32)
        volumes.append(np.where(top[0]>.53,top.mean(axis=0),-2.))
    if not volumes:
        return np.full(scores.shape[2],np.nan)
    return depth_peak(np.max(volumes,axis=0),levels)


def frame_samples(cap,world,levels,pairs):
    cameras=sorted(set(np.ravel(pairs)))
    images={i:cap.images[i].astype(np.float32) for i in cameras}
    masks={i:(cap.valid&(cap.images[i]<250)).astype(np.uint8) for i in cameras}
    project={i:(world-cap.O[i])@cap.K.T for i in cameras}
    size=(len(pairs),len(levels),world.shape[0])
    scores=np.full(size,-2,np.float16)
    for k,level in enumerate(levels):
        samples={}; visible={}
        correction=cap.K[:,2]*level/cap.n[2]
        for i in cameras:
            p=project[i]-correction
            u=(p[...,0]/p[...,2]).astype(np.float32)
            v=(p[...,1]/p[...,2]).astype(np.float32)
            samples[i]=cv2.remap(images[i],u,v,cv2.INTER_LINEAR)
            covered=cv2.remap(masks[i],u,v,cv2.INTER_NEAREST)>0
            visible[i]=covered.all(axis=1)
        for j,(a,b) in enumerate(pairs):
            scores[j,k]=correlate(samples[a],samples[b],visible[a]&visible[b])
    return scores


def run_capture(cap,item,target,xy,target_floor,levels,patch_mm,window,keep_rivals=False,
                *, pairs=None, return_offsets=False, independent_sets=None):
    pairs=camera_pairs(cap.O) if pairs is None else pairs
    rotation=translation=None
    bias=item.get("datum_correction_mm",0.)
    if item.get("registration"):
        reg=json.loads(Path(item["registration"]).read_text(encoding="utf-8"))
        rotation=np.asarray(reg["rotation"])
        translation=np.asarray(reg["translation_mm"])
    position=xy if rotation is None else (xy-translation)@rotation
    source_xy=position-cap.home
    floor=np.zeros(len(xy))
    slope=np.zeros(2)
    if item.get("floor_from"):
        _,reference=load(Path(item["floor_from"]))
        a,b,c=reference["floor_zero"]["floor_plane"]
        slope=np.array([a,b])
        floor=(position-reference["ref_position"])@slope+c
    span=np.linspace(-patch_mm,patch_mm,7)
    dx,dy=np.meshgrid(span,span)
    patch=np.column_stack((dx.ravel(),dy.ravel()))
    source_patch=patch if rotation is None else patch@rotation
    world=cap.world(source_xy[:,None,:]+source_patch[None],floor[:,None]+source_patch@slope-bias)
    capacity=2 if keep_rivals else 1
    z=np.full((len(pairs)*capacity,len(xy)),np.nan,np.float32)
    sigma=np.full_like(z,np.nan)
    proposed=np.full_like(z,np.nan)
    offsets=np.full((*z.shape,2),np.nan,np.float32) if return_offsets else None
    for start in range(0,len(xy),256):
        run=slice(start,start+256)
        scores=frame_samples(cap,world[run],levels,pairs)
        if independent_sets is not None:
            shared=shared_depth(scores,levels,independent_sets)
            column=np.arange(len(shared))
            level=np.rint((np.nan_to_num(shared,nan=levels[0])-levels[0])/(levels[1]-levels[0])).astype(int)
        for i,pair in enumerate(pairs):
            if independent_sets is not None:
                at_shared=scores[i,level,column]
                options=(np.where((at_shared>.62)&(at_shared>=scores[i].max(axis=0)-.12),shared,np.nan),)
            else:
                options=competing_peaks(scores[i],levels) if keep_rivals else (depth_peak(scores[i],levels),)
            for j,candidate in enumerate(options):
                row=i*capacity+j
                proposed[row,run]=candidate+target_floor[run]
                depth,residual,reverse,shift,sensitivity,x,y=verify_pair(
                    cap,pair,candidate+floor[run]-bias,source_xy[run],return_xy=True,tracking_window=window)
                measured=depth-floor[run]+bias
                native=np.column_stack((x,y))+cap.home
                if rotation is not None:
                    native=native@rotation.T+translation
                cells=np.rint((xy[run]-target["xy_origin"])/target["cell_mm"])
                actual=np.rint((native-target["xy_origin"])/target["cell_mm"])
                accepted=((np.abs(measured-candidate)<=.32)&(residual<=.55)&(reverse<=.55)
                          &(shift<=target["cell_mm"]/2)&(actual==cells).all(axis=1)&(measured>.12))
                z[row,run]=np.where(accepted,measured+target_floor[run],np.nan)
                sigma[row,run]=np.where(accepted,sensitivity*np.maximum(.2,residual),np.nan)
                if offsets is not None:
                    offsets[row,run]=np.where(accepted[:,None],native-xy[run],np.nan)
    result = ([pair for pair in pairs for _ in range(capacity)],z,sigma,proposed)
    return (*result, offsets) if return_offsets else result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--patch-mm",type=float,required=True,help="Patch half-width in metric XY")
    parser.add_argument("--window",type=int,choices=(7,9,11),default=9)
    parser.add_argument("--gamma",type=float,default=1.)
    parser.add_argument("--keep-rivals",action="store_true",help="Carry rival peaks to disjoint-camera consensus")
    args=parser.parse_args(argv)
    if not np.isfinite(args.patch_mm) or args.patch_mm<=0:
        parser.error("--patch-mm must be positive and finite")
    start=time.monotonic()
    cfg=json.loads(args.manifest.read_text(encoding="utf-8-sig"))
    target,meta=load(Path(cfg["target"]))
    control,_=load(Path(cfg["control"]))
    roi=part_region(target,meta)
    floor=floor_height(target,meta)
    protected=target.get("review_required",np.zeros_like(roi))
    holes=roi&~target["confirmed"]&~protected
    rows,cols=np.indices(roi.shape)
    holdout=control["confirmed"] & roi & ((rows+3*cols)%11==0)
    y,x=np.nonzero(holes|holdout)
    xx,yy=grid_xy(target)
    xy=np.column_stack((xx[x],yy[y]))
    levels=np.arange(-3,10.01,.25)
    args.out.mkdir(parents=True,exist_ok=False)
    matrices=[]; errors=[]; sources=[]; groups=[]; live=0
    cv2.setNumThreads(1)
    for i,item in enumerate(cfg["pairs"]):
        _,info=load(Path(item["path"]))
        cap=Capture(info["scan"],item["datum"],info["area_mm"],info["area_margin"],info["cell_mm"],
                    tone_gamma=args.gamma)
        pairs,z,sigma,proposed=run_capture(cap,item,target,xy,floor[y,x],levels,args.patch_mm,args.window,args.keep_rivals)
        # camera_pairs assigns each frame to just one pair.
        groups.append([{live+j:pair for j,pair in enumerate(pairs)}])
        matrices.append(z); errors.append(sigma)
        sources.extend(dict(scan=str(cap.scan),frames=pair) for pair in pairs)
        live+=len(pairs)
        np.savez_compressed(args.out/f"capture-{i}.npz",height_mm=z,sigma_mm=sigma,proposals_mm=proposed,
                            target_cells=np.column_stack((x,y)),view_pairs=pairs)
        print(str(cap.scan),int(np.isfinite(z).sum()),flush=True)
    z,sigma=np.concatenate(matrices),np.concatenate(errors)
    candidates=[]; controls=[]
    for i,(r,c) in enumerate(zip(y,x)):
        match,_=resolve(z[:,i],sigma[:,i],groups,.35,4)
        if match is None:
            continue
        winner,support,archives=match
        if holdout[r,c]:
            controls.append(abs(z[winner,i]-control["height_mm"][r,c]))
        else:
            candidates.append((r,c,float(z[winner,i]),archives,support.tolist()))
    error=np.asarray(controls)
    verified=bool(error.size>=25 and np.median(error)<=.175 and np.mean(error<=.35)>=.70)
    height,confirmed=target["height_mm"].copy(),target["confirmed"].copy()
    if verified:
        for row,col,depth,_,_ in candidates:
            height[row,col]=depth
            confirmed[row,col]=True
    added=confirmed&~target["confirmed"]
    conflict=target["conflict"]&~confirmed
    np.savez_compressed(args.out/"area.npz",**dict(target,height_mm=height,confirmed=confirmed,
        confirmed_height_mm=np.where(confirmed,height,np.nan),conflict=conflict,sparse_sweep_added=added))
    report=dict(meta,confirmed=int(confirmed.sum()),confirmed_in_part=int(confirmed.sum()),
                conflicting=int(((target["votes"]>=2)&~confirmed).sum()),
                sparse_sweep=dict(added=int(added.sum()),candidates=len(candidates),verified=verified,
                                  control_count=len(error),control_median_mm=float(np.median(error)) if len(error) else None,
                                  controls_within_035=float(np.mean(error<=.35)) if len(error) else None,
                                  patch_mm=args.patch_mm,window=args.window,gamma=args.gamma,
                                  keep_rivals=args.keep_rivals,
                                  manifest=str(args.manifest),seconds=time.monotonic()-start,pair_definitions=sources))
    (args.out/"area.json").write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
    with (args.out/"sparse-sweep.csv").open("w",encoding="utf-8",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(("col","row","height_mm","archives","pair_indices","verified"))
        for row,col,depth,archives,support in candidates:
            writer.writerow((col,row,depth,archives,"|".join(map(str,support)),verified))
    print(json.dumps({key:value for key,value in report["sparse_sweep"].items() if key!="pair_definitions"}),flush=True)


if __name__=="__main__":
    main()
