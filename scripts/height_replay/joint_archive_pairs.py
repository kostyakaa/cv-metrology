"""Verify missing heights by disjoint stereo pairs drawn from independent archive captures."""
import argparse
import csv
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter, uniform_filter

from scripts.height_replay.fuse_repeats import floor_height, grid_xy, load, part_region

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"z"))
from network_height import independent


def matchings(positions, pairs, offset=0):
    distance=np.linalg.norm(positions[:,None]-positions[None],axis=-1)
    step=np.median(np.where(distance>1e-6,distance,np.inf).min(axis=1))
    ij=np.rint((positions-positions.min(axis=0))/step).astype(int)
    graphs=[]
    for color in (*ij.T,ij.sum(axis=1)):
        graph={}
        for i,(a,b) in enumerate(pairs):
            if (color[a]-color[b])%2:
                graph[i+offset]=(int(a),int(b)) if color[a]%2==0 else (int(b),int(a))
        graphs.append(graph)
    return graphs


def exact_disjoint(graph, ids):
    """Find a largest matching even when diagonal baselines make the graph non-bipartite."""
    links={}
    indexed={}
    for i in ids:
        if i not in graph:
            continue
        a,b=map(int,graph[i])
        if (a,b) in indexed:
            continue
        indexed[a,b]=indexed[b,a]=int(i)
        links[a]=links.get(a,0)|(1<<b)
        links[b]=links.get(b,0)|(1<<a)

    @lru_cache(maxsize=None)
    def search(mask):
        connected=[(v,mask&neighbors) for v,neighbors in links.items() if mask&(1<<v) and mask&neighbors]
        if not connected:
            return ()
        current,neighbors=min(connected,key=lambda item:item[1].bit_count())
        remaining=mask&~(1<<current)
        upper=len(connected)//2
        best=()
        while neighbors:
            bit=neighbors&-neighbors
            neighbors^=bit
            other=bit.bit_length()-1
            candidate=(indexed[current,other],)+search(remaining&~bit)
            if len(candidate)>len(best):
                best=candidate
                if len(best)==upper:
                    return best
        alternative=search(remaining)
        return alternative if len(alternative)>len(best) else best

    return list(search(sum(1<<v for v in links)))


def disjoint(ids, groups):
    support=[]
    for partitions in groups:
        if isinstance(partitions,dict):
            chosen=exact_disjoint(partitions,ids)
        else:
            variants=[]
            for graph in partitions:
                edges=[i for i in ids if i in graph]
                variants.append(independent(graph,edges))
            chosen=max(variants,key=len)
        if chosen:
            support.append(chosen)
    return support


def resolve(z, sigma, groups, tolerance=.35, minimum=4, minimum_archives=2):
    available=np.flatnonzero(np.isfinite(z))
    if available.size<minimum:
        return None,0
    order=available[np.argsort(z[available],kind="stable")]
    values=z[order]
    unique_count=sum(map(len,disjoint(order,groups)))
    if unique_count<minimum:
        return None,unique_count
    candidates=[]
    for i,end in enumerate(np.searchsorted(values,values+tolerance,side="right")):
        edges=order[i:end]
        if len(edges)<max(minimum,unique_count//2+1):
            continue
        ordered=edges[np.argsort(sigma[edges],kind="stable")]
        matched=disjoint(ordered,groups)
        count=sum(map(len,matched))
        if len(matched)<minimum_archives or count<minimum or 2*count<=unique_count:
            continue
        support=np.concatenate(matched).astype(int)
        center=np.median(z[support])
        selected=support[np.argmin(np.abs(z[support]-center)+.15*sigma[support])]
        candidates.append(((count,len(matched)),selected,center,support))
    if not candidates:
        return None,unique_count
    best=max(candidate[0] for candidate in candidates)
    winners=[candidate for candidate in candidates if candidate[0]==best]
    if np.ptp([candidate[2] for candidate in winners])>tolerance/2:
        return None,unique_count
    rank,source,_,support=min(winners,key=lambda candidate:np.ptp(z[candidate[3]]))
    return (source,support,rank[1]),unique_count


def resolve_subcell(z, sigma, xy, groups, radius, tolerance=.35, minimum=4, minimum_archives=2):
    """Resolve localized physical surfaces before choosing the closest measured-height group."""
    valid=np.isfinite(z)&np.isfinite(xy).all(axis=1)
    if valid.sum()<minimum:
        return None,0
    available=np.flatnonzero(valid)
    steps=np.array([-1.,0.,1.])*radius*1.10
    centers=np.array(np.meshgrid(steps,steps)).reshape(2,-1).T
    neighborhoods=np.linalg.norm(xy[available][None]-centers[:,None],axis=2)<=radius
    candidates=[]; largest=0
    for nearby in np.unique(neighborhoods,axis=0):
        if nearby.sum()<minimum:
            continue
        inside=np.zeros(len(z),bool)
        inside[available[nearby]]=True
        resolved,count=resolve(np.where(inside,z,np.nan),sigma,groups,tolerance,minimum,minimum_archives)
        largest=max(largest,count)
        if resolved is None:
            continue
        selected,links,captures=resolved
        center=np.median(xy[links],axis=0)
        depth=np.median(z[links])
        candidates.append((center,depth,selected,links,captures))
    if not candidates:
        return None,largest
    best=min(candidates,key=lambda cand:(np.linalg.norm(cand[0]),-len(cand[3])))
    distance=np.linalg.norm(best[0])
    for other in candidates:
        if abs(other[1]-best[1])<=tolerance:
            continue
        # A conflicting depth at the same spot or at a comparable distance stays unconfirmed.
        if (np.linalg.norm(other[0]-best[0])<radius
                or np.linalg.norm(other[0])<distance+.09):
            return None,largest
    return best[2:],largest


def map_pairs(data, info, target, target_floor, source_floor_meta, registration, bias):
    shape=target["height_mm"].shape
    z=np.full((len(data["view_pairs"]),*shape),np.nan,np.float32)
    sigma=np.full_like(z,np.nan)
    offsets_mm=np.full((*z.shape,2),np.nan,np.float32)
    floor_xy=source_floor_meta["ref_position"] if source_floor_meta is not None else None
    plane=source_floor_meta["floor_zero"]["floor_plane"] if source_floor_meta is not None else None
    for i,(height,precision,xy) in enumerate(zip(data["archive_pair_candidates_mm"],data["archive_pair_sigma_mm"],
                                               data["archive_pair_xy_offset_mm"])):
        valid=np.isfinite(height)&np.isfinite(precision)&np.isfinite(xy).all(axis=2)
        measured=height[valid]
        position=xy[valid]+info["ref_position"]
        if plane is not None:
            a,b,c=plane
            measured=measured-(position-floor_xy)@np.array([a,b])-c
        if registration is not None:
            position=position@np.asarray(registration["rotation"]).T+registration["translation_mm"]
        lattice=(position-target["xy_origin"])/float(target["cell_mm"])
        x,y=np.rint(lattice).astype(int).T
        ok=(x>=0)&(y>=0)&(x<shape[1])&(y<shape[0])
        x,y=x[ok],y[ok]
        value=measured[ok]+target_floor[y,x]+bias
        error=precision[valid][ok]
        cell=y*shape[1]+x
        displacement=(lattice[ok]-np.column_stack((x,y)))*float(target["cell_mm"])
        dist=np.linalg.norm(displacement,axis=1)
        rank=np.lexsort((error,dist,cell))
        first=rank[np.r_[True,np.diff(cell[rank])!=0]] if rank.size else rank
        z[i,y[first],x[first]]=value[first]
        sigma[i,y[first],x[first]]=error[first]
        offsets_mm[i,y[first],x[first]]=displacement[first]
    return z,sigma,offsets_mm


def remove_occluded_pairs(path,data):
    indices={tuple(pair):i for i,pair in enumerate(data["view_pairs"])}
    for path in path.glob("partition-*.npz"):
        with np.load(path,allow_pickle=False) as partition:
            for pair,blocked in zip(partition["view_pairs"],partition["blocked_pairs"]):
                data["archive_pair_candidates_mm"][indices[tuple(pair)]][blocked]=np.nan


def append_branches(data, info, folder, frame_hashes):
    branch_info=json.loads((folder/"area.json").read_text(encoding="utf-8"))
    if any(branch_info["source_sha256"][name]!=digest for name,digest in frame_hashes.items()):
        raise ValueError(f"Depth hypotheses belong to a different raw archive: {folder}")
    if (not np.allclose(info["normal"],branch_info["normal"])
            or not np.isclose(info["distance"],branch_info["distance"])
            or not np.allclose(info["ref_position"],branch_info["ref_position"])):
        raise ValueError(f"Incompatible datum for alternative depths: {folder}")
    with np.load(folder/"area.npz",allow_pickle=False) as area:
        if (not np.allclose(area["xy_origin"],data["xy_origin"])
                or not np.isclose(area["cell_mm"],data["cell_mm"])):
            raise ValueError(f"Incompatible lattice for alternative depths: {folder}")
    branches=folder/"branches.npz"
    if branches.exists():
        with np.load(branches,allow_pickle=False) as b:
            measurements,errors,xy=b["height_mm"],b["sigma_mm"],b["native_xy_offset_mm"]
            pairs=np.repeat(b["view_pairs"],measurements.shape[1],axis=0)
    else:
        pairs=np.asarray(branch_info["pairs"])
        z,sd,positions=[],[],[]
        with np.load(folder/"area.npz",allow_pickle=False) as area:
            blocked=area["blocked_pairs"]
        for i in range(len(pairs)):
            with np.load(folder/f"pair_{i:02}.npz",allow_pickle=False) as record:
                z.append(np.where(blocked[i],np.nan,record["height"]))
                sd.append(record["sigma"])
                positions.append(record["native_xy"])
        measurements,errors,xy=np.stack(z),np.stack(sd),np.stack(positions)
    if measurements.shape[-2:]!=data["height_mm"].shape:
        raise ValueError(f"Incompatible grid for alternative depths: {folder}")
    data["view_pairs"]=np.concatenate((data["view_pairs"],pairs))
    for key,values in (("archive_pair_candidates_mm",measurements),("archive_pair_sigma_mm",errors),
                       ("archive_pair_xy_offset_mm",xy)):
        data[key]=np.concatenate((data[key],values.reshape((-1,*data[key].shape[1:]))))


def target_sweep_pairs(folder,index,target,meta,scan):
    grid,info=load(folder)
    if (not np.allclose(info["normal"],meta["normal"]) or not np.isclose(info["distance"],meta["distance"])
            or not np.allclose(info["ref_position"],meta["ref_position"])
            or not np.allclose(grid["xy_origin"],target["xy_origin"])
            or not np.isclose(grid["cell_mm"],target["cell_mm"])):
        raise ValueError(f"Sparse sweep uses a different target datum: {folder}")
    path=folder/f"capture-{index}.npz"
    with np.load(path,allow_pickle=False) as raw:
        pairs=raw["view_pairs"]
        rows=info["sparse_sweep"]["pair_definitions"]
        if not any(Path(item["scan"]).resolve()==scan.resolve() for item in rows):
            raise ValueError(f"Sparse sweep did not use this capture: {folder}")
        pose_rows={tuple(item["frames"]) for item in rows if Path(item["scan"]).resolve()==scan.resolve()}
        if not {tuple(pair) for pair in pairs}<=pose_rows:
            raise ValueError(f"Sparse sweep capture index does not match: {folder}")
        shape=target["height_mm"].shape
        x,y=raw["target_cells"].T
        z=np.full((len(pairs),*shape),np.nan,np.float32)
        errors=np.full_like(z,np.nan)
        z[:,y,x]=raw["height_mm"]
        errors[:,y,x]=raw["sigma_mm"]
        return pairs,z,errors


def small_pair_bias(z, snap, evidence, reference, trusted, holdout):
    """Fit small instrument offsets from stable overlap, testing on different controls."""
    valid=trusted & np.isfinite(reference)
    low=minimum_filter(np.where(valid,reference,np.inf),size=3)
    high=maximum_filter(np.where(valid,reference,-np.inf),size=3)
    population=uniform_filter(valid.astype(float),size=3,mode="constant")*9
    stable=valid&(population>=6)&(high-low<=.35)&~holdout
    y,x=np.indices(reference.shape)
    examine=(x+2*y)%4==0
    groups={}
    for k,item in enumerate(evidence):
        groups.setdefault((item["scan"],tuple(sorted(item["frames"]))),[]).append(k)
    result=np.zeros(len(z),np.float32)
    reports=[]
    for (name,frames),planes in groups.items():
        values=z[planes]
        finite=np.isfinite(values)
        closest=np.argmin(np.where(finite,snap[planes],np.inf),axis=0)[None]
        used=np.take_along_axis(values,closest,axis=0)[0]
        spread=np.where(finite,values,-np.inf).max(axis=0)-np.where(finite,values,np.inf).min(axis=0)
        eligible=stable&np.isfinite(used)&(spread<=.35)
        training=eligible&~examine
        testing=eligible&examine
        if training.sum()<24 or testing.sum()<12:
            continue
        residual=reference-used
        bias=float(np.median(residual[training]))
        before=np.abs(residual[testing])
        after=np.abs(residual[testing]-bias)
        if (abs(bias)>.25 or np.median(after)>.18 or np.median(before)-np.median(after)<.025
                or np.mean(after<=.35)<np.mean(before<=.35)
                or np.percentile(after,90)>np.percentile(before,90)):
            continue
        result[planes]=bias
        reports.append(dict(scan=name,frames=frames,bias_mm=bias,train=int(training.sum()),
                            heldout=int(testing.sum()),median_before_mm=float(np.median(before)),
                            median_after_mm=float(np.median(after))))
    return result,reports


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--min-pairs",type=int,choices=(3,4,5),default=4)
    parser.add_argument("--min-archives",type=int,choices=(2,3),default=2)
    parser.add_argument("--ray-radius-mm",type=float,help="Use only native rays close to the target cell center")
    parser.add_argument("--subcell-mm",type=float,help="Resolve separate depth groups within this XY radius")
    parser.add_argument("--calibrate-pair-z",action="store_true",help="Validate small pair Z offsets on stable overlap")
    parser.add_argument("--exact-matching",action="store_true",help="Count disjoint pairs without a fixed camera partition")
    args=parser.parse_args(argv)
    if args.ray_radius_mm is not None and (not np.isfinite(args.ray_radius_mm) or args.ray_radius_mm<=0):
        parser.error("--ray-radius-mm must be positive and finite")
    if args.subcell_mm is not None and (not np.isfinite(args.subcell_mm) or args.subcell_mm<=0):
        parser.error("--subcell-mm must be positive and finite")
    start=time.monotonic()
    cfg=json.loads(args.manifest.read_text(encoding="utf-8-sig"))
    target,meta=load(Path(cfg["target"]))
    control,control_meta=load(Path(cfg["control"]))
    floor=floor_height(target,meta)
    region=part_region(target,meta)
    support_groups=[]
    variants=[]; errors=[]; distances=[]; evidence=[]; hashes=set(); offset=0
    for capture_index,item in enumerate(cfg["pairs"]):
        path=Path(item["path"])
        data,info=load(path)
        remove_occluded_pairs(path,data)
        scan=Path(info["scan"])
        if sha256((scan/"scan.json").read_bytes()).hexdigest()!=info["scan_sha256"]:
            raise ValueError(f"Raw archive metadata changed: {scan}")
        frame_count=len(data["camera_positions_mm"])
        frame_hashes={name:sha256((scan/name).read_bytes()).hexdigest()
                      for name in (f"frame_{i:02}.png" for i in range(frame_count))}
        digest=sha256("".join(frame_hashes.values()).encode("ascii")).hexdigest()
        if digest in hashes:
            raise ValueError("A raw archive cannot vote twice")
        hashes.add(digest)
        reference=load(Path(item["floor_from"]))[1] if item.get("floor_from") else None
        registration=json.loads(Path(item["registration"]).read_text(encoding="utf-8")) if item.get("registration") else None
        if registration is not None and registration["heldout_median_mm"]>.2:
            raise ValueError("Archive registration failed the 0.2 mm XY gate")
        n_original=len(data["view_pairs"])
        alternative = item.get("alternative_depths", [])
        if isinstance(alternative,str):
            alternative=[alternative]
        for folder in alternative:
            append_branches(data,info,Path(folder),frame_hashes)
        z,sigma,offsets_mm=map_pairs(data,info,target,floor,reference,registration,item.get("datum_correction_mm",0.))
        for folder in item.get("target_plane_sweeps",[]):
            pairs,sweep,error=target_sweep_pairs(Path(folder),capture_index,target,meta,scan)
            data["view_pairs"]=np.concatenate((data["view_pairs"],pairs))
            z,sigma=np.concatenate((z,sweep)),np.concatenate((sigma,error))
            offsets_mm=np.concatenate((offsets_mm,np.full((*sweep.shape,2),np.inf,np.float32)))
        if args.exact_matching:
            support_groups.append({offset+i:tuple(sorted(pair.tolist())) for i,pair in enumerate(data["view_pairs"])})
        else:
            support_groups.append(matchings(data["camera_positions_mm"],data["view_pairs"],offset))
        evidence.extend(dict(scan=info["scan"],frames=pair.tolist(),alternative_depth=i>=n_original)
                        for i,pair in enumerate(data["view_pairs"]))
        offset+=len(z)
        variants.append(z); errors.append(sigma); distances.append(offsets_mm)
    z,sigma,offsets_mm=np.concatenate(variants),np.concatenate(errors),np.concatenate(distances)
    snap_mm=np.linalg.norm(offsets_mm,axis=-1)
    rows,cols=np.indices(region.shape)
    heldout=control["confirmed"] & region & ((rows+3*cols)%7==0)
    corrections=np.zeros(len(z),np.float32)
    correction_report=[]
    if args.calibrate_pair_z:
        trusted=control["confirmed"] & ~control.get("disagreement",np.zeros_like(region))
        corrections,correction_report=small_pair_bias(z,snap_mm,evidence,control["height_mm"],trusted,heldout)
        z+=corrections[:,None,None]
    z=np.where((z-floor>.12)&region,z,np.nan)
    if args.ray_radius_mm is not None:
        z[snap_mm>args.ray_radius_mm]=np.nan
    tolerance=float(meta["agreement_mm"])
    height=target["height_mm"].copy()
    confirmed=target["confirmed"].copy()
    protected=target.get("review_required",np.zeros_like(confirmed))
    proposed=region & ~confirmed & ~protected & (np.isfinite(z).sum(axis=0)>=args.min_pairs)
    support=np.zeros(z.shape,bool)
    counts=np.zeros(height.shape,np.uint8)
    capture_support=np.zeros_like(counts)
    pair_source=np.full(height.shape,-1,np.int16)
    disagreement=np.zeros(height.shape,bool)
    control_error=[]
    for y,x in zip(*np.nonzero(proposed|heldout)):
        if args.subcell_mm is None:
            chosen,count=resolve(z[:,y,x],sigma[:,y,x],support_groups,tolerance,args.min_pairs,args.min_archives)
        else:
            chosen,count=resolve_subcell(z[:,y,x],sigma[:,y,x],offsets_mm[:,y,x],support_groups,
                                         args.subcell_mm,tolerance,args.min_pairs,args.min_archives)
        if heldout[y,x]:
            if chosen is not None:
                control_error.append(abs(z[chosen[0],y,x]-control["height_mm"][y,x]))
            continue
        counts[y,x]=count
        if chosen is None:
            disagreement[y,x]=count>=args.min_pairs and np.ptp(z[np.isfinite(z[:,y,x]),y,x])>tolerance
            continue
        idx,links,archives=chosen
        height[y,x]=z[idx,y,x]
        confirmed[y,x]=True
        support[links,y,x]=True
        pair_source[y,x]=idx
        capture_support[y,x]=archives
    error=np.asarray(control_error)
    if error.size<40 or np.median(error)>tolerance/2 or np.mean(error<=tolerance)<.70:
        raise ValueError(f"Different archives failed common-height controls, usable={len(error)}")
    added=confirmed & ~target["confirmed"]
    conflict=(target["conflict"]|disagreement)&~confirmed
    stage=target.get("joint_stage", (target.get("joint_capture_count",np.zeros_like(counts))>0).astype(np.uint8)).copy()
    stage[added]=int(stage.max())+1
    arrays=dict(target)
    arrays.update(height_mm=height,confirmed=confirmed,confirmed_height_mm=np.where(confirmed,height,np.nan),
                  conflict=conflict,votes=np.where(conflict,np.maximum(target["votes"],2),target["votes"]),
                  joint_archive_candidates_mm=z,joint_pair_support=support,joint_source=pair_source,
                  joint_ray_snap_mm=snap_mm,joint_pair_z_correction_mm=corrections,
                  joint_capture_count=capture_support,joint_disjoint_available=counts,joint_stage=stage)
    if args.subcell_mm is not None:
        arrays["joint_xy_offset_mm"]=offsets_mm
    args.out.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(args.out/"area.npz",**arrays)
    x,y=grid_xy(target)
    cx,cy=meta["ref_position"]
    center=((x-cx>=-4.5)&(x-cx<5.5))[None,:]&((y-cy>=-3.75)&(y-cy<5.25))[:,None]
    report=dict(meta,confirmed=int(confirmed.sum()),confirmed_in_part=int(confirmed.sum()),
                conflicting=int(((arrays["votes"]>=2)&~confirmed).sum()),
                joint=dict(added=int(added.sum()),center_before=int((center&target["confirmed"]).sum()),
                           center_after=int((center&confirmed).sum()),center_cells=int(center.sum()),
                           verified_controls=int(error.size),control_median_mm=float(np.median(error)),
                           control_p95_mm=float(np.percentile(error,95)),control_within_tolerance=float(np.mean(error<=tolerance)),
                           minimum_pairs=args.min_pairs,minimum_archives=args.min_archives,
                           ray_radius_mm=args.ray_radius_mm,subcell_mm=args.subcell_mm,
                           exact_matching=args.exact_matching,
                           pair_z_calibrations=correction_report,
                           input_map=cfg["target"],manifest=str(args.manifest),
                           seconds=time.monotonic()-start,
                           pair_definitions=evidence))
    (args.out/"area.json").write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
    with (args.out/"joint.csv").open("w",encoding="utf-8",newline="") as file:
        writer=csv.writer(file)
        writer.writerow(("x_mm","y_mm","confirmed","z_mm","independent_archive_count","pair_indices","pair_heights_mm"))
        for row,col in zip(*np.nonzero(added|disagreement)):
            ids=np.flatnonzero(support[:,row,col])
            writer.writerow((x[col],y[row],bool(confirmed[row,col]),height[row,col],capture_support[row,col],
                             "|".join(map(str,ids)),"|".join(f"{z[i,row,col]:.4f}" for i in ids)))
    print(json.dumps({key:value for key,value in report["joint"].items() if key!="pair_definitions"},ensure_ascii=False))


if __name__=="__main__":
    main()
