import numpy as np

from scripts.height_replay.merge_archive_evidence import choose, project_grid
from scripts.height_replay.joint_archive_pairs import disjoint, matchings, resolve, resolve_subcell, small_pair_bias
from scripts.height_replay.sweep_archive_gaps import competing_peaks, correlate, depth_peak


def test_archive_recovery_counts_each_capture_once_and_rejects_tied_depths():
    ids = np.array(["A","A","B","C"])
    verified = np.array([True,False,True,True])
    winner,conflict = choose(np.array([2.,2.05,2.1,6.]),ids,verified,np.array([6.]),.35)
    source,_,grade = winner
    assert grade == 3 and source in (0,2) and not conflict
    tied,conflict = choose(np.array([2.,2.05,6.,2.1,6.1]),np.array(["A","A","B","C","D"]),
                           np.array([True,False,True,True,True]),np.array([np.nan]),.35)
    assert tied is None and conflict


def test_explicit_direct_archive_recovery_keeps_opposed_observations_disputed():
    z=np.array([2.1])
    archive=np.array(["rotated"])
    trusted=np.array([True])
    none=np.array([False])
    assert choose(z,archive,none,np.array([6.]),.35,trusted)[0] is None
    assert choose(z,archive,none,np.array([np.nan]),.35,trusted)[0][0] == 0


def test_project_grid_rotates_measurements_without_inventing_a_missing_value():
    source=dict(height_mm=np.array([[1.,np.nan,2.]]),confirmed=np.array([[True,False,True]]),
                xy_origin=np.array([0.,0.]),cell_mm=.5)
    target=dict(height_mm=np.empty((1,3)),xy_origin=np.array([0.,0.]),cell_mm=.5)
    rotated=project_grid(target,source,np.zeros((1,3)),np.zeros((1,3)),-np.eye(2),np.array([1.,0.]))
    np.testing.assert_array_equal(rotated,[[2.,np.nan,1.]])


def test_joint_archive_pairs_require_distinct_frames_and_capture_consensus():
    groups=[[{0:(0,1),1:(0,3),2:(2,3)}],[{3:(0,1),4:(2,3)}]]
    z=np.array([2.,2.01,2.02,2.09,2.15])
    match,available=resolve(z,np.ones_like(z),groups)
    _,support,archives=match
    assert available==4 and len(support)==4 and archives==2
    assert not {0,1}.issubset(support)
    z[3:]=7.
    assert resolve(z,np.ones_like(z),groups)[0] is None


def test_alternative_depths_from_one_pair_are_not_extra_camera_votes():
    groups=[[{0:(0,1),1:(0,1),2:(0,1)}],[{3:(0,1),4:(2,3)}]]
    z=np.array([2.,2.01,2.02,2.09,2.15])
    assert resolve(z,np.ones_like(z),groups,minimum=4)[0] is None


def test_subcell_recovery_separates_measured_step_without_averaging_heights():
    groups=[[{0:(0,1),1:(2,3),4:(4,5),5:(6,7)}],
            [{2:(0,1),3:(2,3),6:(4,5),7:(6,7)}]]
    z=np.array([2.,2.01,2.02,2.04,7.,7.01,7.02,7.03])
    sigma=np.ones_like(z)
    xy=np.array([[.01,0],[.02,.01],[.01,-.02],[.025,-.03],[.22,.16],[.24,.15],[.23,.14],[.24,.17]])
    assert resolve(z,sigma,groups)[0] is None
    recovered,_=resolve_subcell(z,sigma,xy,groups,.13)
    selected,support,captures=recovered
    assert selected<4 and len(support)==4 and captures==2
    xy[4:]=xy[:4]
    assert resolve_subcell(z,sigma,xy,groups,.13)[0] is None


def test_small_pair_z_offset_must_improve_different_stable_controls():
    ref=np.full((24,36),2.)
    y,x=np.indices(ref.shape)
    heldout=(y+3*x)%7==0
    z=np.stack((ref-.16,ref-.15,ref-1.0,ref.copy()))
    # This candidate appears biased in training but is already accurate on verification cells.
    z[3][(x+2*y)%4!=0]-=.16
    items=[dict(scan="scan",frames=pair) for pair in ((0,1),(0,1),(2,3),(4,5))]
    offsets,report=small_pair_bias(z,np.zeros(z.shape),items,ref,np.isfinite(ref),heldout)
    np.testing.assert_allclose(offsets,[.16,.16,0,0],atol=1e-6)
    assert len(report)==1 and report[0]["frames"]==(0,1)


def test_exact_matching_combines_horizontal_vertical_and_diagonal_pairs():
    positions=np.array([[0,0],[1,0],[2,0],[2,1],[0,2],[1,3]],float)
    graph={0:(0,1),1:(2,3),2:(4,5),3:(0,2),4:(1,3)}
    selected=np.arange(3)
    fixed=matchings(positions,list(graph.values()))
    assert sum(map(len,disjoint(selected,[fixed])))==2
    result=disjoint(selected,[graph])
    assert len(result)==1
    assert set(result[0])=={0,1,2}


def test_sparse_sweep_rejects_repeated_depth_peaks_and_untextured_patches():
    levels=np.arange(-3,10.01,.25)
    genuine=np.exp(-((levels-8.)/.5)**2)
    repeated=np.maximum(genuine,np.exp(-(levels/.5)**2))
    result=depth_peak(np.column_stack((genuine,repeated)),levels)
    np.testing.assert_array_equal(result,[8.,np.nan])
    patches=np.array([[10.,10.,10.],[10.,25.,50.]])
    np.testing.assert_allclose(correlate(patches,patches+5,np.array([True,True])),[-2.,1.])


def test_sparse_sweep_keeps_two_local_peaks_for_independent_disambiguation():
    levels=np.arange(-3,10.01,.25)
    genuine=np.exp(-((levels-8.)/.5)**2)
    repeated=np.maximum(genuine,np.exp(-(levels/.5)**2))
    proposals=competing_peaks(np.column_stack((genuine,repeated)),levels)
    np.testing.assert_array_equal(proposals[:,0],[8.,np.nan])
    np.testing.assert_array_equal(np.sort(proposals[:,1]),[0.,8.])
