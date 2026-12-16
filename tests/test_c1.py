"""C1 uses a synthetic input, model-free box replay and no external services."""
import json
import sys
from pathlib import Path
import cv2
import pytest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import c1
from detector.water_tiles import filter_water_tiles
from detector.yolo_backend import tile_grid

def test_cli_gates(tmp_path,monkeypatch):
    monkeypatch.delenv('GEMINI_API_KEY',raising=False)
    args=['--video','missing.mp4','--out',str(tmp_path/'new')]
    parsed=c1.cli(args)
    assert not parsed.gemini
    assert not parsed.small_swimmers
    assert parsed.precision=='fp32' and parsed.batch_size==4 and not parsed.no_tile_prune
    assert c1.cli(args+['--small-swimmers']).small_swimmers
    custom=c1.cli(args+['--precision','fp16','--batch-size','8','--no-tile-prune'])
    assert custom.precision=='fp16' and custom.batch_size==8 and custom.no_tile_prune
    for opts in [['--gemini'],['--max-reviews','0'],['--step','0'],['--batch-size','0'],['--precision','bf16'],['--out',str(tmp_path)]]:
        with pytest.raises(SystemExit):c1.cli(args+opts)

def test_filter_water_tiles_prunes_land_and_keeps_margin():
    w,h=1280,720
    bounds=[(0,0,w,h),*tile_grid(w,h,576,.2)]
    assert filter_water_tiles(bounds,w,h,None)==bounds
    # Water strictly in the bottom-right region (y >= 500, x >= 650), outside (0,0,576,576)+40px margin
    water=[[650,500],[1279,500],[1279,719],[650,719]]
    kept=filter_water_tiles(bounds,w,h,water,margin_px=40)
    assert kept[0]==(0,0,w,h)
    assert len(kept)<len(bounds)
    assert (0,0,576,576) not in kept
    synthetic=[(0,0,w,h),(0,0,300,300),(660,520,900,700),(635,470,645,490)]
    pruned=filter_water_tiles(synthetic,w,h,water,margin_px=20)
    assert (0,0,w,h) in pruned
    assert (660,520,900,700) in pruned
    assert (635,470,645,490) in pruned  # within 20px of x=650, y=500
    assert (0,0,300,300) not in pruned

def test_small_swimmer_continuation():
    meta=dict(width=1280,height=720,num_frames=16,fps=8)
    water=[[0,0],[1279,0],[1279,719],[0,719]]
    def box(score,x=200):
        return dict(bbox_xyxy=[x,350,x+12,365],score=score,class_name='swimmer',class_id=0)
    p=c1.SMALL_SWIMMERS
    weak=(p.high_thresh+p.score_thr)/2
    monitor=c1.Monitor(meta,water,None,p)
    for i in range(3):
        monitor.step(i,i/8,[box(.4)])
    fused,_=monitor.step(3,3/8,[box(weak),box(weak,500),box(p.score_thr-.01,800)])
    assert len(fused)==2
    assert monitor.tracker.count==1
    assert monitor.tracker.active[0].obs[-1]['matched_stage']=='low'
    original=c1.Monitor(meta,water,None)
    assert original.args.water_score_thr==.15 and original.tracker.cfg.high_thresh==.20
    assert original.step(0,0,[box(.14)])[0]==[]

def test_small_swimmers_is_opt_in_and_keeps_weak_matches(tmp_path):
    args=['--video','test.mp4','--out',str(tmp_path/'out')]
    assert not c1.cli(args).small_swimmers
    opts=c1.cli(args+['--small-swimmers'])
    assert opts.small_swimmers and not opts.gemini and opts.water is None
    meta=dict(width=320,height=180,fps=8,num_frames=10)
    water=[[0,0],[319,0],[319,179],[0,179]]
    small=c1.Monitor(meta,water,None,small_swimmers=opts.small_swimmers)
    normal=c1.Monitor(meta,water,None)
    assert (normal.args.water_score_thr,normal.args.center_dist_px)==(.15,18.)
    assert (normal.tracker.cfg.high_thresh,normal.tracker.cfg.low_thresh)==(.20,.12)
    assert (small.args.water_score_thr,small.args.center_dist_px)==(.09,12.)
    assert (small.tracker.cfg.high_thresh,small.tracker.cfg.low_thresh)==(.11,.09)
    # Three hits confirm a track. A weak fourth observation can then keep it alive.
    for i,score in enumerate([.11,.11,.11,.09]):
        boxes=[dict(bbox_xyxy=[95,65,105,75],score=score)]
        assert normal.step(i,i/8,boxes)[0]==[]
        assert len(small.step(i,i/8,boxes)[0])==1
    tracks=small.tracker.snapshot_tracks()
    assert len(tracks)==1 and tracks[0]['observations'][-1]['is_observed']
    assert small.step(4,.5,[dict(bbox_xyxy=[95,65,105,75],score=.089)])[0]==[]

@pytest.mark.parametrize('return_size,expected_ids', [((22,13),[1,2]), ((8,8),[1])])
def test_small_swimmer_reappears_after_23_missing_frames(return_size,expected_ids):
    meta=dict(width=320,height=180,fps=8,num_frames=80,filename='dive.mp4',path='dive.mp4')
    water=[[0,0],[319,0],[319,179],[0,179]]
    monitor=c1.Monitor(meta,water,None,small_swimmers=True)
    for i in range(80):
        boxes=[]
        if 27<=i<=36 or i>=60:
            w,h=(8,8) if i<=36 else return_size
            boxes=[dict(bbox_xyxy=[100,70,100+w,70+h],score=.09 if i==36 else .14)]
        monitor.step(i,i/8,boxes)
        if i in (63,79):  # first confirmed return and a later snapshot
            tracks=monitor.tracks['tracks']
            assert [t['track_id'] for t in tracks]==expected_ids
            assert sum(t['total_hits'] for t in tracks)==10+i-59

@pytest.mark.parametrize('extra',[[],['--small-swimmers']])
def test_empty_scene_keeps_every_frame(tmp_path,monkeypatch,extra):
    vid=tmp_path/'test.avi'
    writer=cv2.VideoWriter(str(vid),cv2.VideoWriter_fourcc(*'MJPG'),24,(320,180))
    for _ in range(30):writer.write(np.zeros((180,320,3),np.uint8))
    writer.release()
    roi=tmp_path/'poly.json'
    roi.write_text(json.dumps({'polygon':[[0,0],[319,0],[319,179],[0,179]]}))
    dest=tmp_path/'out'
    args=c1.cli(['--video',str(vid),'--water',str(roi),'--out',str(dest),*extra])
    monkeypatch.setattr(c1,'review',lambda *a:pytest.fail('Unexpected API request'))
    data=c1.run(args,dict(raw=[[]]*10,indices=list(range(0,30,3))))
    assert data['api_requests']==data['pending']==0
    assert data['frames']==10 and data['alerts']==data['displayed']==[]
    assert data['water_method']=='provided'
    assert data['detection_profile']==(
        dict(score_thr=.09,high_thresh=.11,low_thresh=.09,center_dist_px=12.) if extra else
        dict(score_thr=.15,high_thresh=.20,low_thresh=.12,center_dist_px=18.))
    cap=cv2.VideoCapture(str(dest/'monitor.mp4'))
    assert int(cap.get(7))==10 and cap.get(5)==pytest.approx(8)
    cap.release()

@pytest.mark.parametrize('status',['parsed','error'])
def test_partial_vote_is_never_a_confirmed_alert(tmp_path,monkeypatch,status):
    class Stub:
        def __init__(self,**kw):assert kw['confirm_alert_votes']==3 and kw['max_retries']==0
        def http_transport(self,*a):return {}
        def verify(self,**kw):
            self.transport('unused',{},1)
            c1.write(tmp_path/'vlm_verifier_result.json',dict(status='parsed',final_label='drowning_suspect',
                          vote_summary=dict(vote_statuses=['parsed',status])))
    monkeypatch.setattr(c1,'VlmRoiVerifier',Stub)
    response=c1.review({},tmp_path/'roi_meta.json',720)
    assert (response['label']=='drowning_suspect')==(status=='parsed')
