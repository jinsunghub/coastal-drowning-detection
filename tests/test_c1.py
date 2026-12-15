"""C1 uses a synthetic input, model-free box replay and no external services."""
import json
import sys
from pathlib import Path
import cv2
import pytest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import c1

def test_cli_gates(tmp_path,monkeypatch):
    monkeypatch.delenv('GEMINI_API_KEY',raising=False)
    args=['--video','missing.mp4','--out',str(tmp_path/'new')]
    assert not c1.cli(args).gemini
    for opts in [['--gemini'],['--max-reviews','0'],['--step','0'],['--out',str(tmp_path)]]:
        with pytest.raises(SystemExit):c1.cli(args+opts)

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
    assert data['water_method']=='provided'
    if extra:
        assert data['detection_profile']==dict(score_thr=.09,high_thresh=.11,low_thresh=.09,center_dist_px=12.)
    else:
        assert 'detection_profile' not in data
    assert data['api_requests']==data['pending']==0
    assert data['frames']==10 and data['alerts']==data['displayed']==[]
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
