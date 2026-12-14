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

def test_empty_scene_keeps_every_frame(tmp_path,monkeypatch):
    vid=tmp_path/'test.avi'
    writer=cv2.VideoWriter(str(vid),cv2.VideoWriter_fourcc(*'MJPG'),24,(320,180))
    for _ in range(30):writer.write(np.zeros((180,320,3),np.uint8))
    writer.release()
    roi=tmp_path/'poly.json'
    roi.write_text(json.dumps({'polygon':[[0,0],[319,0],[319,179],[0,179]]}))
    dest=tmp_path/'out'
    args=c1.cli(['--video',str(vid),'--water',str(roi),'--out',str(dest)])
    monkeypatch.setattr(c1,'review',lambda *a:pytest.fail('Unexpected API request'))
    data=c1.run(args,dict(raw=[[]]*10,indices=list(range(0,30,3))))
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
