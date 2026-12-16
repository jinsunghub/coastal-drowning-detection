"""C1 video runner. No network until an explicit --gemini. One worker for RF, three for review."""
import argparse
from collections import deque,defaultdict
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict,dataclass
from datetime import datetime
import hashlib,json,math,os,sys,time
from pathlib import Path

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import beach_fusion
from tracker.auto_water_roi import sample_video,estimate
from tracker.water_roi import load_polygon
from tracker.tiny_tracker import Config,OnlineTracker
from tracker.relink_tracks import relink
from classifier import beach_states
from classifier.verify_beach_alerts import alert_row
from classifier.vlm_verifier import VlmRoiVerifier,MIN_BOARD_DOWNGRADE_DIAG_PX
from c1_media import build_roi_from_memory
from action_scorer import ActionGate, ActionSample, NoOpActionScorer, load_scorer

MODEL='seadronessee_rfdetr_medium.pth'
SHA='7cde3dff50f2ea3eec5289308d8de03c5b73852676f365b6f691e3ba3fcae8d1'
clock=time.perf_counter

@dataclass(frozen=True)
class DetectionProfile:
    score_thr: float = .15
    high_thresh: float = .20
    low_thresh: float = .12
    center_dist_px: float = 18.

DEFAULT = DetectionProfile()
# Weak detections can maintain a confirmed track but cannot start one.
SMALL_SWIMMERS = DetectionProfile(score_thr=.09,high_thresh=.11,
                                  low_thresh=.09,center_dist_px=12.)

def write(p,data):
    tmp=p.with_suffix('.part')
    tmp.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False),encoding='utf8')
    tmp.replace(p)

def cli(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--video',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--weights',type=Path,default=ROOT/'checkpoints')
    p.add_argument('--water',type=Path)
    p.add_argument('--deep-water',type=Path)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--step',type=int,help='Default is nearest integer stride to 8 FPS')
    p.add_argument('--small-swimmers',action='store_true',
                   help='Use RF-DETR settings for distant, crowded swimmers')
    p.add_argument('--precision',choices=('fp16','fp32'),default='fp32',
                   help='CUDA inference precision (default: fp32; fp16 is opt-in for newer GPUs)')
    p.add_argument('--batch-size',type=int,default=4,help='GPU tile batch size')
    p.add_argument('--no-tile-prune',action='store_true',
                   help='Disable water-ROI tile pruning (evaluate all tiles)')
    p.add_argument('--action-scorer',metavar='MODULE:FACTORY',
                   help='Trusted local ActionScorer factory. Disabled by default.')
    p.add_argument('--action-threshold',type=float,default=.5,
                   help='Forward scores at or above this threshold (default: 0.5)')
    p.add_argument('--gemini',action='store_true',help='Upload review clips and context to Gemini. Charges apply.')
    p.add_argument('--max-reviews',type=int,default=32,help='Limit on candidates, up to three votes per candidate.')
    p.add_argument('--no-render',action='store_true')
    args=p.parse_args(argv)
    if args.gemini and not os.getenv('GEMINI_API_KEY','').strip():p.error('Set GEMINI_API_KEY before enabling review')
    if not 0<=args.action_threshold<=1:p.error('Action threshold must be in [0, 1]')
    if args.max_reviews<1 or args.batch_size<1 or (args.step is not None and args.step<1):p.error('Positive limits required')
    if args.out.exists():p.error('Provide a new output path')
    return args

def water_for(path,water=None):
    if water:
        return dict(polygon=load_polygon(water),method='provided',fallback=False)
    samples,base=sample_video(path,16)
    h,w=base.shape[:2]
    poly,ratio,fallback=estimate(samples,w,h,12)
    return dict(polygon=poly,method='automatic',water_area_ratio=float(ratio),fallback=bool(fallback))

def init_gpu(checkpoint,device,score_thr,water_polygon=None,precision='fp32',batch_size=4):
    os.environ.pop('GEMINI_API_KEY',None)
    os.environ.pop('GOOGLE_API_KEY',None)
    import c1_gpu
    c1_gpu.init(checkpoint,device,score_thr,water_polygon=water_polygon,precision=precision,batch_size=batch_size)

def gpu_tile_stats():
    from c1_gpu import tile_stats
    return tile_stats()

def predict(frame):
    from c1_gpu import predict as rf
    return rf(frame)

def review(item,path,height):
    verifier=VlmRoiVerifier(policy='video_judge',media_mode='video',confirm_alert_votes=3,max_retries=0,
        min_video_downgrade_diag_px=32*height/1080,max_video_downgrade_risk=.20,
        min_board_downgrade_diag_px=MIN_BOARD_DOWNGRADE_DIAG_PX*height/1080)
    calls=[]
    def send(url,payload,timeout):
        start=clock()
        try:
            data=verifier.http_transport(url,payload,timeout)
            calls.append(dict(ok=True,seconds=clock()-start))
            return data
        except Exception:
            calls.append(dict(ok=False,seconds=clock()-start))
            raise
    verifier.transport=send
    verifier.verify(track=item,roi_meta=path)
    audit=path.parent/'vlm_verifier_result.json'
    if not audit.is_file():return dict(status='incomplete',calls=calls)
    result=json.loads(audit.read_bytes())
    votes=result.get('vote_summary',{}).get('vote_statuses',[result['status']])
    complete=bool(calls and votes) and all(v=='parsed' for v in votes)
    return dict(status='parsed' if complete else 'incomplete',calls=calls,
                label=result.get('final_label') if complete else None)

def _snapshot_candidate_frames(buf,tr,item):
    obs_list=tr['observations']
    if not obs_list:return {}
    peak=item['peak_window']
    offset=max(0,peak['start_frame']-tr['start_frame'])
    end=min(len(obs_list)-1,peak['end_frame']-tr['start_frame'])
    snap={}
    for obs in obs_list[offset:end+1]:
        fidx=obs['frame_idx']
        if fidx not in snap:
            frame=buf.get(fidx)
            if frame is not None:snap[fidx]=frame
    return snap

def _prepare_candidate(frame_snap,tr,item,m,video,path):
    meta=build_roi_from_memory(frame_snap,tr,item,m,video,path)
    write(path/'track.json',item)
    return meta

def _prepare_and_review(frame_snap,tr,item,m,video,path,do_review,height,limit_hit):
    meta=_prepare_candidate(frame_snap,tr,item,m,video,path)
    if do_review:return review(item,meta,height)
    return dict(status='limit' if limit_hit else 'pending',calls=[])

class Monitor:
    def __init__(self,meta,water,deep,profile=DEFAULT,*,small_swimmers=False):
        if small_swimmers:
            profile=SMALL_SWIMMERS
        self.meta=meta
        self.fps=meta['fps']
        self.water,self.deep=water,deep
        self.tracker=OnlineTracker(meta,Config(max_age=max(1,round(self.fps)),
            high_thresh=profile.high_thresh,low_thresh=profile.low_thresh))
        self.state=beach_states.OnlineBeachStateAnalyzer(water,deep_polygon=deep)
        self.args=beach_fusion.default_fusion_args(max_water_specialist_area_ratio=.025,
            water_score_thr=profile.score_thr,center_dist_px=profile.center_dist_px)
        self.edges=beach_fusion.interior_tile_edges(meta['width'],meta['height'])
        self.contour=np.asarray(water,np.float32)
        self.seen=set()

    def step(self,i,ts,boxes,*,sspnet_boxes=None):
        m=self.meta
        sources=[boxes] if sspnet_boxes is None else [boxes,sspnet_boxes]
        fused=beach_fusion.fuse_frame([[]],sources,m['width'],m['height'],self.contour,self.args,edges=self.edges)
        self.tracker.step(i,ts,fused)
        last=i+1==m['num_frames']
        if (i+1)%max(1,round(self.fps)) and not last:return fused,[]
        snap=self.tracker.snapshot_tracks(trim_trailing=True)
        doc=dict(schema_version='1.0',video=dict(m,num_frames=i+1),tracks=snap,
                 source_detections=dict(path='detections.jsonl',model_tag='C1',checkpoint=MODEL),
                 tracker=self.tracker.settings,stats=dict(raw_tracks_count=self.tracker.count,
                 confirmed_tracks_count=len(snap),avg_fps=self.fps,created_at=datetime.now().isoformat()))
        self.tracks=relink(doc,polygon=self.water,shore_buffer_px=30.,video=None)
        lookup={t['track_id']:t for t in self.tracks['tracks']}
        candidates=[]
        for alert,tid,no,trigger in self.state.update_incidents(self.tracks):
            key=f'{tid}_{alert}'
            if key in self.seen or (not last and i<alert+round(self.fps*1.5)):continue
            row=alert_row(lookup[tid],alert,self.fps,5.,1.5,trigger_frame=trigger,incident_idx=no,deep_polygon=self.deep)
            self.seen.add(key)
            candidates.append((key,lookup[tid],row))
        return fused,candidates

def capture(video):
    cap=cv2.VideoCapture(str(video))
    if not cap.isOpened():raise ValueError('Failed to open input video')
    return cap

def render(video,dest,states,indices):
    import av
    from fractions import Fraction
    m=states['video']
    by_frame=defaultdict(list)
    for t in states['tracks']:
        for s in t['frame_states']:by_frame[s['frame_idx']].append((t['track_id'],s))
    cap=capture(video)
    try:
        pos=-1
        with av.open(str(dest),'w',options={'movflags':'+faststart'}) as mux:
            stream=mux.add_stream('libx264',rate=Fraction(m['fps']).limit_denominator(100000))
            stream.width=m['width']+m['width']%2
            stream.height=m['height']+m['height']%2
            stream.pix_fmt='yuv420p'
            stream.options=dict(preset='veryfast',crf='17',threads='2')
            for i,src in enumerate(indices):
                while pos<src:
                    ok,frame=cap.read()
                    if not ok:raise IOError(f'Decoding stopped at {pos+1}')
                    pos+=1
                view=beach_states.annotated(frame,by_frame[i],i/m['fps'],max(11,min(18,m['height']//58)),land_style='full')
                if m['width']%2 or m['height']%2:
                    view=cv2.copyMakeBorder(view,0,m['height']%2,0,m['width']%2,cv2.BORDER_CONSTANT)
                for packet in stream.encode(av.VideoFrame.from_ndarray(view,format='bgr24')):mux.mux(packet)
            for packet in stream.encode():mux.mux(packet)
    finally:cap.release()

def run(args,cache=None,*,action_scorer=None):
    """cache is an internal test hook for rerunning postprocessing with recorded RF boxes."""
    start=clock()
    if args.action_scorer:
        if action_scorer is not None:raise ValueError('Specify only one action scorer')
        action_scorer=load_scorer(args.action_scorer)
    gate=None
    if action_scorer is not None and type(action_scorer) is not NoOpActionScorer:
        gate=ActionGate(action_scorer,args.action_threshold)
    action_results={}
    profile=SMALL_SWIMMERS if args.small_swimmers else DEFAULT
    video=args.video.resolve(strict=True)
    dest=args.out.resolve()
    weight=args.weights.resolve()/MODEL
    if cache is None:
        with weight.open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=SHA:raise ValueError('Unexpected RF-DETR checkpoint')
    dest.mkdir(parents=True,exist_ok=False)
    os.environ.update(YOLO_CONFIG_DIR=str(dest/'config'),HF_HUB_OFFLINE='1',YOLO_OFFLINE='True')
    cv2.setNumThreads(1)
    water=water_for(video,args.water)
    write(dest/'water.json',water)
    deep=load_polygon(args.deep_water) if args.deep_water else None
    if deep:write(dest/'deep.json',dict(polygon=deep))
    jobs={};items={};decisions={}
    with ExitStack() as stack:
        cap=capture(video)
        stack.callback(cap.release)
        fps=cap.get(cv2.CAP_PROP_FPS)
        count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not math.isfinite(fps) or fps<=0 or count<1:raise ValueError('Invalid video metadata')
        step=args.step or max(1,round(fps/8))
        indices=list(range(0,count,step))
        if cache is not None and (cache['indices']!=indices or len(cache['raw'])!=len(indices)):
            raise ValueError('Cached frames do not match source indices')
        h,w=int(cap.get(4)),int(cap.get(3))
        m=dict(width=w,height=h,num_frames=len(indices),fps=fps/step,filename=video.name,path=str(video))
        monitor=Monitor(m,water['polygon'],deep,profile)
        stream=stack.enter_context((dest/'detections.jsonl').open('w',encoding='utf8'))
        reviewer=stack.enter_context(ThreadPoolExecutor(max_workers=3))
        if cache is None:
            import multiprocessing
            gpu_water=None if args.no_tile_prune else water['polygon']
            pool=stack.enter_context(ProcessPoolExecutor(1,initializer=init_gpu,
                                                       initargs=(weight,args.device,profile.score_thr,
                                                                 gpu_water,args.precision,args.batch_size),
                                                       mp_context=multiprocessing.get_context('spawn')))
            pool.submit(predict,np.zeros((h,w,3),np.uint8)).result()
            tstats=pool.submit(gpu_tile_stats).result()
        else:
            tstats=None
        pending=deque()
        # Keep a bounded video window. Use the original frame index if a late relink needs older context.
        class Buffer(dict):
            def get(self,j,default=None):
                if j in self:return self[j]
                if j<0 or j>=len(indices):return default
                cap2=capture(video)
                try:
                    cap2.set(cv2.CAP_PROP_POS_FRAMES,indices[j])
                    ok,im=cap2.read()
                    if not ok:raise IOError('Could not recover review frame')
                    return im
                finally:cap2.release()
        buf=Buffer()
        review_submitted=0
        def consume(i,job):
            nonlocal review_submitted
            raw=job.result() if cache is None else job
            fused,candidates=monitor.step(i,indices[i]/fps,raw)
            stream.write(json.dumps(dict(source=indices[i],raw=raw,fused=fused))+'\n')
            for key,tr,item in candidates:
                path=dest/'rois'/key
                frame_snap=_snapshot_candidate_frames(buf,tr,item)
                items[key]=item
                if gate is not None:
                    # Score in candidate order. Filtered clips consume no external review quota.
                    meta=_prepare_candidate(frame_snap,tr,item,m,video,path)
                    sample=ActionSample(meta.parent/'clip.mp4',meta,item['track_id'],item['first_alert_frame'])
                    result=gate.assess(sample)
                    action_results[key]=result
                    write(path/'action.json',result)
                    if result['status']=='filtered':
                        decisions[key]=dict(status='action_filtered',calls=[])
                        continue
                do_review=args.gemini and review_submitted<args.max_reviews
                if do_review:review_submitted+=1
                if gate is None:
                    jobs[key]=reviewer.submit(
                        _prepare_and_review,frame_snap,tr,item,m,video,path,
                        do_review,h,args.gemini and not do_review,
                    )
                elif do_review:
                    jobs[key]=reviewer.submit(review,item,meta,h)
                else:
                    decisions[key]=dict(status='limit' if args.gemini else 'pending',calls=[])
            buf.pop(i-max(4,math.ceil(10*m['fps'])),None)
        begin=clock()
        for pos in range(count):
            ok,frame=cap.read()
            if not ok:raise IOError(f'Cannot decode source frame {pos}')
            if pos%step:continue
            i=pos//step
            buf[i]=frame
            future=pool.submit(predict,frame) if cache is None else cache['raw'][i]
            pending.append((i,future))
            if len(pending)>4:consume(*pending.popleft())
        while pending:consume(*pending.popleft())
        if not args.gemini:
            for key,f in jobs.items():decisions[key]=f.result()
        local=clock()-begin
        for key,f in jobs.items():
            if key not in decisions:decisions[key]=f.result()
        elapsed=clock()-begin
    write(dest/'tracks.json',monitor.tracks)
    records=[dict(items[k],roi_crops={'dir':f'rois/{k}'}) for k,v in decisions.items() if v['status']=='parsed']
    write(dest/'reviews.json',dict(video=m,tracks=records,decisions=decisions))
    parsed=beach_states.review_incidents(dest/'reviews.json',m)
    result=beach_states.analyze(monitor.tracks,monitor.water,deep_polygon=deep,
        decisions=parsed,alert_gate='vlm_confirm',confirm_delay_sec=max(1.5,count/fps+1))
    write(dest/'states.json',result)
    if not args.no_render:render(video,dest/'monitor.mp4',result,indices)
    summary=dict(frames=len(indices),source_frames=count,source_fps=fps,step=step,sample_fps=m['fps'],
        detection_profile=asdict(profile),precision=args.precision,batch_size=args.batch_size,
        tile_pruning=not args.no_tile_prune,tile_stats=tstats,
        cached=cache is not None,water_method=water['method'],water_fallback=water['fallback'],
        candidates=len(items),reviewed=len(records),pending=len(items)-len(records),
        api_requests=sum(len(v['calls']) for v in decisions.values()),
        alerts=[k for k,v in decisions.items() if v.get('label')=='drowning_suspect'],
        local_s=local,analysis_with_reviews_s=elapsed,wall_with_setup_and_render_s=clock()-start,
        displayed=result['summary']['alert_tracks'])
    if gate is not None:
        filtered=sum(v['status']=='filtered' for v in action_results.values())
        summary['pending']-=filtered
        summary['action']=dict(scorer=type(gate.scorer).__name__,threshold=gate.threshold,
            filtered=filtered,errors=sum(v['status']=='error' for v in action_results.values()))
        write(dest/'action_scores.json',action_results)
    write(dest/'run.json',summary)
    print(json.dumps(summary),flush=True)
    return summary

if __name__=='__main__':run(cli())
