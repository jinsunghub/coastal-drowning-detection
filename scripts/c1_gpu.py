"""C1 FP32 water detector. Import only in the GPU worker."""
import os
from dataclasses import replace
import cv2
import numpy as np
import torch
from detector.rfdetr_backend import RfdetrSahiBackend
from detector.water_tiles import filter_water_tiles
from detector.yolo_backend import tile_grid,is_interior_tile_sliver
from tracker.metrics import hard_nms
from torchvision.transforms.functional import resize
from rfdetr._prediction import core

PRECISION_DTYPES = {'fp16': torch.float16, 'fp32': torch.float32}

def grid(w,h):
    return [(0,0,w,h),*tile_grid(w,h,576,.2)]
class Fast:
    def __init__(self,runner,model,batch,water_polygon=None,tile_margin_px=40,dtype=torch.float32):
        self.runner=runner
        self.model=model
        self.batch=batch
        self.water_polygon=water_polygon
        self.tile_margin_px=tile_margin_px
        self.dtype=dtype
        self.key=None
    @torch.inference_mode()
    def predict_frame(self,frame):
        h,w=frame.shape[:2]
        if self.key!=(h,w):
            raw_bounds=grid(w,h)
            self.total_tiles=len(raw_bounds)
            self.bounds=filter_water_tiles(raw_bounds,w,h,self.water_polygon,self.tile_margin_px)
            self.host=torch.empty((h,w,3),dtype=torch.uint8,pin_memory=True)
            self.gpu=torch.empty_like(self.host,device='cuda')
            self.parts=[]
            for start in range(0,len(self.bounds),self.batch):
                tile=self.bounds[start:start+self.batch]
                p=core._prepare_batch(self.model._prediction_context,
                    [np.ascontiguousarray(frame[y:v,x:u,::-1]) for x,y,u,v in tile],
                    self.runner.score_thr,None,None,False,None)
                self.parts.append((tile,p))
            ctx=p.context
            self.mean,self.std=core._normalization_tensors(tuple(ctx.means),tuple(ctx.stds),self.dtype,ctx.device)
            self.divisor=torch.tensor(255.,device=ctx.device)
            self.key=(h,w)
        self.host.copy_(torch.from_numpy(frame))
        self.gpu.copy_(self.host,non_blocking=True)
        rgb=self.gpu.permute(2,0,1).flip(0).contiguous().float().div_(self.divisor)
        dets=[]
        for tile,p in self.parts:
            ctx=p.context
            xbatch=torch.stack([resize(rgb[:,y:v,x:u].contiguous(),list(ctx.default_shape),antialias=ctx.antialias)
                                for x,y,u,v in tile]).to(self.dtype).sub_(self.mean).div_(self.std)
            pred=core._decode_batch(replace(p,batch_tensor=xbatch),ctx.run(xbatch))
            if hasattr(pred,'xyxy'):pred=[pred]
            assert len(pred)==len(tile)
            for row,crop in zip(pred,tile):
                dets.extend(d for d in self.runner._detections(row,crop)
                       if crop==self.bounds[0] or not is_interior_tile_sliver(d['bbox_xyxy'],crop,(w,h)))
        for i,d in enumerate(dets):d['det_id']=i
        return hard_nms(dets,.45,0.)

def init(checkpoint,device,score_thr=.15,water_polygon=None,precision='fp32',batch_size=4,tile_margin_px=40):
    global instance
    if precision not in PRECISION_DTYPES:
        raise ValueError(f'Unsupported precision: {precision}')
    if batch_size < 1:
        raise ValueError('batch_size must be a positive integer')
    os.environ.pop('GEMINI_API_KEY',None)
    cv2.setNumThreads(1)
    runner=RfdetrSahiBackend(checkpoint,device=device,score_thr=score_thr,allow_classes=['swimmer'],batch_size=batch_size)
    if device.startswith('cuda'):
        torch.cuda.set_device(device)
        dtype=PRECISION_DTYPES[precision]
        instance=Fast(runner,runner.model.inference(compile=False,dtype=dtype),batch_size,
                      water_polygon=water_polygon,tile_margin_px=tile_margin_px,dtype=dtype)
    else:
        instance=runner

def tile_stats():
    if hasattr(instance,'bounds'):
        return dict(total_tiles=instance.total_tiles,active_tiles=len(instance.bounds))
    return None

def predict(frame):
    return instance.predict_frame(frame)
