"""C1 FP32 water detector. Import only in the GPU worker."""
import os
from dataclasses import replace
import cv2
import numpy as np
import torch
from detector.rfdetr_backend import RfdetrSahiBackend
from detector.yolo_backend import tile_grid,is_interior_tile_sliver
from tracker.metrics import hard_nms
from torchvision.transforms.functional import resize
from rfdetr._prediction import core
def grid(w,h):
    return [(0,0,w,h),*tile_grid(w,h,576,.2)]
class Fast:
    def __init__(self,runner,model,batch):
        self.runner=runner
        self.model=model
        self.batch=batch
        self.key=None
    @torch.inference_mode()
    def predict_frame(self,frame):
        h,w=frame.shape[:2]
        if self.key!=(h,w):
            self.bounds=grid(w,h)
            self.host=torch.empty((h,w,3),dtype=torch.uint8,pin_memory=True)
            self.gpu=torch.empty_like(self.host,device='cuda')
            self.parts=[]
            for start in range(0,len(self.bounds),self.batch):
                tile=self.bounds[start:start+self.batch]
                p=core._prepare_batch(self.model._prediction_context,
                    [np.ascontiguousarray(frame[y:v,x:u,::-1]) for x,y,u,v in tile],self.runner.score_thr,None,None,False,None)
                self.parts.append((tile,p))
            ctx=p.context
            self.mean,self.std=core._normalization_tensors(tuple(ctx.means),tuple(ctx.stds),torch.float32,ctx.device)
            self.divisor=torch.tensor(255.,device=ctx.device)
            self.key=(h,w)
        self.host.copy_(torch.from_numpy(frame))
        self.gpu.copy_(self.host,non_blocking=True)
        rgb=self.gpu.permute(2,0,1).flip(0).contiguous().float().div_(self.divisor)
        dets=[]
        for tile,p in self.parts:
            ctx=p.context
            xbatch=torch.stack([resize(rgb[:,y:v,x:u].contiguous(),list(ctx.default_shape),antialias=ctx.antialias)
                                for x,y,u,v in tile]).sub_(self.mean).div_(self.std)
            pred=core._decode_batch(replace(p,batch_tensor=xbatch),ctx.run(xbatch))
            if hasattr(pred,'xyxy'):pred=[pred]
            assert len(pred)==len(tile)
            for row,crop in zip(pred,tile):
                dets.extend(d for d in self.runner._detections(row,crop)
                       if crop==self.bounds[0] or not is_interior_tile_sliver(d['bbox_xyxy'],crop,(w,h)))
        for i,d in enumerate(dets):d['det_id']=i
        return hard_nms(dets,.45,0.)

def init(checkpoint,device,score_thr=.15):
    global instance
    os.environ.pop('GEMINI_API_KEY',None)
    cv2.setNumThreads(1)
    runner=RfdetrSahiBackend(checkpoint,device=device,score_thr=score_thr,allow_classes=['swimmer'])
    if device.startswith('cuda'):
        torch.cuda.set_device(device)
        instance=Fast(runner,runner.model.inference(compile=False,dtype=torch.float32),4)
    else:
        instance=runner

def predict(frame):
    return instance.predict_frame(frame)
