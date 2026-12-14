"""Reproduce an illustrative state timeline from synthetic observations only."""
import argparse
import math
from pathlib import Path
import sys
from functools import lru_cache

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from classifier.beach_states import analyze
from PIL import Image, ImageDraw, ImageFont

N, FPS = 82, 10
W, H = 960, 496
WATER = [[0,250],[1800,250],[1800,600],[0,600]]
MINT, INK, GRAY, RED = '#78f1d1','#0b2829','#a5c8c6','#ff856d'


def observations():
    tracks = []
    for tid in (1,2,3):
        seq = []
        for i in range(N):
            x,y,w,h = {1:(250,350,16,40),2:(700+4*i,480,38,18),3:(1020+2*i,90,16,40)}[tid]
            seen = not (tid==1 and (22<=i<30 or 40<=i<52))
            seq.append(dict(frame_idx=i,timestamp_sec=i/FPS,bbox_xyxy=[x-w/2,y-h/2,x+w/2,y+h/2],
                            center_xy=[x,y],wh=[w,h],is_observed=seen,score=.9 if seen else 0.,
                            matched_stage='high' if seen else 'missed'))
        tracks.append(dict(track_id=tid,observations=seq))
    video = dict(filename='synthetic',width=1800,height=600,fps=FPS,num_frames=N)
    return dict(video=video,tracks=tracks)


@lru_cache(None)
def font(size,bold=False):
    for name in (('segoeuib.ttf','DejaVuSans-Bold.ttf') if bold else ('segoeui.ttf','DejaVuSans.ttf')):
        try:
            return ImageFont.truetype(name,size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def frame(i, data, result):
    im = Image.new('RGB',(W,H),INK)
    d = ImageDraw.Draw(im)
    def label(x,y,s,size=16,c='white',bold=False):
        d.text((x,y),s,fill=c,font=font(size,bold),anchor='lt')
    label(24,20,'COASTAL  /  TRACK MONITOR',18,MINT,True)
    label(516,22,'SYNTHETIC DEMO   /   NO CAMERA FOOTAGE',13,GRAY,True)
    label(877,18,f'{i/FPS:04.1f} s',19,'white',True)
    d.rectangle((0,56,644,386),'#10767b')
    def wave(y,offset,amp=4):
        return [(x,y+amp*math.sin(x/53+offset)) for x in range(645)]
    for y in range(226,383,29):
        d.line(wave(y,y*.27),fill='#19868a',width=2)
    for y,c in [(219,'#41a6a0'),(204,'#a3dcd0'),(196,'#f8f4de'),(185,'#e6d6b2')]:
        d.polygon([(0,56),(644,56)]+wave(y,0)[::-1],fill=c)
    for x in range(0,642,14):
        d.line((x,193,x+7,193),fill='#336e69',width=2)
    label(18,76,'BEACH',14,'#755f43',True)
    label(18,206,'WATER',13,INK,True)
    label(669,82,'TRACKS',14,MINT,True)
    label(870,83,'STATE',13,GRAY,True)
    names = {'on_beach':'LAND','swimming':'SWIM','wading_standing':'WADE','drowning_suspect':'ALERT'}
    for j,(track,raw) in enumerate(zip(result['tracks'],data['tracks'])):
        state = names[track['frame_states'][i]['state']]
        obs = raw['observations'][i]
        seen = obs['is_observed']
        c = RED if state=='ALERT' else ('#f2cb70' if not seen else MINT)
        x,y = obs['center_xy']
        x,y = round(x*.358),round(56+y*.55)
        if seen:
            d.ellipse((x-7,y-7,x+7,y+7),fill=INK,outline='white',width=2)
            if j==1:
                d.line((x-27,y+3,x-9,y),fill='white',width=3)
                d.line((x+9,y,x+24,y-4),fill='white',width=3)
        d.rectangle((x-18,y-18,x+18,y+18),outline=INK,width=4)
        d.rectangle((x-18,y-18,x+18,y+18),outline=c,width=2)
        d.rectangle((x-18,y-44,x+84,y-20),fill=INK)
        label(x-11,y-39,f"0{j+1}   {state}",14,c,True)
        top = 116+j*87
        d.line((669,top,934,top),fill='#315155')
        label(669,top+15,f'ID  0{j+1}',19,'white',True)
        label(852,top+15,state,18,c,True)
        label(669,top+46,'Observed' if seen else 'Observation lost',15,GRAY if seen else '#f2cb70')
    d.line((0,387,W,387),fill='#315155')
    label(24,407,'ID 01   /   EVIDENCE',15,'white',True)
    label(24,446,'Seen',14,MINT)
    label(82,446,'Lost',14,'#f2cb70')
    label(136,446,'Alert',14,RED)
    for j in range(N):
        x = 231+j*8.55
        present = data['tracks'][0]['observations'][j]['is_observed']
        alert = result['tracks'][0]['frame_states'][j]['state']=='drowning_suspect'
        d.rectangle((x,408,x+6,434),fill=(MINT if present else '#f2cb70') if j<=i else '#254647')
        d.rectangle((x,440,x+6,449),fill=RED if j<=i and alert else '#254647')
    for sec in range(9):
        label(230+sec*85.5,459,f'{sec}s',12,GRAY)
    return im


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT/'outputs'/'demo')
    parser.add_argument('--media',action='store_true',help='Also create GIF and H.264 video (needs av)')
    args = parser.parse_args()
    data = observations()
    result = analyze(data,WATER)
    print('Illustrative local rules only:',result['summary'])
    if args.media:
        import av
        args.out.mkdir(parents=True,exist_ok=True)
        gif = []
        with av.open(str(args.out/'demo.mp4'),mode='w') as file:
            stream = file.add_stream('libx264',rate=FPS)
            stream.width,stream.height,stream.pix_fmt = W,H,'yuv420p'
            stream.options = {'crf':'16'}
            for i in range(N):
                im = frame(i,data,result)
                if i==50:
                    im.save(args.out/'poster.png')
                for packet in stream.encode(av.VideoFrame.from_image(im)):
                    file.mux(packet)
                if i%2==0:
                    gif.append(im.resize((768,397),Image.Resampling.LANCZOS))
            for packet in stream.encode():
                file.mux(packet)
        palette = gif[25].quantize(96)
        encoded = [im.quantize(palette=palette,dither=Image.Dither.NONE) for im in gif]
        encoded[0].save(args.out/'demo.gif',save_all=True,append_images=encoded[1:],
                        loop=0,duration=200,optimize=True)


if __name__=='__main__':
    main()
