"""Label visible squares for human identification; does not assume robot axes."""
import argparse
from pathlib import Path
import cv2
import numpy as np
from kinect_pipeline.storage import load_frame, write_json
from kinect_pipeline.calibration import detect_square_center

def main():
    ap=argparse.ArgumentParser();ap.add_argument('frame',type=Path);ap.add_argument('out',type=Path)
    ap.add_argument('--roi',type=int,nargs=4,metavar=('X0','Y0','X1','Y1'),help='Optional native RGB rectangle around both grids')
    args=ap.parse_args();frame=load_frame(args.frame)
    gray=cv2.cvtColor(frame.rgb,cv2.COLOR_RGB2GRAY)
    _,binary=cv2.threshold(gray,0,255,cv2.THRESH_BINARY_INV|cv2.THRESH_OTSU)
    contours,_=cv2.findContours(binary,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    centers=[]
    for cnt in contours:
        area=cv2.contourArea(cnt)
        if not 70<area<500:continue
        x,y,w,h=cv2.boundingRect(cnt)
        if max(w,h)/min(w,h)>1.8:continue
        m=cv2.moments(cnt)
        if m['m00']==0:continue
        click=[m['m10']/m['m00'],m['m01']/m['m00']]
        if args.roi and not (args.roi[0]<click[0]<args.roi[2] and args.roi[1]<click[1]<args.roi[3]):continue
        try:p=detect_square_center(frame.rgb,click)
        except ValueError:continue
        if not any(np.linalg.norm(np.asarray(c)-p)<4 for c in centers):centers.append(p)
    # This diagnostic expects two separated rows of sheets; GUI selection remains general.
    if len(centers)!=18:raise ValueError(f'Expected 18 isolated squares, found {len(centers)}; use select GUI')
    centers=sorted(centers,key=lambda p:p[1]);labels={}
    for prefix,group in [('U',centers[:9]),('L',centers[9:])]:
        group=sorted(group,key=lambda p:p[1])
        for row in range(3):
            for col,p in enumerate(sorted(group[row*3:row*3+3],key=lambda p:p[0])):
                labels[f'{prefix}{row*3+col}']=p
    args.out.mkdir(parents=True,exist_ok=False)
    image=cv2.resize(frame.rgb[...,::-1],(1280,960),interpolation=cv2.INTER_NEAREST)
    for label,p in labels.items():
        xy=tuple(np.rint(np.asarray(p)*2).astype(int))
        cv2.circle(image,xy,4,(0,255,255),-1)
        cv2.putText(image,label,(xy[0]-12,xy[1]-8),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,0,0),3)
        cv2.putText(image,label,(xy[0]-12,xy[1]-8),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,255,255),1)
    cv2.imwrite(str(args.out/'labels.png'),image)
    write_json(args.out/'labels.json',{'labels_rgb_xy':labels,'sensor_id':frame.metadata['sensor_id'],
                                      'array_sha256':frame.metadata['array_sha256']})

if __name__=='__main__':main()
