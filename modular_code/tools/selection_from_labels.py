"""Convert a HUMAN-CONFIRMED complete label order to an exact-frame selection."""
import argparse
import json
from pathlib import Path
from kinect_pipeline.storage import write_json

def main():
    ap=argparse.ArgumentParser();ap.add_argument('labels',type=Path);ap.add_argument('out',type=Path)
    ap.add_argument('order',nargs=18)
    args=ap.parse_args();data=json.loads(args.labels.read_text())
    order=[s.upper() for s in args.order]
    if len(set(order))!=18 or set(order)!=set(data['labels_rgb_xy']):
        raise ValueError('Order must contain all 18 labels exactly once')
    if args.out.exists():raise ValueError('Use a new output file')
    write_json(args.out,{'rgb_pixels_xy':[data['labels_rgb_xy'][label] for label in order],
                         'confirmed_label_order':order,'sensor_id':data['sensor_id'],
                         'array_sha256':data['array_sha256'],
                         'order':'sheet1 then sheet2; row Y=0..2, column X=0..2'})

if __name__=='__main__':main()
