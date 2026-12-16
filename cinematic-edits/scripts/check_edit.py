#!/usr/bin/env python3
"""Report decoded timing, loudness, holds, black frames and source speeds of a cut."""
import argparse
import csv
import json
import math
import re
import subprocess as sp
import sys
from pathlib import Path
from fractions import Fraction

import numpy as np


def run(cmd):
    p = sp.run(cmd, capture_output=True, creationflags=getattr(sp, 'CREATE_NO_WINDOW',0))
    if p.returncode:
        raise RuntimeError(p.stderr.decode('utf-8','replace')[-480:])
    return p


def check_speed(path):
    # Each row represents one monotonic linear interval, not an averaged shot.
    count = 0
    with Path(path).open(encoding='utf-8-sig',newline='') as f:
        for i,r in enumerate(csv.DictReader(f),2):
            ts = [float(r[k]) for k in ('out_start','out_end','src_start','src_end')]
            if not all(map(math.isfinite,ts)) or min(ts)<0 or ts[1]<=ts[0]:
                raise ValueError(f'Bad time at CSV line {i}')
            rate = (ts[3]-ts[2])/(ts[1]-ts[0])
            change = 'REVERSE' if rate < 0 else 'HOLD' if rate == 0 else 'FAST' if rate>1.001 else ''
            print(f"{ts[0]:7.3f} {ts[1]:7.3f}  {rate:.3f}x {change:7s} {r.get('source','')}")
            count += 1
    if count == 0:
        raise ValueError('No timing rows')


def guard_projection(map_x, map_y, alpha, source_shape, *, inset=2., feather=8.):
    """Report source-edge exposure and return a tapered copy of a 2-D opacity map.

    Coordinates and margins are in source pixels, including after any lens warp.
    source_shape is (height, width[, channels]). Use on every frame before blending.
    """
    h, w = source_shape[:2]
    if min(h, w) <= 0 or not (math.isfinite(inset) and inset >= 0 and
                             math.isfinite(feather) and feather > 0):
        raise ValueError('Invalid source shape, inset or feather')
    x, y, a = (np.asarray(z, dtype=np.float32) for z in (map_x, map_y, alpha))
    if a.ndim != 2 or x.shape != a.shape or y.shape != a.shape:
        raise ValueError('Use equally sized 2-D coordinates and opacity')
    if not np.all((a >= 0) & (a <= 1)):
        raise ValueError('Opacity must be finite and in [0, 1]')
    distance = np.minimum(np.minimum(x, w-1-x), np.minimum(y, h-1-y))
    visible = a > 0
    finite = np.isfinite(distance)
    unsafe = visible & (~finite | (distance <= inset))
    margins = distance[visible & finite]
    report = dict(unsafe_pixels=int(unsafe.sum()),
                  min_margin_px=float(margins.min()) if margins.size else None,
                  peak_unsafe_alpha=float(a[unsafe].max()) if unsafe.any() else 0.)
    distance[~finite] = 0
    t = np.clip((distance-inset)/feather, 0., 1.)
    return a * (t*t*(3-2*t)), report


def isolated_frames(frames):
    """Find a sudden change immediately followed by a return to the same shot."""
    def delta(a, b):
        return float(np.mean(np.abs(a-b)))
    before = previous = None
    for i, current in enumerate(frames):
        current = current.astype(np.int16)
        if before is not None:
            incoming, outgoing = delta(before, previous), delta(previous, current)
            outer = delta(before, current)
            # Review candidates only. A planned strobe can have the same signature.
            if min(incoming, outgoing) > 18 and outer < .56*min(incoming, outgoing):
                yield i-1
        before, previous = previous, current


def check(path):
    local = str(Path(path).resolve(strict=True))
    argv = ['ffprobe','-v','error','-protocol_whitelist','file,pipe','-of','json']
    info = json.loads(run(argv+['-show_streams','-show_format',local]).stdout)
    vids = [s for s in info['streams'] if s['codec_type']=='video' and not s.get('disposition',{}).get('attached_pic')]
    if not vids:
        raise ValueError('No picture track')
    v = vids[0]
    aud = [s for s in info['streams'] if s['codec_type']=='audio']
    print('Picture', {k:v.get(k) for k in ['codec_name','width','height','pix_fmt','color_space',
                                         'avg_frame_rate','start_time','duration']})
    print('Audio', [{k:s.get(k) for k in ['index','codec_name','sample_rate','channels','start_time','duration']} for s in aud])
    frames = json.loads(run(argv+['-select_streams',str(v['index']),'-show_frames',
                                    '-show_entries','frame=best_effort_timestamp_time',local]).stdout)['frames']
    pts = [float(t['best_effort_timestamp_time']) for t in frames if t.get('best_effort_timestamp_time') is not None]
    if not pts or len(pts)!=len(frames) or any(t<=s for s,t in zip(pts,pts[1:])):
        raise ValueError('Check missing or non-monotone picture timestamps')
    print(len(pts),'decoded frames')
    if v.get('avg_frame_rate') not in (None, '0/0','0/1'):
        fps = float(Fraction(v['avg_frame_rate']))
        delta = max(abs((t-pts[0])*fps-i) for i,t in enumerate(pts))
        print('Largest deviation from average-rate grid in frames',round(delta,4))
    if aud and all(s.get('duration') for s in (aud[0],v)):
        print('Audio minus video length (s)',round(float(aud[0]['duration'])-float(v['duration']),5))
    args = ['ffmpeg','-hide_banner','-nostats','-xerror','-nostdin','-threads','6','-filter_threads','3',
            '-protocol_whitelist','file,pipe','-i',local,'-map',f"0:{v['index']}",'-vf',
            'blackdetect=d=0.07:pix_th=0.058:pic_th=0.985,freezedetect=n=-55dB:d=0.20,'
            'scale=64:64:flags=area,format=gray','-fps_mode','passthrough',
            '-c:v','rawvideo','-threads:v','1','-f','rawvideo','pipe:1']
    if aud:
        args += ['-map','0:a:0','-af','ebur128=peak=true:framelog=verbose','-f','null','-']
    result = run(args)
    logs = result.stderr.decode('utf-8','replace')
    tiny = np.frombuffer(result.stdout,np.uint8).reshape(-1,64,64)
    if len(tiny) != len(pts):
        raise ValueError('Decoded frame count changed during preview pass')
    candidates = [(i,round(pts[i]-pts[0],4)) for i in isolated_frames(tiny)]
    print('Single-frame changes to review (frame, time)', candidates)
    events = [t.strip() for t in logs.splitlines() if re.search('black_start|freeze_start|freeze_duration',t)]
    print('Intervals to review',events)
    for line in logs.splitlines():
        if re.search(r'^\s*(I|Peak):',line):
            print(line.strip())
    print('Decode complete. Check the mix and intentional holds manually.')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video')
    parser.add_argument('--timing',help='CSV in seconds, one row per linear source interval')
    opt = parser.parse_args()
    try:
        check(opt.video)
        if opt.timing:
            check_speed(opt.timing)
    except (OSError,RuntimeError,ValueError,KeyError) as e:
        sys.exit(f'error: {e}')
