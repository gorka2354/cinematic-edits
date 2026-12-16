#!/usr/bin/env python3
"""Suggest music accents at source times. These are listening marks, not cut commands."""
import argparse
import csv
import json
from pathlib import Path
import math
import subprocess as sp
import sys
import numpy as np


def samples(p, start, duration, rate=24000):
    a = sp.run(['ffmpeg', '-v', 'error', '-nostdin', '-xerror', '-ss', str(start),
                '-protocol_whitelist', 'file,pipe', '-i', str(Path(p).resolve(strict=True)),
                '-t', str(duration), '-map', '0:a:0', '-vn', '-sn', '-ar', str(rate), '-ac', '1',
                '-f', 'f32le', 'pipe:1'], capture_output=True, creationflags=getattr(sp, 'CREATE_NO_WINDOW', 0))
    if a.returncode:
        raise RuntimeError(a.stderr.decode('utf-8', 'replace')[-250:])
    return np.frombuffer(a.stdout, '<f4')


def analyze(x, fps, bpm=None, first=None):
    if len(x) < 24000 or np.max(np.abs(x)) < 1e-5:
        raise ValueError('Need at least one second of audible sound')
    size, hop = 1200, 96
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(x, size//2), size)[::hop]
    bands = [(2, 9), (9, 22), (22, 126), (126, 400), (400, 571)]
    out = []
    for i in range(0, len(windows), 400):
        fft = abs(np.fft.rfft(windows[i:i+400] * np.hanning(size)))
        out.append(np.stack([np.sqrt((fft[:, a:b]**2).sum(axis=1)) for a,b in bands], axis=1))
    peak = np.concatenate(out)
    peak /= np.maximum(1e-5, np.percentile(peak, 97, axis=0))
    delta = np.diff(np.log1p(np.minimum(peak, 2.5)), axis=0, prepend=0)
    flux = np.maximum(0, delta).sum(axis=1)
    flux[:5] = 0
    flux[-5:] = 0
    hits = np.flatnonzero((flux >= np.roll(flux, -1)) & (flux > np.roll(flux, 1)))
    hits = hits[flux[hits] > max(0.007, np.percentile(flux, 85))]
    order = hits[np.argsort(-flux[hits])]
    chosen = []
    occupied = np.zeros(len(flux), bool)
    for i in order:
        if not occupied[i]:
            chosen.append(i)
            occupied[max(i-14,0):i+15] = True
    if len(chosen) < 3:
        raise ValueError('No dependable attacks. Use manual marks for this section')
    indices = np.array(sorted(chosen))
    times = indices * hop / 24000
    weights = flux[indices]
    fields = ['bass','low-mid','mid','high','air']
    marks = [dict(t=round(float(t), 4), frame=round(t * fps), weight=round(float(flux[i]/weights.max()), 3),
                  band=fields[int(np.argmax(delta[i]))]) for i,t in zip(indices,times)]
    # Compare simple regular grids. Return alternatives so a syncopated phrase
    # or a half-time beat can be resolved by listening instead of a hard choice.
    rates = np.arange(60., 181., .1)
    def resonance(b):
        return np.sum(weights * np.exp(2j*np.pi*b/60*times)) / weights.sum()
    z = np.array([resonance(b) for b in rates])
    choices = []
    for j in np.argsort(-abs(z)):
        candidate = float(rates[j])
        if all(abs(candidate - old['bpm']) >= 4 for old in choices):
            choices.append(dict(bpm=round(candidate, 1), periodicity=round(float(abs(z[j])), 3)))
        if len(choices) == 3:
            break
    if bpm is None:
        bpm = choices[0]['bpm']
    step = 60./bpm
    phase = (np.angle(resonance(bpm))/(2.*np.pi)*step) % step if first is None else first
    grid = []
    for t in np.arange(phase, len(x)/24000, step):
        j = int(np.argmin(abs(times-t)))
        aligned = float(times[j]) if abs(times[j]-t) < min(.09,step*.21) else None
        grid.append(dict(t=round(float(t),4), frame=round(t*fps),
                         nearby_attack=None if aligned is None else round(aligned,4)))
    return dict(candidates=choices, bpm=bpm, grid=grid, attacks=marks)


def tick_grid(x, fps, bpm, first, start, cuts=None):
    """Look for distinct high-frequency peaks near a known pulse in a 48 kHz mix."""
    duration = len(x)/48000
    if first >= duration:
        raise ValueError('First tick is outside the decoded audio')
    step = 60./bpm
    radius = min(.080, .25*step)
    size = 384  # 8 ms windows, one measurement per millisecond
    if len(x) < size:
        raise ValueError('Decoded audio is shorter than one tick window')
    # A padded excerpt can create a false click at either cut. Use full windows.
    windows = np.lib.stride_tricks.sliding_window_view(x, size)[::48]
    center_ms = size//(2*48)
    taper = np.hanning(size)
    grid = []
    remaining = set()
    if cuts is not None:
        with Path(cuts).open(encoding='utf-8-sig', newline='') as f:
            reader = csv.DictReader(f)
            if 'out_start' not in (reader.fieldnames or []):
                raise ValueError('Expected an out_start column in the cuts CSV')
            for i, row in enumerate(reader, 2):
                try:
                    t = float(row['out_start'])
                except (TypeError, ValueError):
                    raise ValueError(f'Bad cut at CSV line {i}') from None
                if not math.isfinite(t) or t < 0:
                    raise ValueError(f'Bad cut at CSV line {i}')
                if t > 0 and start <= t < start+duration:
                    remaining.add(round(t*fps))
    for t in np.arange(first, duration, step):
        left = max(0, round((t-radius)*1000)-center_ms)
        right = min(len(windows), round((t+radius)*1000)-center_ms+1)
        # 125 Hz per bin. Isolate the bright click from bass and sustained notes.
        band = np.fft.rfft(windows[left:right]*taper)[:, 41:114]
        energy = np.linalg.norm(band, axis=1)
        j = int(np.argmax(energy))
        found = energy[j] > max(.002, 2*np.median(energy))
        peak = (left+j+center_ms)/1000 if found else None
        clock = start+peak if found else None
        mark = dict(t=round(float(t), 6), frame=round(t*fps), nearby_attack=peak,
                    source_frame=round(clock*fps) if found else None)
        if cuts is not None:
            # One cut per click. A missing click cannot consume a cut.
            chosen = None
            if found:
                options = [f for f in remaining if -step/2 <= f/fps-start-t < step/2]
                if options:
                    chosen = min(options, key=lambda f: (abs(f/fps-clock), f))
                    remaining.remove(chosen)
            mark.update(cut_frame=chosen,
                        delta_frames=None if chosen is None else chosen-mark['source_frame'],
                        delta_ms=None if chosen is None else round((chosen/fps-clock)*1000, 3))
        grid.append(mark)
    result = dict(bpm=bpm, grid=grid)
    if cuts is not None:
        result['unmatched_cut_frames'] = sorted(remaining)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('music')
    parser.add_argument('--start', type=float, default=0, help='Start in source seconds')
    parser.add_argument('--duration', type=float, default=45, help='Length of one phrase to analyze in seconds')
    parser.add_argument('--fps', type=float, default=60)
    parser.add_argument('--bpm', type=float, help='Override the estimated pulse')
    parser.add_argument('--first', type=float, help='Known first beat in seconds relative to the selected passage')
    parser.add_argument('--ticks', action='store_true', help='Check a known click pulse with --bpm and --first')
    parser.add_argument('--cuts', help='With --ticks, compare out_start seconds on the full timeline')
    parser.add_argument('--out', required=True)
    opt = parser.parse_args()
    if not (opt.start >= 0 and opt.fps > 0 and opt.duration >= 1 and
            (opt.bpm is None or 0 < opt.bpm <= 600) and (opt.first is None or 0 <= opt.first < opt.duration)):
        parser.error('Invalid time, frame rate or tempo')
    if not all(math.isfinite(x) for x in (opt.start, opt.fps, opt.duration)):
        parser.error('Use finite numbers')
    if opt.cuts and not opt.ticks:
        parser.error('--cuts requires --ticks')
    if opt.ticks and (opt.bpm is None or opt.first is None):
        parser.error('--ticks requires --bpm and --first')
    rate = 48000 if opt.ticks else 24000
    x = samples(opt.music, opt.start, opt.duration, rate)
    if opt.ticks:
        result = tick_grid(x, opt.fps, opt.bpm, opt.first, opt.start, opt.cuts)
        origin = ('t, frame and nearby_attack are relative to the selected passage. '
                  'Source and cut frames are absolute. Positive deltas mean a late cut.')
    else:
        result = analyze(x, opt.fps, opt.bpm, opt.first)
        origin = 'Times and frame indices are relative to the selected passage'
    result.update(source_start_s=opt.start, fps=opt.fps, seconds=len(x)/rate, origin=origin)
    with Path(opt.out).open('x',encoding='utf-8') as f:
        json.dump(result,f,ensure_ascii=False,indent=2)
    if opt.ticks:
        print(sum(m['source_frame'] is not None for m in result['grid']), 'peaks in', len(result['grid']), 'windows')
        if opt.cuts:
            print('Unmatched cut frames', result['unmatched_cut_frames'])
    else:
        print(result['candidates'], len(result['attacks']), 'attacks')
    print('Check the pulse, half/double time and offbeats by ear.')


if __name__ == '__main__':
    try:
        main()
    except (OSError,ValueError,RuntimeError) as e:
        sys.exit(f'error: {e}')
