#!/usr/bin/env python3
"""Rank timed dialogue by similarity to a few verified lines. No automatic names."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from dialogue import MOVIES, run, seconds, stamp


def audio(file, index=None, span=None):
    if file.suffix.lower() not in MOVIES:
        raise ValueError(f'Provide local media, got {file.name}')
    data = json.loads(run('ffprobe', '-v', 'error', '-protocol_whitelist', 'file,pipe',
                          '-show_streams', '-of', 'json', file))
    streams = data['streams']
    tracks = [s for s in streams if s['codec_type'] == 'audio' and (index is None or s['index']==index)]
    if len(tracks) != 1:
        raise ValueError(f'{file.name}: select one absolute audio stream index with --audio')
    track = tracks[0]
    offset = float(track.get('start_time') or 0) - min(float(s.get('start_time') or 0)
             for s in streams if s['codec_type'] in ('audio','video'))
    seek = []
    if span:
        a, b = map(seconds, span)
        if b-a < 1:
            raise ValueError('Use at least one full second of clean reference speech')
        seek = ['-ss', a, '-t', b-a]
    raw = run('ffmpeg', '-xerror', '-v', 'error', '-nostdin', '-protocol_whitelist', 'file,pipe',
              *seek, '-i', file, '-vn', '-sn', '-map', f"0:{track['index']}", '-ar', '16000',
              '-ac', '1', '-f', 'f32le', '-')
    return np.frombuffer(raw, '<f4'), offset


def embedding(extractor, samples):
    if len(samples) < 16000 or np.max(np.abs(samples)) < .0001:
        return None
    stream = extractor.create_stream()
    stream.accept_waveform(sample_rate=16000, waveform=samples)
    stream.input_finished()
    v = np.asarray(extractor.compute(stream), dtype=float)
    size = np.linalg.norm(v)
    return v / size if np.isfinite(size) and size > 1e-8 else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('index')
    parser.add_argument('media', nargs='+', help='Local episodes already indexed as media')
    parser.add_argument('--model', required=True, help='Local sherpa-onnx speaker embedding model')
    parser.add_argument('--reference', action='append', required=True, nargs=3,
                        metavar=('FILE', 'START', 'END'), help='Verified clean voice samples')
    parser.add_argument('--audio', type=int, help='Absolute stream index for all selected files')
    parser.add_argument('--limit', type=int, help='How many candidates to print, default all')
    args = parser.parse_args()
    import sherpa_onnx
    cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
        model=str(Path(args.model).resolve(strict=True)), num_threads=2, provider='cpu')
    if not cfg.validate():
        raise ValueError('Invalid local speaker model')
    extractor = sherpa_onnx.SpeakerEmbeddingExtractor(cfg)
    vectors = []
    for path, a, b in args.reference:
        ref, _ = audio(Path(path).resolve(strict=True), args.audio, (a, b))
        sample = embedding(extractor, ref)
        if sample is None:
            raise ValueError('Empty or short reference')
        vectors.append(sample)
    anchor = np.mean(vectors, axis=0)
    anchor /= np.linalg.norm(anchor)
    # Never open a path taken from the text index. Only read explicitly supplied media.
    inputs = {Path(p).resolve(strict=True): [] for p in args.media}
    with Path(args.index).open(encoding='utf-8-sig') as file:
        for line in file:
            if line.strip():
                cue = json.loads(line)
                p = Path(cue['source'])
                if p in inputs:
                    inputs[p].append(cue)
    ranking = []
    for p, rows in inputs.items():
        if not rows:
            raise ValueError(f'{p.name}: no matching index entries. Index the actual media paths first')
        pcm, offset = audio(p, args.audio)
        for row in rows:
            a, b = seconds(row['start']), seconds(row['end'])
            left, right = [max(0, round((t-offset)*16000)) for t in (a, b)]
            vector = embedding(extractor, pcm[left:right])
            if vector is not None:
                ranking.append((float(anchor @ vector), p, a, b, row['text']))
        del pcm
    if not ranking:
        raise ValueError('No non-silent cues of at least one second')
    print(f'{len(ranking)} candidates. Cosine similarity is not a probability. Verify by ear.', file=sys.stderr)
    for score, path, start, end, text in sorted(ranking, reverse=True)[:args.limit]:
        print(f'{score:.3f}  {path.name}  {stamp(start)}–{stamp(end)}  {text}')


if __name__ == '__main__':
    try:
        main()
    except (OSError, RuntimeError, ValueError, ImportError, KeyError) as e:
        sys.exit(f'error: {e}')
