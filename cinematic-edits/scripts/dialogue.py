#!/usr/bin/env python3
"""Build a local dialogue index, find timed lines, and cut a small review clip."""
import argparse
import html
import json
import re
import subprocess as sp
import sys
import unicodedata
from pathlib import Path

MOVIES = {'.mp4', '.mkv', '.mov', '.m4v', '.webm', '.avi', '.ts', '.mp3', '.flac', '.m4a', '.wav'}
SUBS = {'.srt', '.vtt', '.ass', '.ssa'}
TEXT = {'ass', 'ssa', 'subrip', 'mov_text', 'webvtt', 'text'}
CLOCK = r'(?:\d{1,3}:)?\d{2}:\d{2}[,.]\d{1,3}'
CUE = re.compile(r'^(' + CLOCK + r')\s*-->\s*(' + CLOCK + r')')
LANG = {'ru': 'ru', 'rus': 'ru', 'eng': 'en', 'en': 'en', 'spa': 'es', 'es': 'es',
        'deu': 'de', 'ger': 'de', 'de': 'de', 'ita': 'it', 'it': 'it', 'fre': 'fr', 'fra': 'fr', 'fr': 'fr'}


def run(*argv):
    result = sp.run(list(map(str, argv)), stdout=sp.PIPE, stderr=sp.PIPE,
                    creationflags=getattr(sp, 'CREATE_NO_WINDOW', 0))
    if result.returncode:
        raise RuntimeError(f'{argv[0]} failed: ' + result.stderr.decode('utf-8', 'replace')[-350:])
    return result.stdout


def seconds(t):
    parts = str(t).replace(',', '.').strip().split(':')
    if not 1 <= len(parts) <= 3:
        raise ValueError(f'Bad time {t}')
    total = 0.0
    for v in parts:
        total = total * 60 + float(v)
    if not 0 <= total < float('inf'):
        raise ValueError(f'Bad time {t}')
    return total


def stamp(t):
    mm, ms = divmod(round(t * 1000), 60000)
    return f'{mm//60:02}:{mm%60:02}:{ms//1000:02}.{ms%1000:03}'


def norm(t):
    return ' '.join(re.findall(r'\w+', unicodedata.normalize('NFKC', t).casefold().replace('ё', 'е')))


def languages(value):
    v = value.lower().split('-')[0]
    return LANG.get(v, v)


def row(start, end, text, actor=''):
    start, end = seconds(start), seconds(end)
    if end <= start:
        raise ValueError('Non-positive cue duration at ' + stamp(start))
    return dict(start=round(start, 3), end=round(end, 3), text=text.strip(), speaker=actor.strip() or None)


def labelled(text):
    text = re.sub(r'^\s*[-–—]\s*', '', text).strip()
    voice = re.match(r'<v(?:\.[^ >]+)?\s+([^>]+)>', text, re.I)
    t = html.unescape(re.sub(r'<[^>]+>|\{\\[^}]*\}', '', text)).strip()
    if voice:
        return html.unescape(voice[1]), t
    m = re.match(r'^(?:\[([^\]\n]{1,39})\]|([\w][\w .’\'()-]{0,38}):)\s*(.*)$', t)
    if m:
        tag = (m[1] or m[2]).strip()
        if m[1] and (not tag[0].isupper() or not m[3]):
            return '', t
        return tag, m[3].strip()
    return '', t


def parse_text(raw, ext):
    if ext in ('.ass', '.ssa'):
        fields = []
        events = False
        for line in raw.splitlines():
            if line.startswith('['):
                events = line.strip().lower() == '[events]'
            if not events:
                continue
            if line.lower().startswith('format:'):
                fields = [k.strip().lower() for k in line.split(':', 1)[1].split(',')]
            if line.lower().startswith('dialogue:') and fields:
                v = dict(zip(fields, line.split(':', 1)[1].split(',', len(fields)-1)))
                text = v['text'].replace(r'\N', ' ').replace(r'\n', ' ')
                speaker, t = labelled(text)
                if t:
                    yield row(v['start'], v['end'], t, v.get('name') or v.get('actor') or speaker)
        return
    lines = raw.replace('\r\n', '\n').replace('\r', '\n').split('\n')
    for block in re.split(r'\n[ \t]*\n', '\n'.join(lines).strip()):
        body = block.splitlines()
        for i, line in enumerate(body):
            m = CUE.match(line.strip())
            if not m:
                continue
            current = None
            parts = body[i+1:]
            # SDH tracks frequently put a voice label alone above its line.
            if len(parts) > 1 and re.fullmatch(r'\[[^\]]+\]', parts[0].strip()):
                parts = [parts[0] + ' ' + parts[1], *parts[2:]]
            for line in parts:
                # A cue may contain two voices, even without a new timestamp.
                for part in re.split(r'(?=<v[ .])', line.strip()):
                    if not part:
                        continue
                    tag, text = labelled(part)
                    if current and not tag and not re.match(r'^[-–—]\s', part):
                        current['text'] = (current['text'] + ' ' + text).strip()
                    else:
                        if current and current['text']:
                            yield current
                        current = row(m[1], m[2], text, tag)
            if current and current['text']:
                yield current
            break


def subs_file(path):
    raw = path.read_text(encoding='utf-8-sig')
    if path.suffix.lower() == '.json':
        data = json.loads(raw)
        for seg in data['segments']:
            if seg.get('text', '').strip():
                yield row(seg['start'], seg['end'], seg['text'], seg.get('speaker') or '')
    else:
        yield from parse_text(raw, path.suffix.lower())


def sidecar(movie, lang):
    choices = []
    for p in movie.parent.iterdir():
        if not p.is_file() or p.suffix.lower() not in SUBS:
            continue
        if p.stem != movie.stem and not p.stem.startswith(movie.stem + '.'):
            continue
        tails = p.stem[len(movie.stem):].strip('.').split('.')
        known = [languages(t) for t in tails if t and t.lower() not in ('sdh', 'cc', 'hi')]
        if 'forced' in tails or (lang and known and lang not in known):
            continue
        choices.append((0 if lang and lang in known else 1, str(p), p))
    return min(choices)[2] if choices else None


def collect(inputs):
    items = set()
    for arg in inputs:
        p = Path(arg).resolve(strict=True)
        if p.is_file():
            if p.suffix.lower() not in SUBS | MOVIES | {'.json'}:
                raise ValueError(f'Unsupported source {p.name}')
            items.add(p)
        else:
            files = [q for q in p.rglob('*') if q.is_file() and not q.is_symlink()]
            videos = {q for q in files if q.suffix.lower() in MOVIES}
            items.update(videos)
            media = {(v.parent, v.stem) for v in videos}
            for q in files:
                if q.suffix.lower() in SUBS and not any(
                        (q.parent, '.'.join(q.stem.split('.')[:i])) in media
                        for i in range(1, len(q.stem.split('.'))+1)):
                    items.add(q)
    if not items:
        raise ValueError('No media or timed captions')
    return sorted(items)


def cues(p, args, models):
    if p.suffix.lower() not in MOVIES:
        return ('labelled-json' if p.suffix.lower() == '.json' else 'subtitle'), subs_file(p)
    lang = languages(args.lang)
    alt = sidecar(p, lang)
    if alt:
        return 'sidecar/' + alt.name, subs_file(alt)
    streams = json.loads(run('ffprobe', '-v', 'error', '-protocol_whitelist', 'file,pipe',
                             '-show_streams', '-of', 'json', p))['streams']
    candidates = [s for s in streams if s['codec_type'] == 'subtitle' and s['codec_name'] in TEXT
                  and not s.get('disposition', {}).get('forced', 0)]
    if lang:
        candidates = [s for s in candidates if languages(s.get('tags', {}).get('language', '')) == lang]
    if candidates:
        s = candidates[0]
        ext = '.ass' if s['codec_name'] in ('ass','ssa') else '.srt'
        data = run('ffmpeg', '-nostdin', '-v', 'error', '-protocol_whitelist', 'file,pipe', '-i', p,
                   '-map', f"0:{s['index']}", '-f', ext[1:], 'pipe:1').decode('utf-8-sig')
        return 'embedded/' + str(s['index']), parse_text(data, ext)
    if not args.model:
        raise ValueError(f'{p.name} has no matching text subtitles. Select captions or pass --model LOCAL_DIRECTORY')
    audio = [s for s in streams if s['codec_type'] == 'audio']
    if not audio:
        raise ValueError('No audio')
    matching = [s for s in audio if languages(s.get('tags', {}).get('language', '')) == lang]
    if args.audio is None and len(audio) > 1 and len(matching) != 1:
        raise ValueError('Select the intended audio stream by its absolute --audio index')
    track = next((s for s in audio if args.audio == s['index']), None) if args.audio is not None else (matching or audio)[0]
    if not track:
        raise ValueError('Invalid audio stream index')
    if not models:
        from faster_whisper import WhisperModel
        path = Path(args.model).resolve(strict=True)
        if not path.is_dir():
            raise ValueError('Use a local CTranslate2 model directory')
        models.append(WhisperModel(str(path), device='cpu', compute_type='int8',
                                   cpu_threads=args.threads, local_files_only=True))
    import numpy as np
    # Keep one episode in memory. Decode audio only, never the picture track.
    pcm = run('ffmpeg', '-v', 'error', '-xerror', '-nostdin', '-protocol_whitelist', 'file,pipe', '-i', p,
              '-map', f"0:{track['index']}", '-vn', '-sn', '-ac', '1', '-ar', '16000', '-f', 'f32le', '-')
    offset = float(track.get('start_time') or 0) - min(float(s.get('start_time') or 0) for s in streams if s['codec_type'] in ('audio','video'))
    return 'asr/' + str(track['index']), speech(models[0], np.frombuffer(pcm, '<f4'), lang, offset)


def speech(model, pcm, lang, offset):
    from faster_whisper.vad import VadOptions, get_speech_timestamps
    # Keep the original sample positions. A line after a long musical pause
    # must not inherit the end time of the *preceding* conversation.
    spans = get_speech_timestamps(pcm, VadOptions(min_silence_duration_ms=820,
                                  max_speech_duration_s=27, speech_pad_ms=480))
    groups = []
    for span in spans:
        left, right = span['start'], span['end']
        if groups and left - groups[-1][1] <= 16000 and right - groups[-1][0] <= 28*16000:
            groups[-1][1] = right
        else:
            groups.append([left, right])
    for left, right in groups:
        segments, _ = model.transcribe(pcm[left:right], language=lang or None, beam_size=4,
                                       condition_on_previous_text=False, vad_filter=False, word_timestamps=True)
        for seg in segments:
            start = left/16000 + seg.start
            end = min(right/16000, left/16000 + seg.end)
            if seg.text.strip() and end > start:
                yield row(start+offset, end+offset, seg.text)


def build(args):
    out = Path(args.out)
    inputs = collect(args.inputs)
    models = []
    counts = []
    try:
        # Exclusive creation protects existing indexes and original subtitles.
        with out.open('x', encoding='utf-8') as f:
            made = True
            for p in inputs:
                kind, rows = cues(p, args, models)
                n = tagged = 0
                for cue in rows:
                    f.write(json.dumps(dict(source=str(p), kind=kind, **cue), ensure_ascii=False)+'\n')
                    n += 1
                    tagged += int(bool(cue['speaker']))
                if not n:
                    print(f'{p.name}: no speech or cues, skipping', file=sys.stderr)
                    continue
                counts.append(n)
                print(f'{p.name}: {n} cues, {tagged} with labels ({kind})', flush=True)
            if not counts:
                raise ValueError('No timed dialogue in any input')
    except BaseException:
        if 'made' in locals():
            out.unlink(missing_ok=True)
        raise
    print(f'{len(counts)} indexed sources, {sum(counts)} cues')


def search(args):
    words = norm(args.query)
    who = norm(args.speaker)
    if not words and not who:
        raise ValueError('Provide a phrase or --speaker')
    with Path(args.index).open(encoding='utf-8-sig') as f:
        rows = [json.loads(t) for t in f if t.strip()]
    results = 0
    for i, first in enumerate(rows):
        if who and norm(first['speaker'] or '') != who:
            continue
        last = first
        quote = first['text']
        n = i
        while True:
            if not words or (' '+words+' ') in (' '+norm(quote)+' '):
                if n > i and (' '+words+' ') in (' '+norm(' '.join(t['text'] for t in rows[i+1:n+1]))+' '):
                    break
                label = first['speaker'] if first['speaker'] == last['speaker'] else None
                print(f"{first['source']}  {stamp(first['start'])}–{stamp(last['end'])}  [{label or '?'}] {quote}")
                results += 1
                break
            n += 1
            if n >= len(rows) or n-i > len(words.split()):
                break
            nxt = rows[n]
            if (nxt['source'] != first['source'] or (nxt['speaker'] != first['speaker'] and (who or nxt['speaker']))
                    or not -0.02 <= nxt['start']-last['end'] <= 1.0):
                break
            quote += ' ' + nxt['text']
            last = nxt
        if args.limit and results >= args.limit:
            break
    if not results:
        print('No matches. The speaker filter checks labels only. ASR without diarization has none.', file=sys.stderr)
        return 1


def clip(args):
    src = Path(args.source).resolve(strict=True)
    if src.suffix.lower() not in MOVIES:
        raise ValueError('Use the corresponding media file, not the subtitle file')
    start, end = seconds(args.start), seconds(args.end)
    if end <= start or args.pad < 0:
        raise ValueError('Check start, end and padding')
    pos = max(0, start-args.pad)
    run('ffmpeg', '-nostdin', '-v', 'error', '-xerror', '-n', '-ss', pos, '-protocol_whitelist', 'file,pipe',
        '-i', src, '-t', end+args.pad-pos, '-map', '0:v:0', '-map', '0:a:0?' if args.audio is None else f'0:{args.audio}',
        '-c:v', 'libx264', '-preset', 'fast', '-threads', '6', '-crf', '17', '-pix_fmt', 'yuv420p',
        '-c:a', 'aac', '-b:a', '224k', '-movflags', '+faststart', Path(args.out).absolute())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='operation', required=True)
    p = modes.add_parser('index', help='Read timed text first, optionally transcribe missing captions locally')
    p.add_argument('inputs', nargs='+')
    p.add_argument('--out', required=True)
    p.add_argument('--lang', default='', help='Preferred language e.g. en or ru')
    p.add_argument('--model', help='Optional local faster-whisper model directory')
    p.add_argument('--audio', type=int, help='Absolute ffprobe stream index for speech')
    p.add_argument('--threads', type=int, default=5)
    p.set_defaults(fn=build)
    p = modes.add_parser('find', help='Search normalized whole words, also across consecutive cues')
    p.add_argument('index')
    p.add_argument('query', nargs='?', default='')
    p.add_argument('--speaker', default='')
    p.add_argument('--limit', type=int)
    p.set_defaults(fn=search)
    p = modes.add_parser('clip', help='Export a review MP4, including a little space on each side')
    p.add_argument('source')
    p.add_argument('start')
    p.add_argument('end')
    p.add_argument('--out', required=True)
    p.add_argument('--pad', type=float, default=0.6)
    p.add_argument('--audio', type=int)
    p.set_defaults(fn=clip)
    args = parser.parse_args()
    return args.fn(args)


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (OSError, ValueError, ImportError, RuntimeError, KeyError) as exc:
        sys.exit(f'error: {exc}')
