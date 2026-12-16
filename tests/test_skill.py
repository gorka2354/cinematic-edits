from pathlib import Path
import json
import subprocess as sp
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

SCRIPTS = Path(__file__).resolve().parents[1] / 'cinematic-edits' / 'scripts'
sys.path.insert(0,str(SCRIPTS))
import dialogue as lines
import rhythm
import check_edit
import numpy as np


class Dialogue(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.addCleanup(self.temp.cleanup)

    def invoke(self, *args, good=True):
        result = sp.run([sys.executable,'-X','utf8','-B',SCRIPTS/'dialogue.py',*args],
                        capture_output=True,encoding='utf-8',cwd=self.root,
                        creationflags=getattr(sp,'CREATE_NO_WINDOW',0))
        self.assertEqual(result.returncode == 0,good,result.stderr)
        return result.stdout

    def test_index_speaker_and_episode_limits(self):
        (self.root/'сезон').mkdir()
        (self.root/'сезон/E01.srt').write_text(
            '1\n00:00:01,040 --> 00:00:02,000\n[Мира]\nО чём мечтаешь?\n\n'
            '2\n00:00:02,020 --> 00:00:03,150\nРом: Мира, я скучаю.\n\n'
            '3\n00:00:03,300 --> 00:00:04,000\nГород\n',encoding='utf-8-sig')
        (self.root/'сезон/E02.vtt').write_text(
            'WEBVTT\n\n00:04.100 --> 00:05.100\nспит\n\n'
            '00:05.200 --> 00:06.100 align:start\n<v Mira>First light</v>\n\n'
            '00:06.150 --> 00:07.800\n<v Mira>above the bay.</v>',encoding='utf-8')
        self.invoke('index','сезон','--out','idx.jsonl')
        hits = self.invoke('find','idx.jsonl','--speaker','Мира')
        self.assertIn('00:00:01.040',hits)
        self.assertNotIn('я скучаю',hits)
        self.assertIn('E01.srt',self.invoke('find','idx.jsonl','о чем'))
        self.assertIn('00:00:07.800',self.invoke('find','idx.jsonl','light above','--speaker','Mira'))
        self.invoke('find','idx.jsonl','город спит',good=False)
        self.invoke('index','сезон','--out','idx.jsonl',good=False)
        self.assertEqual(len((self.root/'idx.jsonl').read_text(encoding='utf-8').splitlines()),6)

    def test_ass_and_diarized_json(self):
        (self.root/'ep.ass').write_text(
            '[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n'
            'Dialogue: 0,0:00:20.10,0:00:21.09,Default,Lee,0,0,0,,{\\i1}I remember,\\Nyes.\n',
            encoding='utf-8')
        (self.root/'scene.json').write_text(json.dumps({'segments':[
            {'start':3.5,'end':6,'speaker':'SPEAKER_01','text':'My cue.'}]}),encoding='utf-8')
        self.invoke('index','ep.ass','scene.json','--out','a.jsonl')
        self.assertIn('I remember, yes.',self.invoke('find','a.jsonl','--speaker','Lee'))
        self.assertIn('My cue.',self.invoke('find','a.jsonl','--speaker','SPEAKER_01'))
        self.assertEqual(lines.seconds('01:00:00.500'),3600.5)

    def test_language_tracks_and_audio_free_read(self):
        m=self.root/'a.mkv'
        m.touch()
        for code in ('en','ru','ru.forced'):
            (self.root/f'a.{code}.srt').write_text(
               '1\n00:00:00,250 --> 00:00:01,500\n'+code,encoding='utf-8')
        self.assertEqual(lines.collect([self.root]),[m])
        self.assertEqual(lines.sidecar(m,'ru').name,'a.ru.srt')
        self.invoke('index','a.mkv','--lang','ru','--out','idx')
        self.assertEqual(json.loads((self.root/'idx').read_text(encoding='utf-8'))['text'],'ru')

    def test_embedded_subtitles_and_review(self):
        caption = self.root/'cue.srt'
        caption.write_text('1\n00:00:00,370 --> 00:00:01,040\n[Лея] Пора домой.\n',encoding='utf-8')
        movie = self.root/'Серия 3.mp4'
        lines.run('ffmpeg','-v','error','-f','lavfi','-i','color=blue:s=160x90:r=25:d=2',
                  '-f','lavfi','-i','sine=frequency=660:duration=2','-i',caption,
                  '-map','0:v','-map','1:a','-map','2:s','-c:s','mov_text',
                  '-metadata:s:s:0','language=rus',movie)
        self.invoke('index',movie.name,'--lang','ru','--out','idx')
        row=json.loads((self.root/'idx').read_text(encoding='utf-8'))
        self.assertEqual(row['kind'],'embedded/2')
        self.assertEqual(row['speaker'],'Лея')
        self.assertEqual(row['start'],.37)
        self.invoke('clip',movie.name,'0.37','1.04','--pad','.15','--out','review.mp4')
        probe = json.loads(lines.run('ffprobe','-v','error','-of','json','-show_format',
                                     '-show_streams',self.root/'review.mp4'))
        self.assertEqual([x['codec_type'] for x in probe['streams']],['video','audio'])
        self.assertAlmostEqual(float(probe['format']['duration']),.97,delta=.06)
        self.invoke('index',movie.name,'--lang','en','--out','wrong',good=False)
        self.assertFalse((self.root/'wrong').exists())

    def test_separate_speakers_and_untagged(self):
        events=list(lines.parse_text(
            '1\n00:00:00,043 --> 00:00:01,110\n- [Ann] Yes!\n- [Dan] Thanks!\n\n'
            '2\n00:00:02,340 --> 00:00:04,500\nThey called Ann.\n','.srt'))
        self.assertEqual([x['speaker'] for x in events],['Ann','Dan',None])
        with self.assertRaises(ValueError):
            lines.row('00:00:03.450','1.220','backwards')

    def test_episode_offset_after_pause(self):
        class Model:
            @staticmethod
            def transcribe(x,**options):
                class Cue:
                    start=.2
                    end=1
                    text='A line'
                return iter([Cue()]),None
        vad = SimpleNamespace(VadOptions=lambda **kwargs: kwargs,
                              get_speech_timestamps=lambda x, opts: [{'start':480000, 'end':512000}])
        with patch.dict(sys.modules, {'faster_whisper.vad':vad}):
            rows = list(lines.speech(Model(), np.zeros(540000), 'en', .15))
        self.assertAlmostEqual(rows[0]['start'], 30.35)
        self.assertAlmostEqual(rows[0]['end'], 31.15)
        with self.assertRaises(ValueError):
            lines.seconds('NaN')
        self.assertEqual(lines.stamp(61.625),'00:01:01.625')


class Quality(unittest.TestCase):
    def test_round_mask_over_rotated_rectangle(self):
        y, x = np.mgrid[-24:25,-24:25].astype('float32')
        alpha = (x*x+y*y < 20**2).astype('float32')
        u, v = 25+.8*x-.6*y, 12+.6*x+.8*y
        safe, report = check_edit.guard_projection(u, v, alpha, (25,51,3))
        self.assertGreater(report['unsafe_pixels'], 0)
        self.assertLess(report['min_margin_px'], 0)
        self.assertEqual(report['peak_unsafe_alpha'], 1)
        self.assertTrue(np.all(safe[(v<=2)|(v>=22)] == 0))
        self.assertTrue(np.any((safe>0)&(safe<1)))
        self.assertEqual(safe[24,24], 1)
        self.assertTrue(np.all(alpha == (x*x+y*y<20**2)))
        self.assertEqual(check_edit.guard_projection(u,v,safe,(25,51))[1]['unsafe_pixels'], 0)

    def test_projection_sides_transparency_and_invalid_data(self):
        u = np.array([[-1., 0, 5, 10, 15, 20, np.nan]])
        v = np.full_like(u, 10.)
        alpha = np.array([[0, .8, .5, .2, .5, .3, .1]])
        safe, stats = check_edit.guard_projection(u, v, alpha, (21,21), inset=1, feather=4)
        self.assertEqual(stats['unsafe_pixels'], 3)
        self.assertAlmostEqual(stats['peak_unsafe_alpha'], .8)
        np.testing.assert_allclose(safe, [[0,0,.5,.2,.5,0,0]])
        self.assertIsNone(check_edit.guard_projection(u,v,alpha*0,(21,21))[1]['min_margin_px'])
        for bad in (alpha[:,1:], alpha+2, alpha*np.nan):
            with self.assertRaises(ValueError):
                check_edit.guard_projection(u,v,bad,(21,21))
        with self.assertRaises(ValueError):
            check_edit.guard_projection(u,v,alpha,(21,21),feather=0)

    def test_isolated_frame_and_clean_cut(self):
        im = np.zeros((64,64), dtype=np.uint8)
        bad = [im, im+1, im+182, im+4, im+5, im+200, im+189]
        self.assertEqual(list(check_edit.isolated_frames(bad)), [2])
        self.assertEqual(list(check_edit.isolated_frames([im,im+182,im+187])), [])

    def test_a_real_cut_including_a_one_frame_plate(self):
        with tempfile.TemporaryDirectory() as loc:
            local = Path(loc)/'edit.mp4'
            lines.run('ffmpeg','-v','error','-f','lavfi','-i','color=blue:s=180x320:r=30:d=1',
                      '-vf',"drawbox=enable='eq(n,7)':color=white:t=fill",local)
            out = lines.run(sys.executable,'-X','utf8','-B',SCRIPTS/'check_edit.py',local)
            self.assertIn(b'[(7, 0.2333)]',out)


class Rhythm(unittest.TestCase):
    def test_tick_peaks_and_cut_offsets_in_export(self):
        import wave
        rate = 48000
        start = 1.07
        t = np.arange(rate*6)/rate
        # The loud bass pulses are off the click grid. The third click is missing.
        x = .55*np.sin(2*np.pi*88*t)*np.sin(np.pi*t)**8
        for offset in (.53,1.515,3.515):
            j = round((start+offset)*rate)
            x[j:j+144] += .11*np.sin(np.arange(144)*np.pi/3)*np.hanning(144)
        with tempfile.TemporaryDirectory() as loc:
            root = Path(loc)
            src, cuts, out = root/'mix.wav', root/'main.csv', root/'sync.json'
            with wave.open(str(src),'wb') as sound:
                sound.setparams((1,2,rate,0,'NONE',''))
                sound.writeframes((x*32767).astype('<i2').tobytes())
            cuts.write_text('out_start\n0\n1.6\n2.1\n2.6\n3.6\n4.35\n5.4\n',encoding='utf-8-sig')
            lines.run(sys.executable,'-X','utf8','-B',SCRIPTS/'rhythm.py',src,'--start',start,
                      '--duration',4,'--fps',60,'--first',.53,'--ticks','--bpm',60,'--cuts',cuts,'--out',out)
            result = json.loads(out.read_text(encoding='utf-8'))
            marks = result['grid']
            self.assertEqual([m['source_frame'] for m in marks],[96,155,None,275])
            self.assertEqual([m['delta_frames'] for m in marks],[0,1,None,-14])
            self.assertEqual(result['unmatched_cut_frames'],[126,216])
            self.assertAlmostEqual(marks[1]['delta_ms'],14,delta=1)
            self.assertIsNone(marks[2]['nearby_attack'])

    def test_quiet_pulse_and_bad_timing_rows(self):
        x = np.zeros(48000,dtype='float32')
        self.assertIsNone(rhythm.tick_grid(x,60,60,.5,0)['grid'][0]['source_frame'])
        bass = np.cos(2*np.pi*87.5*np.arange(48000)/48000)
        for t in (0., .999):
            self.assertIsNone(rhythm.tick_grid(bass,60,60,t,0)['grid'][0]['source_frame'])
        with tempfile.TemporaryDirectory() as loc:
            f = Path(loc)/'bad.csv'
            for body in ('src_start\n.4','out_start\nnan','out_start\n-.1','out_start\nno'):
                f.write_text(body,encoding='utf-8')
                with self.assertRaises(ValueError):
                    rhythm.tick_grid(x,60,60,.5,0,f)

    def test_click_track(self):
        x=np.zeros(24000*10,dtype='float32')
        pts=np.arange(0.25,9.95,0.5)
        for t in pts:
            i=round(t*24000)
            x[i:i+720]=np.sin(np.arange(720)*.42)*np.exp(-np.arange(720)/190)
        a=rhythm.analyze(x,60)
        self.assertTrue(any(abs(z['bpm']-120)<.4 for z in a['candidates']))
        self.assertTrue(all(min(abs(y['t']-t) for y in a['attacks']) <.025 for t in pts))
        with self.assertRaises(ValueError):
            rhythm.analyze(np.zeros_like(x),60)


if __name__=='__main__':
    unittest.main()
