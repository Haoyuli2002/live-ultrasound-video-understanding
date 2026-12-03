import tempfile
import unittest
from pathlib import Path
import subprocess

from .export_v2 import requested_times, frame_indices, gt_candidate, make_record, extract_video, attach_frames

BIN = Path('/dss/dsshome1/04/ge75vid2/miniconda3/envs/ultrasound/bin')


class ExportTests(unittest.TestCase):
    def test_gt_normal_forced_and_invalid(self):
        self.assertEqual(gt_candidate({'action':'ANSWER','prediction':'a','forced_answer':'a'}), ('a',False,'gt_normal'))
        self.assertEqual(gt_candidate({'action':'WAIT','prediction':'reason','forced_answer':'b'}), ('b',True,'gt_forced'))
        with self.assertRaises(ValueError):gt_candidate({'action':'invalid'})
        with self.assertRaises(ValueError):gt_candidate({'action':'WAIT','forced_answer':None})

    def test_causal_frames_and_blind_wait(self):
        task=dict(task_id='t',video_id='v',query_time=3,answer_time=9,question='Compare the views.',
                  reference_answer='future conclusion',qa_type='temporal_comparison',response_group='delayed',
                  evidence=[{'time':1},{'time':9}])
        decision=dict(current_time=5,retrieved_events=[dict(available_at_s=4,representative_s=2,sample_seconds=[0,1,2])])
        record=make_record(task,decision,1,'natural_wait','Need the later view',False,set(),False)
        payload=record['judge_input']
        self.assertEqual(set(payload),{'question','query_time','current_time','reason'})
        self.assertLessEqual(max(record['requested_frame_times']),5)
        self.assertNotIn('future conclusion',str(payload))
        self.assertEqual(frame_indices([0.,0.6,1.2,1.8],[0.5,1.,1.7]),[0,1,2])
        decision['retrieved_events'][0]['available_at_s']=6
        with self.assertRaises(ValueError):requested_times(task,decision,True)

    def test_ffmpeg_actual_frame_pts_and_cache(self):
        if not (BIN/'ffmpeg').exists():self.skipTest('ffmpeg unavailable')
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);video=root/'fixture.mkv';assets=root/'assets';assets.mkdir()
            subprocess.run([str(BIN/'ffmpeg'),'-hide_banner','-loglevel','error','-f','lavfi','-i',
                            'testsrc2=size=48x32:rate=2:duration=3','-c:v','ffv1',str(video)],check=True)
            data=extract_video('v',video,[0.1,0.9,1.7],assets,str(BIN/'ffmpeg'),str(BIN/'ffprobe'))
            self.assertEqual([x['pts'] for x in data[1].values()],[0.,0.5,1.5])
            rec=dict(video_id='v',current_time=1.7,requested_frame_times=[0.1,0.9,1.7],answer_source='natural_on_time',judge_input={})
            attach_frames(rec,{'v':data})
            self.assertEqual(len(rec['frames']),3)
            self.assertTrue(all(x['pts']<=1.7 and (assets/x['path']).is_file() for x in rec['frames']))
            self.assertEqual(data,extract_video('v',video,[0.1,0.9,1.7],assets,str(BIN/'ffmpeg'),str(BIN/'ffprobe')))


if __name__=='__main__':unittest.main()
