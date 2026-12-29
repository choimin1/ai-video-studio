import unittest, tempfile, json, sys, os
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pipeline as p
from fastapi.testclient import TestClient

BASE=Path(__file__).resolve().parents[1]
class PipelineTest(unittest.TestCase):
    def test_timestamp_roundtrip(self):
        self.assertEqual(p.unstamp(p.stamp(65.123)),65.123)
    def test_srt_parse(self):
        self.assertEqual(len(p.parse_srt((BASE/"sample/reference.srt").read_text(),16.1)),4)
    def test_srt_bad_time(self):
        with self.assertRaises(ValueError):p.parse_srt("1\n00:00:00,000 --> 00:00:99,000\nX",10)
    def test_srt_overlap(self):
        with self.assertRaises(ValueError):p.parse_srt("1\n00:00:00,000 --> 00:00:02,000\nX\n\n2\n00:00:01,000 --> 00:00:03,000\nY",5)
    def test_srt_beyond_duration(self):
        with self.assertRaises(ValueError):p.parse_srt("1\n00:00:00,000 --> 00:00:05,000\nX",2)
    def test_vtt_punctuation(self):
        self.assertIn("Hello, world",p.vtt([{"start":0,"end":1.5,"text":"Hello, world"}]))
    def test_wer_exact(self):self.assertEqual(p.wer("one two","One two"),0)
    def test_wer_edit(self):self.assertEqual(p.wer("one two","one three"),.5)
    def test_wer_empty(self):self.assertIsNone(p.wer("","test"))
    def test_cut_matching(self):
        m=p.cut_metrics([4,8,12],[4.25,8,10,12]);self.assertEqual(m["tp"],3);self.assertEqual(m["precision"],.75)
    def test_cut_one_to_one(self):self.assertEqual(p.cut_metrics([4],[3.8,4.1])["tp"],1)
    def test_local_summary(self):
        r=p.local_summary([{"text":"A city awakens"}]);self.assertEqual(r["evidence"],[1]);self.assertEqual(r["api_calls"],0)
    def test_empty_summary(self):self.assertEqual(p.local_summary([])["evidence"],[])
    def test_llm_missing_key(self):
        with patch.dict(os.environ,{"OPENAI_API_KEY":""}):
            with self.assertRaises(ValueError):p.llm_summary([{"text":"test"}])
    def test_llm_bad_evidence(self):
        from io import BytesIO
        body={"status":"completed","output":[{"type":"message","content":[{"type":"output_text","text":json.dumps({"summary":"x","keywords":[],"evidence":[99]})}]}]}
        with patch.dict(os.environ,{"OPENAI_API_KEY":"test"}),patch("urllib.request.urlopen",return_value=BytesIO(json.dumps(body).encode())):
            with self.assertRaises(ValueError):p.llm_summary([{"text":"test"}])
    def test_llm_valid_mock(self):
        from io import BytesIO
        body={"status":"completed","output":[{"type":"message","content":[{"type":"output_text","text":json.dumps({"summary":"x","keywords":["city"],"evidence":[1]})}]}]}
        with patch.dict(os.environ,{"OPENAI_API_KEY":"test"}),patch("urllib.request.urlopen",return_value=BytesIO(json.dumps(body).encode())):
            self.assertEqual(p.llm_summary([{"text":"test"}])["mode"],"llm")
    def test_probe_actual_video(self):
        self.assertTrue(p.probe(BASE/"sample/demo.mp4")["has_audio"])
    def test_actual_scene_detection(self):
        path=BASE/"sample/demo.mp4";d=p.probe(path)["duration"];cuts,_,backend=p.detect(path,d)
        self.assertEqual(p.cut_metrics([4,8,12],cuts[1:])["f1"],1)
        self.assertEqual(backend,"OpenCV")
class APITest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory();os.environ["VIDEO_JOBS_DIR"]=cls.temp.name
        from server import app
        cls.client=TestClient(app)
    @classmethod
    def tearDownClass(cls):cls.temp.cleanup()
    def test_health(self):self.assertTrue(self.client.get("/api/health").json()["ready"])
    def test_job_not_found(self):self.assertEqual(self.client.get("/api/jobs/"+"a"*32).status_code,404)
    def test_extension(self):
        r=self.client.post("/api/jobs",files={"video":("bad.exe",b"x")});self.assertEqual(r.status_code,400)
    def test_missing_srt(self):
        r=self.client.post("/api/jobs",data={"mode":"provided"},files={"video":("a.mp4",b"x")});self.assertEqual(r.status_code,400)
    def test_cross_origin(self):
        r=self.client.post("/api/sample",headers={"Origin":"https://example.org"});self.assertEqual(r.status_code,403)
    def test_invalid_mode(self):self.assertEqual(self.client.post("/api/sample",data={"mode":"fake"}).status_code,400)
    def test_unknown_artifact(self):self.assertEqual(self.client.get("/api/jobs/"+"a"*32+"/files/input.mp4").status_code,404)
    def test_loopback_host(self):self.assertEqual(self.client.get("/api/health",headers={"Host":"evil.example"}).status_code,403)
if __name__=="__main__":unittest.main()
