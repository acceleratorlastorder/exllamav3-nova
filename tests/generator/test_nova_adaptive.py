"""Exercise gating, request boundaries and measured-cost decisions without loading a model."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from exllamav3.generator import nova_draft as nd
from exllamav3.generator.draft_confidence import DraftConfidenceCalibrator
import pytest
pytestmark = pytest.mark.nogpu

class TestAdaptive(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        env=patch.dict(os.environ,XDG_CONFIG_HOME=tmp.name)
        env.start()
        self.addCleanup(env.stop)
        self.g=NS(_nova_copy=True,draft_calibrator=DraftConfidenceCalibrator(.35),
                  draft_recurrent=False,draft_model=NS(caps={}))
        self.j=NS(sequences=[1],embeddings=[])
        self.p=nd.AdaptiveDraft(self.g.draft_calibrator)

    def run_block(self,n=None,success=None,seconds=.02):
        p=self.p
        n=n or p.cap
        for _ in range(p.BLOCK):
            p.observe(n,n if success is None else success,seconds)

    def test_default_toggle_and_isolation(self):
        self.assertIsNone(nd.for_job(self.g,self.j))
        self.assertFalse(nd.marker().parent.exists())
        nd.marker().parent.mkdir()
        nd.marker().touch()
        self.g.draft_calibrator.add_label(-1.0,True)
        p=nd.for_job(self.g,self.j)
        self.assertEqual(p.calibrator.total,1)
        p.calibrator.add_label(-1.0,False)
        p.cap=12
        other=nd.for_job(self.g,self.j)
        self.assertEqual((other.cap,other.calibrator.total,self.g.draft_calibrator.total),(4,1,1))
        nd.marker().unlink()
        self.assertIsNone(nd.for_job(self.g,self.j))
        self.assertEqual(p.cap,12)

    def test_gates(self):
        nd.marker().parent.mkdir()
        nd.marker().touch()
        for obj,attr,value in [(self.j,'embeddings',[1]),(self.j,'sequences',[1,2]),
                               (self.g,'_nova_copy',False),(self.g,'draft_calibrator',None),
                               (self.g,'draft_recurrent',True),(self.g.draft_model,'caps',{'block_draft':True})]:
            with patch.object(obj,attr,value):
                self.assertIsNone(nd.for_job(self.g,self.j))
        with patch.object(Path,'is_file',side_effect=PermissionError):
            self.assertIsNone(nd.for_job(self.g,self.j))

    def test_ramp_and_switch(self):
        for expected in (6,8,10,12,12):
            self.run_block()
            self.assertEqual(self.p.cap,expected)
        for _ in range(10):self.run_block(success=0)
        self.assertEqual(self.p.cap,1)
        for _ in range(5):self.run_block()
        self.assertGreater(self.p.cap,4)

    def test_time_guard(self):
        self.run_block()
        self.assertEqual(self.p.cap,6)
        self.run_block(seconds=.040)
        self.assertEqual(self.p.cap,4)
        self.run_block()
        self.assertEqual(self.p.cap,4)

    def test_no_growth_on_short_confidence(self):
        self.run_block(n=1)
        self.assertEqual(self.p.cap,4)

    def test_copy_exclusion(self):
        for _ in range(30):self.p.observe(15,15,.002)
        self.assertEqual((self.p.copies,self.p.cap,self.p.rounds,self.p.seconds),(30,4,0,0))

if __name__=='__main__':
    unittest.main(verbosity=2)
