import unittest
import numpy as np
from PIL import Image
from reid import ROOT, assess, splits, infer, session
from streamlit.testing.v1 import AppTest

class Retrieval(unittest.TestCase):
    def test_exclusion(self):
        r=[("",0,1),("",1,1),("",0,2),("",1,2)]
        self.assertEqual(assess(np.array([[1.,0],[0,1],[1,0],[0,1]]),r)["mAP"],1)
        with self.assertRaises(ValueError):assess(np.eye(2),r[:2])

    def test_full_onnx(self):
        import json
        expected=json.loads((ROOT/"artifacts/metrics.json").read_text())
        train,val,rows=list(splits(ROOT/"demo"))
        for name,dim in [("baseline",512),("projection",128)]:
            net=session(ROOT/"artifacts"/(name+".onnx"))
            x=np.vstack([infer(net,[Image.open(r[0]) for r in rows[i:i+8]]) for i in range(0,len(rows),8)])
            self.assertEqual(x.shape,(64,dim))
            np.testing.assert_allclose(np.linalg.norm(x,axis=1),1,atol=1e-5)
            actual=assess(x,rows)
            for key in ["rank1","rank5","mAP"]:
                self.assertAlmostEqual(actual[key],expected["test"][name][key],delta=.001)

    def test_app(self):
        t=AppTest.from_file("app.py",default_timeout=60).run()
        self.assertFalse(t.exception)
        self.assertEqual(t.metric[0].value,"48")
        for page in ["Benchmark","Local comparison"]:
            t.radio[0].set_value(page).run()
            self.assertFalse(t.exception)
