from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import torch
from fastapi.testclient import TestClient
import api
from networks import ConfigurableMLP,CNN1D,ModalityDropout,simulate_missing_modality
from pipeline import *

class TestMotion(unittest.TestCase):
    def test_examples(self):
        for label in LABELS:
            self.assertEqual(read_window(ROOT/'samples'/(label+'.csv')).shape,(128,6))
    def test_invalid(self):
        for invalid in [np.ones((127,6)), np.full((128,6),np.nan)]:
            with self.assertRaises(ValueError):
                validate(invalid)
    def test_masks(self):
        x=torch.ones(1,6,128)
        for cond,offset in [('missing_acc',0),('missing_gyro',3)]:
            result=simulate_missing_modality(x,cond)
            self.assertEqual(result[:,offset:offset+3].sum(),0)
            self.assertEqual(result.sum(),384)
        self.assertEqual(x.sum(),768)
    def test_api(self):
        torch.set_num_threads(2)
        client=TestClient(api.app)
        raw=read_window(ROOT/'samples/Walking.csv').tolist()
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d)
            path=folder/'har_models.pt'
            with patch.object(api,'CHECKPOINT',path):
                self.assertEqual(client.post('/predict',json={'samples':raw}).status_code,503)
                model=CNN1D(3,128,16)
                torch.save(dict(best_depth=3,best_filters=128,best_kernel=16,best_mlp_depth=1,best_neurons=64,
                    mlp_weights=ConfigurableMLP(1,64).state_dict(),cnn_weights=model.state_dict(),
                    robust_cnn_weights=torch.nn.Sequential(ModalityDropout(),model).state_dict(),
                    train_mean=torch.zeros(6),train_std=torch.ones(6)),path)
                predictor=Predictor(folder)
                with patch.object(api,'get_predictor',return_value=predictor):
                    for cond in CONDITIONS:
                        r=client.post('/predict',json={'samples':raw,'condition':cond})
                        self.assertEqual(r.status_code,200)
                        self.assertEqual(len(r.json()),3)
                        for row in r.json():
                            self.assertIn(row['activity'],LABELS)
                            self.assertTrue(0<=row['score']<=1)
                    self.assertEqual(client.post('/predict',json={'samples':raw[:-1]}).status_code,422)

    @unittest.skipUnless(CHECKPOINT.exists(), "requires original weights")
    def test_original_checkpoint(self):
        client = TestClient(api.app)
        raw = read_window(ROOT/"samples/Walking.csv")
        response = client.post("/predict",json={"samples":raw.tolist(),"condition":"missing_gyro"})
        self.assertEqual([r["activity"] for r in response.json()],["Standing","Standing","Walking"])

    def test_dashboard(self):
        from streamlit.testing.v1 import AppTest
        app=AppTest.from_file(str(ROOT/'app.py'),default_timeout=30).run()
        self.assertFalse(app.exception)
        for i in [1,0,1]:
            app.toggle[i].set_value(not app.toggle[i].value).run()
            self.assertFalse(app.exception)
            self.assertFalse(app.error)
        self.assertTrue(app.warning)
        app.toggle[0].set_value(True).run()
        for option in app.radio[0].options:
            app.radio[0].set_value(option).run()
            self.assertFalse(app.exception)
            self.assertFalse(app.error)

if __name__=='__main__':
    unittest.main()
