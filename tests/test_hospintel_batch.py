import csv
import io
import unittest
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from hospintel import api


class FakeModel:
    def predict_proba(self, frame):
        p = frame['visits'].to_numpy() / 10
        return np.column_stack((1-p, p))


class BatchTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(api.app)
        self.addCleanup(self.client.close)
        for name, value in [('uci', (FakeModel(), 0.2)),
                            ('fields', {'visits': None, 'code': [1, 2]})]:
            mock = patch.object(api, name, return_value=value)
            mock.start()
            self.addCleanup(mock.stop)

    def send(self, text, mime='text/csv'):
        return self.client.post('/api/v1/readmission/batch', content=text,
                                headers={'Content-Type': mime})

    def test_order_bom_threshold(self):
        r = self.send('\ufeffcode,visits\r\n"1",2\r\n2,0')
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json()['results'], [
            dict(record=1, probability=0.2, above_threshold=True),
            dict(record=2, probability=0, above_threshold=False)])

    def test_record_limits(self):
        text = 'visits,code\n' + '1,2\n'*500
        self.assertEqual(len(self.send(text).json()['results']), 500)
        self.assertEqual(self.send(text+'1,1').status_code, 422)

    def test_reject_invalid_records(self):
        for body in ['visits,code\n', 'visits,visits\n1,1', 'visits,code,id\n1,2,3',
                     'visits,code\n1', 'visits,code\n1,1\n2,PRIVATE', b'\xff',
                     'visits,code\n"1,2', 'visits,code\n1.2,1', 'visits,code\nnan,2',
                     'visits,code\n-1,2', 'visits,code\n,1']:
            with self.subTest(body=body):
                r = self.send(body)
                self.assertEqual(r.status_code, 422)
                self.assertNotIn('PRIVATE', r.text)

    def test_size_and_type(self):
        self.assertEqual(self.send('x'*2097153).status_code, 413)
        self.assertEqual(self.send('x', 'text/plain').status_code, 415)


class SavedModelTests(unittest.TestCase):
    @unittest.skipUnless((api.MODELS/'xgboost_final.joblib').exists(), 'Local UCI model required')
    def test_saved_model_batch_matches_single(self):
        with TestClient(api.app) as client:
            path = '/api/v1/readmission'
            spec = client.get(path).json()
            row = {k: v[0] if v else 1 for k, v in spec.items()}
            rows = [row, dict(row, number_inpatient=3)]
            buf = io.StringIO()
            writer = csv.DictWriter(buf, fieldnames=list(spec))
            writer.writeheader()
            writer.writerows(rows)
            response = client.post(path+'/batch', content=buf.getvalue(),
                                   headers={'Content-Type': 'text/csv'})
            self.assertEqual(response.status_code, 200, response.text)
            batch = response.json()
            self.assertEqual(len(batch['results']), 2)
            for record, result in zip(rows, batch['results']):
                single = client.post(path, json=record).json()
                self.assertAlmostEqual(single['probability'], result['probability'], places=6)
                self.assertEqual(single['threshold'], batch['threshold'])
                self.assertEqual(single['above_threshold'], result['above_threshold'])
