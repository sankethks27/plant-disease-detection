"""Integrity, split, model selection, inference, and report reconciliation."""
import sys,unittest,json
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import accuracy_score,f1_score,confusion_matrix
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from verify_sources import verify
from predict import classify,replay,prepare_image,load_selected
from prepare import CLASS_NAMES
class TestProject(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d=np.load(ROOT/'data/processed/potato_leaf_splits.npz');cls.f=pd.read_csv(ROOT/'data/processed/image_manifest.csv.gz')
        cls.meta=json.loads((ROOT/'models/model_metadata.json').read_text());cls.winner=cls.meta['selected_model'];cls.p=np.load(ROOT/'reports'/f'{cls.winner}_test_probabilities.npz')['probabilities']
    def test_original_images(self):
        self.assertEqual(verify()['verified_original_images'],2152)
    def test_image_arrays(self):
        for s,n in [('train',1292),('val',432),('test',428)]:
            self.assertEqual(self.d['x_'+s].shape,(n,96,96,3));self.assertEqual(self.d['x_'+s].dtype,np.uint8);self.assertEqual(set(self.d['y_'+s]),set(range(3)))
        self.assertEqual(len(self.f),2152);self.assertEqual(self.f.class_name.value_counts().to_dict(),{'Early blight':1000,'Late blight':1000,'Healthy':152})
    def test_leaf_split_and_exact_duplicates(self):
        for field in ['leaf_group','split_group','pixel_sha256','resized_sha256']:
            self.assertEqual(int(self.f.groupby(field).split.nunique().max()),1)
        self.assertEqual(self.f.split_group.nunique(),538)
        self.assertEqual(self.f[self.f.split=='test'].split_group.nunique(),107)
    def test_checkpoint_selection(self):
        v=pd.read_csv(ROOT/'reports/validation_metrics.csv').sort_values(['macro_f1','parameters','model'],ascending=[False,True,True])
        self.assertEqual(v.iloc[0].model,self.winner)
        self.assertEqual(set(v.model),{'scratch_cnn','mobilenet_frozen','mobilenet_finetuned'})
        self.assertLess(v.loc[v.model=='mobilenet_frozen','trainable_parameters'].iloc[0],v.loc[v.model=='mobilenet_finetuned','trainable_parameters'].iloc[0])
    def test_pretrained_weights(self):
        import hashlib
        p=ROOT/'models'/self.meta['source_imagenet_weights']
        self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(),self.meta['weights_sha256'])
    def test_predicted_probabilities_and_metrics(self):
        np.testing.assert_allclose(self.p.sum(1),1,atol=1e-5);self.assertTrue(np.isfinite(self.p).all());self.assertEqual(self.p.shape,(428,3))
        y=self.d['y_test'];p=self.p.argmax(1)
        scores=pd.read_csv(ROOT/'reports/test_metrics.csv');row=scores[scores.model==self.winner].iloc[0]
        self.assertAlmostEqual(accuracy_score(y,p),row.accuracy,places=10);self.assertAlmostEqual(f1_score(y,p,average='macro'),row.macro_f1,places=10)
        np.testing.assert_array_equal(confusion_matrix(y,p),pd.read_csv(ROOT/'reports'/f'{self.winner}_confusion_matrix.csv',index_col=0).to_numpy())
    def test_group_metrics(self):
        v=pd.read_csv(ROOT/'reports/selected_leaf_group_predictions.csv')
        self.assertEqual(len(v),107);self.assertEqual(v.images.sum(),428)
        rows=pd.read_csv(ROOT/'reports/leaf_group_test_metrics.csv');row=rows[rows.model==self.winner].iloc[0]
        self.assertAlmostEqual(v.correct.mean(),row.group_accuracy)
    def test_full_replay(self):
        self.assertEqual(replay()['replay'],'PASS')
    def test_real_source_example(self):
        p=ROOT/'examples/class_00.jpg';self.assertEqual(prepare_image(p).shape,(96,96,3))
        result=classify(p);row=pd.read_csv(ROOT/'examples/example_predictions.csv').iloc[0]
        self.assertEqual(result['prediction'],row.predicted_class);self.assertAlmostEqual(result['scores'][0]['probability'],row.confidence,places=4)
    def test_figures_and_predictions(self):
        self.assertEqual(len(list((ROOT/'reports/figures').glob('*.png'))),12)
        self.assertEqual(len(pd.read_csv(ROOT/'reports/test_predictions.csv')),428)
        for key in ['scratch_cnn','mobilenet_frozen','mobilenet_finetuned']:
            self.assertTrue((ROOT/'models'/f'{key}.keras').is_file())
if __name__=='__main__':unittest.main(verbosity=2)
