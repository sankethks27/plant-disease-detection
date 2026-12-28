"""Offline inference for potato-leaf RGB images and replay of the held-out set."""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps
import tensorflow as tf
from prepare import ROOT,SIZE,CLASS_NAMES
from model import predict
def load_selected(root=ROOT):
    meta=json.loads((root/'models/model_metadata.json').read_text())
    model=tf.keras.models.load_model(root/'models'/f"{meta['selected_model']}.keras")
    return model,meta
def prepare_image(path):
    with Image.open(path) as img:
        return np.asarray(ImageOps.exif_transpose(img).convert('RGB').resize((SIZE,SIZE),Image.Resampling.LANCZOS),dtype=np.uint8)
def classify(path,root=ROOT):
    m,meta=load_selected(root);p=predict(m,prepare_image(path)[None])[0];order=np.argsort(-p,kind='stable')
    return {'file':str(path),'model':meta['selected_model'],'prediction':CLASS_NAMES[order[0]],'scores':[{'class':CLASS_NAMES[i],'probability':float(p[i])} for i in order],
            'warning':'Controlled PlantVillage potato-leaf benchmark only; not a validated field diagnosis or treatment recommendation.'}
def replay(root=ROOT):
    m,meta=load_selected(root);d=np.load(root/'data/processed/potato_leaf_splits.npz')
    p=predict(m,d['x_test']);saved=np.load(root/'reports'/f"{meta['selected_model']}_test_probabilities.npz")['probabilities']
    np.testing.assert_allclose(p,saved,atol=.0003,rtol=.001)
    return {'model':meta['selected_model'],'test_images':len(p),'accuracy':float((p.argmax(1)==d['y_test']).mean()),'max_probability_difference':float(np.abs(p-saved).max()),'replay':'PASS'}
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--image',type=Path);ap.add_argument('--replay',action='store_true');a=ap.parse_args()
    if a.replay:r=replay()
    elif a.image:r=classify(a.image)
    else:ap.error('Use --image PATH or --replay')
    print(json.dumps(r,indent=2))
