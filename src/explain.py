"""Grad-CAM using the final spatial MobileNetV2 feature tensor and class logits."""
import json
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from prepare import ROOT,CLASS_NAMES,SIZE
def gradcam(model,image):
    base=model.get_layer('imagenet_mobilenet_v2')
    image=tf.convert_to_tensor(image[None,...],dtype=tf.uint8)
    normalized=model.get_layer('mobilenet_preprocess')(image)
    # Data augmentation is inactive for inference. Use final MobileNet feature map;
    # apply the trained head explicitly to compute the pre-softmax score.
    with tf.GradientTape() as tape:
        fmap=base(normalized,training=False)
        tape.watch(fmap)
        result=fmap
        after=False
        for layer in model.layers:
            if layer is base:after=True;continue
            if not after:continue
            if layer is model.layers[-1]:
                logits=tf.linalg.matmul(result,layer.kernel)+layer.bias
                break
            result=layer(result,training=False) if isinstance(layer,tf.keras.layers.Dropout) else layer(result)
        prob=tf.nn.softmax(logits,axis=-1); cls=int(tf.argmax(prob[0]));score=logits[:,cls]
    grads=tape.gradient(score,fmap)
    weights=tf.reduce_mean(grads,axis=(1,2));cam=tf.nn.relu(tf.reduce_sum(weights[0]*fmap[0],axis=-1))
    cam=cam/(tf.reduce_max(cam)+1e-12);cam=tf.image.resize(cam[None,...,None],(SIZE,SIZE))[0,:,:,0].numpy()
    return cam,cls,float(prob[0,cls])
def main(root=ROOT):
    val=pd.read_csv(root/'reports/validation_metrics.csv');key=val[val.model.str.startswith('mobilenet')].iloc[0].model
    model=tf.keras.models.load_model(root/'models'/f'{key}.keras')
    d=np.load(root/'data/processed/potato_leaf_splits.npz');x=d['x_test'];y=d['y_test']
    probs=np.load(root/'reports'/f'{key}_test_probabilities.npz')['probabilities'];pred=probs.argmax(1)
    ids=[int(np.flatnonzero(y==i)[0]) for i in range(3)]
    if (pred!=y).any():ids.append(int(np.flatnonzero(pred!=y)[0]))
    fig,ax=plt.subplots(2,len(ids),figsize=(3.4*len(ids),6.5),squeeze=False)
    for j,i in enumerate(ids):
        cam,cls,p=gradcam(model,x[i]);assert cls==pred[i]
        ax[0,j].imshow(x[i]);ax[0,j].set_title(f'True: {CLASS_NAMES[y[i]]}\nPred: {CLASS_NAMES[cls]} ({p:.1%})')
        ax[1,j].imshow(x[i]);ax[1,j].imshow(cam,cmap='magma',vmin=0,vmax=1,alpha=.7*cam)
        if cam.max()<1e-7:ax[1,j].set_title('No positive activation',fontsize=10)
        for a in ax[:,j]:a.axis('off')
    fig.suptitle(f'Grad-CAM | {key} | final spatial features',fontsize=16,fontweight='bold')
    fig.text(.5,.02,'Original (top), coarse 3×3 attribution upsampled (bottom). Not a lesion localization or causal proof.',ha='center',fontsize=10)
    fig.tight_layout(rect=[0,.06,1,.95]);fig.savefig(root/'reports/figures/12_gradcam.png',dpi=150,bbox_inches='tight');plt.close(fig)
if __name__=='__main__':main()
