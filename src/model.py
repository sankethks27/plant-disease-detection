"""Train scratch CNN and ImageNet MobileNetV2, select only using validation macro F1."""
import os, time, json, hashlib, platform
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix, f1_score, log_loss, precision_score, recall_score
from prepare import ROOT,SEED,SIZE,CLASS_NAMES
BATCH=64
WEIGHTS='mobilenet_v2_imagenet_0.5_96_no_top.h5'
L=tf.keras.layers
def ds(x,y,train=False,weights=None):
    values=(x,y) if weights is None else (x,y,weights[y].astype(np.float32))
    d=tf.data.Dataset.from_tensor_slices(values)
    if train:d=d.shuffle(len(x),seed=SEED,reshuffle_each_iteration=True)
    opt=tf.data.Options();opt.threading.private_threadpool_size=2;opt.threading.max_intra_op_parallelism=1
    return d.batch(BATCH).with_options(opt).prefetch(1)
def predict(m,x):
    return np.concatenate([m(x[i:i+BATCH],training=False).numpy() for i in range(0,len(x),BATCH)])
def augmentation():
    return tf.keras.Sequential([L.RandomFlip('horizontal_and_vertical',seed=SEED),L.RandomRotation(.10,fill_mode='reflect',seed=SEED+1),L.RandomZoom(.08,seed=SEED+2)],name='train_only_augmentation')
def scratch():
    tf.keras.utils.set_random_seed(SEED)
    inp=L.Input((SIZE,SIZE,3),dtype='uint8',name='rgb_pixels')
    x=augmentation()(inp);x=L.Rescaling(1./255)(x)
    for f in [16,32,64]:
        x=L.Conv2D(f,3,strides=2,padding='same',use_bias=False)(x);x=L.BatchNormalization(momentum=.85)(x);x=L.Activation('relu')(x)
        x=L.Conv2D(f,3,padding='same',use_bias=False)(x);x=L.BatchNormalization(momentum=.85)(x);x=L.Activation('relu')(x)
        x=L.MaxPooling2D(2,padding='same')(x)
    x=L.GlobalAveragePooling2D()(x);x=L.Dense(64,activation='relu')(x);x=L.Dropout(.25,seed=SEED)(x)
    return tf.keras.Model(inp,L.Dense(3,activation='softmax',name='class_probabilities')(x),name='scratch_cnn')
def transfer(root=ROOT):
    tf.keras.utils.set_random_seed(SEED)
    base=tf.keras.applications.MobileNetV2(input_shape=(SIZE,SIZE,3),alpha=.5,include_top=False,weights=str(root/'models'/WEIGHTS),name='imagenet_mobilenet_v2')
    base.trainable=False
    inp=L.Input((SIZE,SIZE,3),dtype='uint8',name='rgb_pixels')
    x=augmentation()(inp);x=L.Rescaling(1/127.5,offset=-1,name='mobilenet_preprocess')(x)
    x=base(x,training=False);x=L.GlobalAveragePooling2D()(x);x=L.Dense(64,activation='relu')(x);x=L.Dropout(.25,seed=SEED)(x)
    return tf.keras.Model(inp,L.Dense(3,activation='softmax',name='class_probabilities')(x),name='mobilenet_v2_transfer')
def compile_model(m,lr):
    m.compile(optimizer=tf.keras.optimizers.Adam(lr),loss='sparse_categorical_crossentropy',metrics=['accuracy'])
class MacroF1(tf.keras.callbacks.Callback):
    def __init__(self,x,y):super().__init__();self.x=x;self.y=y
    def on_epoch_end(self,epoch,logs=None):
        val_f1=f1_score(self.y,predict(self.model,self.x).argmax(1),average='macro',labels=range(3))
        logs['val_macro_f1']=val_f1
def scores(name,y,p):
    pred=p.argmax(1); diseased=y!=1;pdiseased=pred!=1
    return {'model':name,'accuracy':accuracy_score(y,pred),'balanced_accuracy':balanced_accuracy_score(y,pred),'macro_f1':f1_score(y,pred,average='macro',labels=range(3)),
            'weighted_f1':f1_score(y,pred,average='weighted'),'macro_precision':precision_score(y,pred,average='macro',zero_division=0),
            'disease_recall':recall_score(diseased,pdiseased,zero_division=0),'healthy_recall':recall_score(~diseased,~pdiseased,zero_division=0),
            'log_loss':log_loss(y,p,labels=range(3))}
def train(root=ROOT,cnn_epochs=10,head_epochs=8,fine_epochs=4):
    d=np.load(root/'data/processed/potato_leaf_splits.npz')
    x,y,xv,yv,xt,yt=[d[k] for k in ['x_train','y_train','x_val','y_val','x_test','y_test']]
    weights=len(y)/(3*np.bincount(y,minlength=3))
    training=ds(x,y,True,weights);validation=ds(xv,yv)
    r=root/'reports';models=root/'models';history=[];rows=[];times={}
    def fit(m,key,epochs,lr):
        compile_model(m,lr);path=models/f'{key}.keras'
        with (models/f'{key}_architecture.txt').open('w', encoding='utf-8') as f:m.summary(print_fn=lambda s:f.write(s+'\n'),expand_nested=True)
        trainable=sum(int(np.prod(w.shape)) for w in m.trainable_weights)
        callbacks=[MacroF1(xv,yv),tf.keras.callbacks.ModelCheckpoint(str(path),monitor='val_macro_f1',mode='max',save_best_only=True),
                   tf.keras.callbacks.EarlyStopping(monitor='val_macro_f1',mode='max',patience=3,start_from_epoch=2),tf.keras.callbacks.TerminateOnNaN()]
        print(f'\nTRAIN {key}: {epochs} maximum epochs, trainable params {trainable}',flush=True)
        start=time.time();h=m.fit(training,validation_data=validation,epochs=epochs,verbose=2,callbacks=callbacks,shuffle=False)
        times[key]=round(time.time()-start,2);tab=pd.DataFrame(h.history).assign(model=key,epoch=np.arange(1,len(h.epoch)+1));history.append(tab)
        best=tf.keras.models.load_model(path); row=scores(key,yv,predict(best,xv));row.update({'parameters':best.count_params(),'trainable_parameters':trainable,'best_epoch':int(tab.loc[tab.val_macro_f1.idxmax(),'epoch'])});rows.append(row)
        print('VALIDATION',row,flush=True)
        return best
    tf.keras.backend.clear_session();fit(scratch(),'scratch_cnn',cnn_epochs,.001)
    tf.keras.backend.clear_session();head=fit(transfer(root),'mobilenet_frozen',head_epochs,.001)
    base=head.get_layer('imagenet_mobilenet_v2');base.trainable=True
    for layer in base.layers:layer.trainable=False
    for layer in base.layers[-25:]:
        if not isinstance(layer,L.BatchNormalization):layer.trainable=True
    fit(head,'mobilenet_finetuned',fine_epochs,.00005)
    val=pd.DataFrame(rows).sort_values(['macro_f1','parameters','model'],ascending=[False,True,True])
    winner=str(val.iloc[0].model)
    pd.concat(history,ignore_index=True).to_csv(r/'training_history.csv',index=False);val.to_csv(r/'validation_metrics.csv',index=False)
    meta={'selected_model':winner,'selection_rule':'max validation macro F1; lower total parameters, then alphabetical name for exact ties','class_names':CLASS_NAMES,
          'input_shape':[SIZE,SIZE,3],'input_dtype':'uint8 RGB; preprocessing and train-only augmentation internal','seed':SEED,'batch_size':BATCH,
          'class_weights':dict(zip(CLASS_NAMES,weights.tolist())),'training_seconds':times,'epoch_limits':{'scratch_cnn':cnn_epochs,'mobilenet_frozen':head_epochs,'mobilenet_finetuned':fine_epochs},
          'source_imagenet_weights':WEIGHTS,'weights_sha256':hashlib.sha256((models/WEIGHTS).read_bytes()).hexdigest(),
          'pretrained_source':'https://storage.googleapis.com/tensorflow/keras-applications/mobilenet_v2/'+ 'mobilenet_v2_weights_tf_dim_ordering_tf_kernels_0.5_96_no_top.h5',
          'tensorflow_version':tf.__version__,'python_version':platform.python_version(),'numpy_version':np.__version__}
    (models/'model_metadata.json').write_text(json.dumps(meta,indent=2));print('SELECTED ON VALIDATION:',winner,flush=True)
    prior=np.bincount(y,minlength=3)/len(y);test_rows=[scores('class_prior',yt,np.broadcast_to(prior,(len(yt),3)))]
    for key in ['scratch_cnn','mobilenet_frozen','mobilenet_finetuned']:
        m=tf.keras.models.load_model(models/f'{key}.keras');p=predict(m,xt);pred=p.argmax(1);test_rows.append(scores(key,yt,p))
        np.savez_compressed(r/f'{key}_test_probabilities.npz',probabilities=p,y_true=yt,test_ids=d['test_ids'])
        pd.DataFrame(classification_report(yt,pred,labels=np.arange(3),target_names=CLASS_NAMES,output_dict=True,zero_division=0)).T.to_csv(r/f'{key}_classification_report.csv')
        pd.DataFrame(confusion_matrix(yt,pred,labels=np.arange(3)),index=CLASS_NAMES,columns=CLASS_NAMES).to_csv(r/f'{key}_confusion_matrix.csv')
        if key==winner:
            frame=pd.read_csv(root/'data/processed/image_manifest.csv.gz').set_index('row_id').loc[d['test_ids']].reset_index()
            out=frame[['row_id','member','leaf_group','split_group','class_name','label_id']].rename(columns={'class_name':'actual_class','label_id':'actual_id'})
            out=out.assign(predicted_id=pred,predicted_class=[CLASS_NAMES[i] for i in pred],confidence=p.max(1),correct=pred==yt)
            for i in range(3):out[f'probability_{i}']=p[:,i]
            out.to_csv(r/'test_predictions.csv',index=False)
            cal=[]
            for i in range(10):
                mask=(np.minimum((p.max(1)*10).astype(int),9)==i)
                if mask.any():cal.append({'lower':i/10,'upper':(i+1)/10,'n':int(mask.sum()),'accuracy':float((pred[mask]==yt[mask]).mean()),'mean_confidence':float(p[mask].max(1).mean())})
            c=pd.DataFrame(cal);c.to_csv(r/'calibration.csv',index=False)
            meta['ece']=float((c.n/len(yt)*(c.accuracy-c.mean_confidence).abs()).sum());meta['mean_test_confidence']=float(p.max(1).mean())
            (models/'model_metadata.json').write_text(json.dumps(meta,indent=2))
    pd.DataFrame(test_rows).to_csv(r/'test_metrics.csv',index=False)
    print(pd.DataFrame(test_rows).to_string(index=False),flush=True)
if __name__=='__main__':train()
