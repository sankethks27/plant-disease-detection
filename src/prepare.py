"""Integrity-checked original leaf images, leaf-disjoint splits, and RGB arrays."""
from pathlib import Path
import io, hashlib, json, zipfile
import numpy as np
import pandas as pd
from PIL import Image,ImageOps
from sklearn.model_selection import StratifiedGroupKFold
ROOT=Path(__file__).resolve().parents[1]
SEED=42; SIZE=96
CLASS_NAMES=['Early blight','Healthy','Late blight']
ORIGINAL_LABELS=['Potato___Early_blight','Potato___healthy','Potato___Late_blight']

def prepare(root=ROOT):
    orig=root/'data/original';processed=root/'data/processed';processed.mkdir(exist_ok=True)
    source=orig/'PlantVillage_Potato_Original_Color.zip'; mp=json.loads((orig/'leaf-map.json').read_text())
    expected={k for k,v in mp.items() if any(i.startswith('Potato___') for i in v)}
    with zipfile.ZipFile(source) as z:
        assert z.testzip() is None
        selected=json.loads(z.read('source_documentation/selected_members.json'))
        assert len(selected)==len(expected)==2152 and set(v['leaf_map_key'] for v in selected)==expected
        records=[]; images=[]
        for r in sorted(selected,key=lambda a:a['member']):
            raw=z.read(r['member']);assert hashlib.sha256(raw).hexdigest()==r['sha256']
            image=ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert('RGB')
            a=np.asarray(image); x=np.asarray(image.resize((SIZE,SIZE),Image.Resampling.LANCZOS),dtype=np.uint8)
            label=ORIGINAL_LABELS.index(r['original_label']);groups=[g for g in mp[r['leaf_map_key']] if g.startswith(r['original_label']+':::')]
            assert groups
            records.append({**r,'label_id':label,'class_name':CLASS_NAMES[label],'width':image.width,'height':image.height,
                      'pixel_sha256':hashlib.sha256(a.tobytes()).hexdigest(),'resized_sha256':hashlib.sha256(x.tobytes()).hexdigest(),
                      'leaf_group':';'.join(groups),'mean_r':x[:,:,0].mean(),'mean_g':x[:,:,1].mean(),'mean_b':x[:,:,2].mean()})
            images.append(x)
    frame=pd.DataFrame(records);x=np.stack(images);y=frame.label_id.to_numpy(np.int64)
    # Union original leaf identity and exact matches, including after resizing.
    parent=np.arange(len(frame))
    def find(a):
        while parent[a]!=a:
            parent[a]=parent[parent[a]];a=parent[a]
        return int(a)
    def union(a,b):
        a,b=find(a),find(b)
        if a!=b:parent[max(a,b)]=min(a,b)
    for column in ['leaf_group','pixel_sha256','resized_sha256']:
        seen={}
        for i,entry in enumerate(frame[column]):
            for k in entry.split(';') if column=='leaf_group' else [entry]:
                if k in seen:union(i,seen[k])
                else:seen[k]=i
    frame['split_group']=[str(find(i)) for i in range(len(frame))]
    groups=frame.split_group.to_numpy()
    # Deterministic 60/20/20 group split; preserve all source examples.
    remain,test=next(StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEED).split(x,y,groups))
    tr_rel,va_rel=next(StratifiedGroupKFold(n_splits=4,shuffle=True,random_state=SEED+1).split(x[remain],y[remain],groups[remain]))
    train,val=remain[tr_rel],remain[va_rel]
    frame['split']='';frame.loc[train,'split']='train';frame.loc[val,'split']='validation';frame.loc[test,'split']='test'
    for col in ['split_group','pixel_sha256','resized_sha256']:
        assert frame.groupby(col).split.nunique().max()==1
    for ids in [train,val,test]: assert set(y[ids])==set(range(3))
    frame.insert(0,'row_id',np.arange(len(frame)))
    frame.to_csv(processed/'image_manifest.csv.gz',index=False,compression='gzip',float_format='%.6f')
    np.savez_compressed(processed/'potato_leaf_splits.npz',x_train=x[train],y_train=y[train],x_val=x[val],y_val=y[val],x_test=x[test],y_test=y[test],train_ids=train,val_ids=val,test_ids=test)
    counts=frame.groupby(['split','label_id','class_name']).agg(images=('row_id','size'),groups=('split_group','nunique')).reset_index()
    counts.to_csv(processed/'class_counts.csv',index=False)
    audit={'dataset':'PlantVillage potato original color subset','total_images':len(frame),'labels':CLASS_NAMES,'input_shape':[SIZE,SIZE,3],
           'train_images':len(train),'validation_images':len(val),'test_images':len(test),'source_groups':int(frame.leaf_group.nunique()),
           'split_groups':int(frame.split_group.nunique()),'train_groups':int(frame.loc[train,'split_group'].nunique()),
           'validation_groups':int(frame.loc[val,'split_group'].nunique()),'test_groups':int(frame.loc[test,'split_group'].nunique()),
           'exact_original_pixel_repeat_rows':int(len(frame)-frame.pixel_sha256.nunique()),
           'exact_resized_pixel_repeat_rows':int(len(frame)-frame.resized_sha256.nunique()),
           'group_overlap':0,'cross_split_pixel_overlap':0,'source_image_count_by_class':dict(zip(CLASS_NAMES,np.bincount(y).astype(int).tolist())),
           'seed':SEED,'archive_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'leaf_map_sha256':hashlib.sha256((orig/'leaf-map.json').read_bytes()).hexdigest()}
    (processed/'data_audit.json').write_text(json.dumps(audit,indent=2));print(json.dumps(audit,indent=2),flush=True);print(counts.to_string(index=False),flush=True)
    return audit
if __name__=='__main__':prepare()
