"""Verify all re-packaged source image bytes against original Git SHA-1 blob IDs."""
import hashlib,zipfile,json
from prepare import ROOT
def verify(root=ROOT):
    original=root/'data/original';mapping=json.loads((original/'leaf-map.json').read_text())
    keys={k for k,v in mapping.items() if any(vv.startswith('Potato___') for vv in v)}
    with zipfile.ZipFile(original/'PlantVillage_Potato_Original_Color.zip') as z:
        assert z.testzip() is None
        entries=json.loads(z.read('source_documentation/selected_members.json'))
        assert len(entries)==len(keys)==2152 and {e['leaf_map_key'] for e in entries}==keys
        # Check against independently bundled upstream API listing, not only our manifest.
        lists={}
        for c,n in [('Potato___Early_blight','Early_blight_list.json'),('Potato___Late_blight','Late_blight_list.json'),('Potato___healthy','healthy_list.json')]:
            lists[c]={a['name']:a for a in json.loads(z.read('source_documentation/github_'+n))}
        for e in entries:
            raw=z.read(e['member']);a=lists[e['original_label']][e['original_filename']]
            assert len(raw)==a['size']==e['bytes']
            assert hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest()==a['sha']==e['source_git_blob_sha1']
            assert hashlib.sha256(raw).hexdigest()==e['sha256']
        return {'verified_original_images':len(entries),'upstream_git_hash_match':True,'archive_crc_check':'PASS'}
if __name__=='__main__':print(verify())
