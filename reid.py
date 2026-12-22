from pathlib import Path
import hashlib
import re
import numpy as np
from PIL import Image, ImageOps

ROOT=Path(__file__).resolve().parent

def preprocess(image):
    im=ImageOps.exif_transpose(image).convert("RGB").resize((128,256),Image.Resampling.BILINEAR)
    x=np.asarray(im,dtype=np.float32)/255
    return ((x-[.485,.456,.406])/[.229,.224,.225]).transpose(2,0,1).astype("float32")

def normalize(x):
    return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-10)

def records(folder):
    if folder in [ROOT/"demo"/s for s in ("train","val","test")] and not folder.exists():
        import tempfile
        import zipfile
        folder.parent.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=folder.parent) as temp:
            stage = Path(temp)/"images"
            stage.mkdir()
            with zipfile.ZipFile(ROOT/"demo.zip") as archive:
                for item in archive.namelist():
                    if re.fullmatch(folder.name + r"/[0-9]+_c[0-9]+_[0-9]+[.]png",item):
                        (stage/Path(item).name).write_bytes(archive.read(item))
            try:
                stage.rename(folder)
            except OSError:
                if not folder.is_dir():
                    raise
    out=[]
    for f in sorted(folder.iterdir()):
        if f.suffix.lower() not in (".jpg",".jpeg",".png"): continue
        m=re.match(r"([A-Za-z0-9-]+)_c(\d+)_",f.name)
        if not m: raise ValueError(f"Expected ID_cCAM_frame filename: {f.name}")
        if m[1]!="-1":out.append((f,m[1],int(m[2])))
    if not out: raise ValueError(f"No images in {folder}")
    return out

def splits(root):
    seen=set()
    hashes=set()
    for name in ["train","val","test"]:
        rows=records(root/name)
        ids={r[1] for r in rows}
        if seen & ids: raise ValueError("Identity leakage")
        digests={hashlib.sha256(r[0].read_bytes()).digest() for r in rows}
        if hashes & digests: raise ValueError("Image leakage")
        seen.update(ids)
        hashes.update(digests)
        yield rows

def assess(x,rows):
    ids=np.array([r[1] for r in rows])
    cams=np.array([r[2] for r in rows])
    scores=[]
    skipped=0
    x=normalize(x)
    for i,v in enumerate(x):
        pool=np.flatnonzero(cams!=cams[i])
        order=pool[np.argsort(-(x[pool]@v),kind="stable")]
        hits=np.flatnonzero(ids[order]==ids[i])
        if not len(hits):
            skipped+=1
            continue
        scores.append([hits[0]<1,hits[0]<5,np.mean(np.arange(1,len(hits)+1)/(hits+1))])
    if not scores:raise ValueError("No cross-camera positives")
    return {**dict(zip(["rank1","rank5","mAP"],np.mean(scores,axis=0).tolist())),
            "queries":len(scores),"skipped":skipped}

def session(path):
    import onnxruntime as ort
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=2
    return ort.InferenceSession(str(path),opts,providers=["CPUExecutionProvider"])

def infer(sess,images):
    batch=np.stack([preprocess(im) for im in images])
    return normalize(sess.run(None,{"images":batch})[0])
