import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from PIL import Image
from osnet_ain import osnet_ain_x0_25
from reid import ROOT, preprocess, assess, splits, session

def encoder():
    checkpoint=ROOT/"osnet.pt"
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest()!="ce171fe160b3608f5e4c19489774991419be965b1d6f4bdccc4b4cfd2ef95347":
        raise ValueError("Unexpected weights")
    model=osnet_ain_x0_25(pretrained=False)
    model.classifier=nn.Identity()
    model.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=True))
    return model.eval()

def features(net,rows):
    result=[]
    with torch.no_grad():
        for start in range(0,len(rows),16):
            batch=np.stack([preprocess(Image.open(r[0])) for r in rows[start:start+16]])
            result.append(F.normalize(net(torch.from_numpy(batch)),dim=1))
    return torch.cat(result)

def learn(train,val,epochs):
    x,rows=train
    ids=np.array([r[1] for r in rows])
    cams=np.array([r[2] for r in rows])
    groups={k:np.flatnonzero(ids==k) for k in np.unique(ids)}
    valid=[k for k,g in groups.items() if len(set(cams[g]))>=2]
    if len(valid)<2:raise ValueError("Need two training IDs with multiple cameras")
    head=nn.Linear(512,128,bias=False)
    opt=torch.optim.AdamW(head.parameters(),lr=.002)
    history=[]
    best=-1
    rng=np.random.default_rng(17)
    for epoch in range(epochs):
        losses=[]
        for _ in range(max(4,len(valid)//8)):
            ix=[]
            for k in rng.choice(valid,min(12,len(valid)),replace=False):
                g=groups[k]
                for c in rng.choice(np.unique(cams[g]),2,replace=False):
                    ix.append(rng.choice(g[cams[g]==c]))
            z=F.normalize(head(x[ix]),dim=1)
            dist=1-z@z.T
            same=torch.from_numpy(ids[ix,None]==ids[ix][None,:])
            pos=dist.masked_fill(~same,-torch.inf).max(dim=1).values
            neg=dist.masked_fill(same,torch.inf).min(dim=1).values
            loss=F.relu(pos-neg+.25).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        score=assess(head(val[0]).detach().numpy(),val[1])["mAP"]
        history.append({"epoch":epoch+1,"loss":float(np.mean(losses)),"val_mAP":score})
        if score>best:
            best=score
            weights=head.weight.detach().clone()
    head.weight.data.copy_(weights)
    return head,history

def run(data,out,epochs):
    torch.manual_seed(17)
    torch.set_num_threads(2)
    out.mkdir(parents=True,exist_ok=True)
    net=encoder()
    parts=list(splits(data))
    train,val,test=[(features(net,r),r) for r in parts]
    head,history=learn(train,val,epochs)
    torch.save(head.state_dict(),out/"projection.pt")
    results={"dataset":data.name,"counts":[len(r) for r in parts],"history":history}
    for key,(x,r) in [("val",val),("test",test)]:
        results[key]={"baseline":assess(x.numpy(),r),"projection":assess(head(x).detach().numpy(),r)}
    results["selected"]=max(results["val"],key=lambda k:results["val"][k]["mAP"])
    if data.resolve()==(ROOT/"demo").resolve():
        for c in [2,3,4]:
            ix=[i for i,r in enumerate(test[1]) if r[2] in [1,c]]
            results[f"camera1_vs_{c}"]=assess(test[0][ix].numpy(),[test[1][i] for i in ix])
    example=torch.from_numpy(preprocess(Image.open(test[1][0][0]))[None])
    for key,model in [("baseline",net),("projection",nn.Sequential(net,head).eval())]:
        path=out/(key+".onnx")
        torch.onnx.export(model,example,str(path),opset_version=17,input_names=["images"],output_names=["features"],
                          dynamic_axes={"images":{0:"batch"},"features":{0:"batch"}})
        sess=session(path)
        def predict():
            return sess.run(None,{"images":example.numpy()})[0]
        error=float(np.abs(predict()-model(example).detach().numpy()).max())
        if error>.001:raise RuntimeError("ONNX parity failed")
        timings=[]
        for _ in range(40):
            start=time.perf_counter()
            predict()
            timings.append((time.perf_counter()-start)*1000)
        results[key]={"bytes":path.stat().st_size,"max_error":error,"p50_ms":float(np.median(timings)),"p95_ms":float(np.percentile(timings,95))}
    (out/"metrics.json").write_text(json.dumps(results,indent=2))
    print(results["test"],results["selected"],results["baseline"])

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,default=ROOT/"demo")
    p.add_argument("--out",type=Path,default=ROOT/"artifacts")
    p.add_argument("--epochs",type=int,default=12)
    a=p.parse_args()
    if a.epochs<1:p.error("epochs must be positive")
    run(a.data,a.out,a.epochs)
