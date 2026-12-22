"""Reproduce nearest-neighbor errors with the shipped CPU runtime."""
import csv
from PIL import Image
import numpy as np
from reid import ROOT, records, session, infer

def audit():
    rows=records(ROOT/"demo"/"test")
    with (ROOT/"artifacts/errors.csv").open("w",newline="") as fp:
        writer=csv.writer(fp)
        writer.writerow(["model","query","top_wrong","first_correct","first_correct_rank","cosine_gap"])
        for model in ("baseline","projection"):
            net=session(ROOT/"artifacts"/(model+".onnx"))
            x=np.vstack([infer(net,[Image.open(r[0]) for r in rows[i:i+8]]) for i in range(0,len(rows),8)])
            for i,(path,pid,cam) in enumerate(rows):
                scores=x@x[i]
                ranked=[j for j in np.argsort(-scores,kind="stable") if rows[j][2]!=cam]
                pos=next(k for k,j in enumerate(ranked) if rows[j][1]==pid)
                if pos:
                    writer.writerow([model,path.name,rows[ranked[0]][0].name,rows[ranked[pos]][0].name,pos+1,
                                     round(float(scores[ranked[0]]-scores[ranked[pos]]),5)])

if __name__=="__main__":
    audit()
