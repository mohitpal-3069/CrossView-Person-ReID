import json
from io import BytesIO
import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError
import streamlit as st
from reid import ROOT, session, infer, records

st.set_page_config(page_title="Crossview | Re-ID",layout="wide")
st.markdown("""<style>
[data-testid=stMetric]{background:#192737;padding:12px 18px;border-radius:12px;border-left:3px solid #43D4B6}
[data-testid=stMetricValue]{font-size:1.6rem}
</style>""",unsafe_allow_html=True)
folder=ROOT/"artifacts"
stats=json.loads((folder/"metrics.json").read_text())
st.sidebar.title("Crossview")
mode=st.sidebar.radio("Workspace",["Retrieval lab","Benchmark","Local comparison"])
demo=mode!="Local comparison"
options=["projection","baseline"] if demo else ["baseline","projection"]
model=st.sidebar.selectbox("Encoder",options,format_func=lambda x:"OSNet · 512D" if x=="baseline" else "OSNet + projection · 128D")
k=st.sidebar.slider("Results",1,8,5)
st.sidebar.caption("OSNet-AIN ×0.25  /  CPU inference")
st.sidebar.info("Synthetic demo · 16 unseen test identities across four simulated views. No real-world accuracy claim.")
st.caption("CROSSVIEW    /    VISUAL RETRIEVAL    /    01")
st.title("Person re-identification")
st.caption("Similarity ranks appearance. A high score cannot establish identity.")

@st.cache_resource
def load(model):
    return session(folder/(model+".onnx"))

@st.cache_data
def demo_features(model):
    rows=records(ROOT/"demo"/"test")
    x=np.vstack([infer(load(model),[Image.open(r[0]) for r in rows[i:i+8]]) for i in range(0,len(rows),8)])
    return rows,x

if mode=="Benchmark":
    st.subheader("Cross-camera results · synthetic test set")
    st.dataframe(pd.DataFrame(stats["test"]).T.style.format({"rank1":"{:.2%}","rank5":"{:.2%}","mAP":"{:.2%}"}),width="stretch")
    st.caption("All 64 crops serve once as queries. Same-camera images are excluded from the gallery. Each query has 3 positives among 48 candidates.")
    left,right=st.columns(2)
    history=pd.DataFrame(stats["history"]).set_index("epoch")
    left.subheader("Batch-hard triplet loss")
    left.line_chart(history.loss,color="#43D4B6")
    right.subheader("Validation mAP")
    right.line_chart(history.val_mAP,color="#7CABFF")
    st.subheader("Baseline stress tests")
    st.dataframe(pd.DataFrame({k:v for k,v in stats.items() if k.startswith("camera")}).T,width="stretch")
    st.caption("View 3 has a horizontal obstruction. View 4 is blurred. Each pair is evaluated in both directions.")
    st.download_button("Download metrics",json.dumps(stats,indent=2),"metrics.json")
    st.stop()

if demo:
    rows,x=demo_features(model)
    a,b=st.columns(2)
    pid=a.selectbox("Query identity",sorted({r[1] for r in rows}))
    cam=b.selectbox("Camera",range(1,5),format_func=lambda i:["01 · Front","02 · Shift","03 · Occluded","04 · Blur"][i-1])
    idx=next(i for i,r in enumerate(rows) if r[1:]==(pid,cam))
    ix=[i for i,r in enumerate(rows) if r[2]!=cam]
    scores=x[ix]@x[idx]
    names=[f"ID {rows[i][1]} · C{rows[i][2]}" for i in ix]
    images=[rows[i][0] for i in ix]
    query=rows[idx][0]
else:
    st.warning("Use only consented, cropped full-body photos on your own machine. Inputs are processed in memory. No live camera connection.")
    if not st.checkbox("I have permission to process these images."):st.stop()
    q=st.file_uploader("One query crop",type=["png","jpg","jpeg"])
    g=st.file_uploader("Gallery from other cameras · up to 32 crops",type=["png","jpg","jpeg"],accept_multiple_files=True)
    if not q or not g:st.stop()
    if len(g)>32:st.error("Limit the gallery to 32 crops.");st.stop()
    def decode(f):
        im=Image.open(BytesIO(f.getvalue()))
        if im.width*im.height>6000000:raise ValueError
        im.thumbnail((512,1024))
        return im.convert("RGB")
    try:
        query=decode(q)
        images=[decode(f) for f in g]
    except (UnidentifiedImageError,OSError,ValueError,Image.DecompressionBombError):
        st.error("Use valid JPEG or PNG files under six megapixels.");st.stop()
    features=infer(load(model),[query]+images)
    scores=features[1:]@features[0]
    names=[f"Gallery {i+1:02}" for i in range(len(images))]
    st.caption("Gallery numbers follow upload order. This always returns nearest neighbors, even if the query is absent.")

order=np.argsort(-scores,kind="stable")[:k]
for col,label,v in zip(st.columns(4),["Candidates","Top similarity","Embedding","CPU p50 · lab"],[len(images),f"{scores[order[0]]:.3f}",512 if model=="baseline" else 128,f"{stats[model]['p50_ms']:.1f} ms"]):
    col.metric(label,v)
st.subheader("Ranked gallery")
cards=st.columns(len(order)+1)
cards[0].markdown("**QUERY**")
cards[0].image(str(query) if demo else query,width=128)
for pos,j in enumerate(order):
    col=cards[pos+1]
    col.markdown(f"**{pos+1:02}**　{scores[j]:.3f}")
    col.image(str(images[j]) if demo else images[j],width=128)
    col.caption(names[j])
    if demo:col.write("🟢 Same ID" if rows[ix[j]][1]==pid else "🔴 Different ID")
st.download_button("Export ranking",pd.DataFrame({"candidate":[names[j] for j in order],"cosine":scores[order]}).to_csv(index=False),"ranking.csv")
