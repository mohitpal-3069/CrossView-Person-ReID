# Crossview | Person Re-Identification Using Deep Learning

Given one cropped full-body image, rank gallery images from other cameras by visual similarity. This local research demo compares a frozen OSNet-AIN encoder with a learned projection and includes reproducible training, error analysis and ONNX inference.

![Retrieval dashboard](preview.png)

## Run

Use 64-bit Python 3.12. On Windows extract the ZIP and double-click Start Crossview.cmd. First launch installs dependencies. Both inference models are bundled. Synthetic images unpack automatically from demo.zip on first use. No API key or GPU required.

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py --server.address 127.0.0.1
python -m unittest -v
python audit.py
```

Select Retrieval lab to compare models and switch views. Try ID 0059, camera 1 with the 128D model for a false match. Benchmark shows the training curves and stress tests. Local comparison accepts a query and up to 32 consented crops in upload order. It defaults to the general pretrained baseline because the projection was fitted to drawings. The app does not save uploads. Keep it on localhost.

## Results and protocol

The bundled data is a **synthetic diagnostic**, not a real pedestrian benchmark. A deterministic generator varies clothing, accessories, pose, background, obstruction and blur. Four images per synthetic ID yield 128 training images (32 IDs), 64 validation images (16 IDs) and 64 test images (16 IDs). No identities cross splits. Each test crop searches the other three views, with 3 positives among 48 gallery images. Rank-k counts a hit in the first k. AP averages precision at each correct match, and mAP averages AP across eligible queries. Queries with no cross-camera positives are counted separately. This stricter same-camera exclusion differs from some published protocols.

|Encoder|Test Rank-1|Rank-5|mAP|CPU p50 / p95|
|---|---:|---:|---:|---:|
|OSNet-AIN ×0.25, 512D|67.19%|93.75%|48.63%|5.85 / 7.48 ms|
|Frozen OSNet + learned 128D head|93.75%|100%|91.67%|4.82 / 6.00 ms|

The projection retrieved the right synthetic ID first in 60 of 64 queries. All four misses are recorded alongside the baseline failures in [errors.csv](artifacts/errors.csv). For 0059 camera 1 the wrong candidate beat the correct one by only 0.00009. Appearance alone is ambiguous. The baseline's two-camera Rank-1 dropped from 75% for views 1/2 to 28.13% for views 1/4. Blur and other view changes occur together, so this does not isolate a causal effect of blur.

Timing is one local CPU run, two ONNX Runtime threads, 40 warm batch-one calls, excluding decoding, preprocessing, search and UI. Small timing differences may be noise. The projected model is larger (1,165,455 versus 900,077 bytes), while a float32 gallery uses 512 versus 2,048 bytes per embedding before indexing overhead. Machine measurements and training history are in [metrics.json](artifacts/metrics.json).

## Training and reproduction

```sh
python -m pip install -r training.txt
python fixtures.py
python train.py --epochs 12
python audit.py
python -m unittest -v
```

RGB inputs are resized to 256 × 128 and ImageNet-normalized. The pretrained CNN stays frozen. Train a bias-free 512 → 128 projection on cached unit embeddings with AdamW, learning rate 0.002, seed 17. Each batch samples up to 12 identities with two cameras each. Optimize the mean positive part of hardest positive cosine distance minus closest negative distance plus 0.25. Select the checkpoint by validation mAP (epoch 10 in this run). Compare with the baseline using validation only. Export both to ONNX opset 17. The baseline and projection had maximum absolute PyTorch/ONNX output errors below 0.00003 on the export probe. Tests compare both full test-set ONNX metrics to the saved PyTorch results.

For an independent evaluation on a permitted dataset, use private/train, private/val and private/test with files such as 0001_c2_001.jpg. Each split needs multiple identities and cameras. Keep identities disjoint and avoid duplicated frames. Use cropped images of consenting participants. The loader rejects IDs or exact image bytes shared across splits. Run:

```sh
python train.py --data private --out runs/consented --epochs 12
```

Read runs/consented/metrics.json. This keeps private results separate from the bundled demo. Use the benchmark owner's evaluation protocol before comparing against published numbers. Exact gallery ranking has quadratic evaluation time. Large datasets need blocked evaluation or a retrieval index. The app is closed-set and always ranks candidates even if the query is absent. It provides no verified identity, calibrated acceptance threshold, person detector or live tracking.

## Deployment and sources

Optional local container: `docker build -t crossview .` then `docker run --rm -p 127.0.0.1:8501:8501 crossview`. The container recipe is provided separately from the tested Python launch.

- [Torchreid OSNet-AIN implementation](https://github.com/KaiyangZhou/deep-person-reid/blob/master/torchreid/models/osnet_ain.py) by Kaiyang Zhou, included under [MIT](LICENSE-Torchreid.txt).
- [LibreYOLO OSNet-AIN weights](https://huggingface.co/LibreYOLO/LibreReID-osnet/tree/98f8d8651b6c18772a8b2879f1d740b3278a1a3d). See [model card](modelcard.md) for source training datasets and usage considerations. No upstream training photos are redistributed.
- [Omni-Scale Feature Learning for Person Re-Identification](https://arxiv.org/abs/1905.00953) and [In Defense of the Triplet Loss for Person Re-Identification](https://arxiv.org/abs/1703.07737). The project uses a lightweight projection experiment, not a reproduction of their published scores.
