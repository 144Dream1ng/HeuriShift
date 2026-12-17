"""Export eval-mode CPU inference; compare with the original PyTorch checkpoint."""
from hashlib import sha256
from pathlib import Path
import sys

import h5py
import numpy as np
import onnx
import onnxruntime as ort
import torch

from analyze_six import check
from audit_h import DATA
from pilot import read,save
from resnet import load_net


def export(folder):
    checkpoint = folder/"best.pt"
    check(read(folder/"completed.json")["checkpoint"]==sha256(checkpoint.read_bytes()).hexdigest(),"weights")
    torch.set_num_threads(2)
    model = load_net(checkpoint)
    out = folder/"distance.onnx"
    torch.onnx.export(model,torch.zeros(1,5,6,6),str(out),opset_version=17,
        input_names=["board"],output_names=["distance"],
        dynamic_axes={"board":{0:"batch"},"distance":{0:"batch"}})
    onnx.checker.check_model(str(out))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(out),options,providers=["CPUExecutionProvider"])
    with h5py.File(DATA) as f:
        x = f["balanced_0_12/boards"][::32].astype(np.float32)
    with torch.inference_mode():
        ref = torch.cat([model(t) for t in torch.from_numpy(x).split(256)]).numpy()
    pred = np.concatenate([session.run(None,{"board":batch})[0] for batch in np.array_split(x,18)])
    single = np.array([session.run(None,{"board":b[None]})[0][0] for b in x])
    np.testing.assert_allclose(ref,pred,rtol=1e-5,atol=2e-5)
    np.testing.assert_allclose(ref,single,rtol=1e-5,atol=2e-5)
    result = dict(onnx=onnx.__version__,runtime=ort.__version__,checked=len(x),
        max_abs_batch=float(abs(ref-pred).max()),max_abs_single=float(abs(ref-single).max()),
        rounded_mismatch=int((np.floor(ref+.5)!=np.floor(single+.5)).sum()),
        sha256=sha256(out.read_bytes()).hexdigest())
    save(folder/"export.json",result)
    print(result)


if __name__=="__main__":
    export(Path(sys.argv[1]))
