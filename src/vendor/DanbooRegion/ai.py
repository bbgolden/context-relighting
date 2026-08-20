import numpy as np
import onnxruntime as ort
from vendor.DanbooRegion.model import *
from pathlib import Path

def np_expand_image(x):
    p = np.pad(x, ((1, 1), (1, 1), (0, 0)), 'symmetric')
    r = []
    r.append(p[:-2, 1:-1, :])
    r.append(p[1:-1, :-2, :])
    r.append(p[1:-1, 1:-1, :])
    r.append(p[1:-1, 2:, :])
    r.append(p[2:, 1:-1, :])
    return np.stack(r, axis=2)


def build_sketch_sparse(x):
    x = x[:, :, None].astype(np.float32)
    expanded = np_expand_image(x)
    distance = x[:, :, None] - expanded
    distance = np.abs(distance)
    weight = 8 - distance
    weight[weight < 0] = 0.0
    weight /= np.sum(weight, axis=2, keepdims=True)
    return weight

current_dir = Path(__file__).resolve().parent
models_dir = current_dir / ".." / ".." / "models"

_vector_session = ort.InferenceSession(models_dir / "DanbooRegion2020.onnx")
_srcnn_session = ort.InferenceSession(models_dir / "srcnn.onnx")

def go_vector(x):
    inp = (x[None, :, :, :] / 255.0).astype(np.float32)
    out = _vector_session.run(None, {_vector_session.get_inputs()[0].name: inp})[0]
    return 1.0 - out[0]

def go_srcnn(x):
    pads = 7
    inp = (x / 255.0).astype(np.float32)
    inp = np.pad(inp, ((pads, pads), (pads, pads), (0, 0)), mode='reflect')
    out = _srcnn_session.run(None, {_srcnn_session.get_inputs()[0].name: inp[None, :, :, :]})[0][0]
    out = out[pads * 2:-pads * 2, pads * 2:-pads * 2, :][1:-1, 1:-1, :]
    return out * 255.0
