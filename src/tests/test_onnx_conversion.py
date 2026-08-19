import onnx
import onnxruntime as ort
import numpy as np
from pathlib import Path

current_dir = Path(__file__).resolve().parent
src_dir = current_dir / ".." 
models_dir = src_dir / "models"
weights_path = models_dir / "srcnn.onnx"

if(__name__ == "__main__"):
    model = onnx.load(weights_path)
    onnx.checker.check_model(model)  # raises an exception if malformed
    print("valid ONNX graph")

    for inp in model.graph.input:
        print("input:", inp.name, [d.dim_value for d in inp.type.tensor_type.shape.dim])
    for out in model.graph.output:
        print("output:", out.name, [d.dim_value for d in out.type.tensor_type.shape.dim])

    session = ort.InferenceSession(weights_path)
    input_name = session.get_inputs()[0].name
    dummy = np.random.rand(1, 128, 128, 3).astype(np.float32)
    output = session.run(None, {input_name: dummy})
    print(output[0].shape)

    dummy = np.load(current_dir / "fixtures" / "test_input.npy")
    keras_output = np.load(current_dir / "fixtures" / "keras_output.npy")

    session = ort.InferenceSession(weights_path)
    onnx_output = session.run(None, {session.get_inputs()[0].name: dummy})[0]

    diff = np.abs(onnx_output - keras_output)
    print("max abs diff:", diff.max())
    print("mean abs diff:", diff.mean())