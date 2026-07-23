"""
Generate DUMMY ONNX models so you can exercise the web app before training real
ones. They ignore image content and emit fixed, sensible-shaped outputs:
  * the detector returns 3 hand-placed boxes
  * the embedder returns a fixed 1280-d vector
Useful only to verify the upload -> detect -> crop -> embed -> catalogue plumbing.

Run:  python make_dummy_models.py   (writes into ../public/models/)
"""
from pathlib import Path
import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper

OUT = Path("../public/models")
OUT.mkdir(parents=True, exist_ok=True)
OPSET = 12


def tie_input(input_name, in_shape, const_arr, out_name):
    """Build nodes: out = const + (mean(input) * 0). Ties the graph input in so
    the model is well-formed, without affecting the constant output."""
    nodes = [
        helper.make_node("ReduceMean", [input_name], ["m"], axes=list(range(len(in_shape))), keepdims=0),
        helper.make_node("Constant", [], ["zero"], value=numpy_helper.from_array(np.array(0.0, np.float32), "zero_v")),
        helper.make_node("Mul", ["m", "zero"], ["z"]),
        helper.make_node("Constant", [], ["c"], value=numpy_helper.from_array(const_arr, "c_v")),
        helper.make_node("Add", ["c", "z"], [out_name]),
    ]
    return nodes


def build(path, input_name, in_shape, out_name, out_shape, const_arr):
    graph = helper.make_graph(
        tie_input(input_name, in_shape, const_arr, out_name),
        path.stem,
        [helper.make_tensor_value_info(input_name, TensorProto.FLOAT, in_shape)],
        [helper.make_tensor_value_info(out_name, TensorProto.FLOAT, out_shape)],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET)])
    model.ir_version = 9  # compatible with onnxruntime-web 1.19
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
    print(f"-> {path}")


# --- Detector: [1,3,640,640] -> [1, 4+4classes, 8400] ---
N_CLASSES, ANCHORS = 4, 8400
det = np.zeros((1, 4 + N_CLASSES, ANCHORS), np.float32)
# (cx, cy, w, h) in 640-space, then class scores. Place 3 boxes on anchors 0..2.
boxes = [(320, 200, 220, 320, 0, 0.95), (460, 410, 130, 170, 1, 0.82), (160, 430, 150, 190, 3, 0.71)]
for a, (cx, cy, w, h, cls, score) in enumerate(boxes):
    det[0, 0, a], det[0, 1, a], det[0, 2, a], det[0, 3, a] = cx, cy, w, h
    det[0, 4 + cls, a] = score
build(OUT / "yolov8s-orca.onnx", "images", [1, 3, 640, 640], "output0", [1, 4 + N_CLASSES, ANCHORS], det)

# --- Embedder: [1,3,224,224] -> [1,1280] ---
rng = np.random.default_rng(0)
emb = rng.standard_normal((1, 1280)).astype(np.float32)
build(OUT / "efficientnet-b0-embed.onnx", "input", [1, 3, 224, 224], "embedding", [1, 1280], emb)

print("Dummy models written. Run `npm run dev` to try the pipeline.")
