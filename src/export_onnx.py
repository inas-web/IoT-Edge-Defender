"""Export ONNX : RF (skl2onnx), MLP fp32 et MLP quantifié int8. python -m src.export_onnx"""
import numpy as np

from .config import ARTIFACTS


def export_mlp_onnx(model, path, n_features):
    import torch
    from .models import WithSoftmax
    model.eval()
    wrapped = WithSoftmax(model).eval()
    kw = dict(input_names=["features"], output_names=["probabilities"], opset_version=17,
              dynamic_axes={"features": {0: "batch"}, "probabilities": {0: "batch"}})
    dummy = torch.randn(2, n_features)
    try:
        torch.onnx.export(wrapped, dummy, str(path), dynamo=False, **kw)
    except TypeError:  # anciennes versions de PyTorch
        torch.onnx.export(wrapped, dummy, str(path), **kw)


def quantize_int8(fp32_path, int8_path):
    from onnxruntime.quantization import QuantType, quantize_dynamic
    quantize_dynamic(str(fp32_path), str(int8_path), weight_type=QuantType.QInt8,
                     op_types_to_quantize=["MatMul"])


def export_rf_onnx(clf, path, n_features):
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType
    onx = convert_sklearn(clf, initial_types=[("features", FloatTensorType([None, n_features]))],
                          options={id(clf): {"zipmap": False}})
    path.write_bytes(onx.SerializeToString())


def _parity(name, reference_proba, onnx_path, X):
    from .inference import OnnxPredictor
    p = OnnxPredictor(onnx_path).predict_proba(X)
    agree = (p.argmax(1) == reference_proba.argmax(1)).mean()
    print(f"[parité] {name}: accord des classes={agree:.4%}  écart max proba={np.abs(p - reference_proba).max():.2e}")


if __name__ == "__main__":
    import joblib
    import torch
    from .data import load_split
    from .models import IoTMLP

    Xte, _, _ = load_split("test")
    Xchk = Xte[:3000]
    n_features = Xte.shape[1]

    for name in ["rf_full", "rf_compact"]:
        f = ARTIFACTS / f"{name}.joblib"
        if f.exists():
            clf = joblib.load(f)
            export_rf_onnx(clf, ARTIFACTS / f"{name}.onnx", n_features)
            _parity(f"{name}.onnx", clf.predict_proba(Xchk), ARTIFACTS / f"{name}.onnx", Xchk)

    ck_path = ARTIFACTS / "mlp.pt"
    if ck_path.exists():
        ck = torch.load(ck_path, map_location="cpu")
        model = IoTMLP(ck["n_features"], ck["n_classes"], tuple(ck["hidden"]))
        model.load_state_dict(ck["state_dict"])
        model.eval()
        with torch.no_grad():
            ref = torch.softmax(model(torch.from_numpy(Xchk)), 1).numpy()
        export_mlp_onnx(model, ARTIFACTS / "mlp_fp32.onnx", n_features)
        quantize_int8(ARTIFACTS / "mlp_fp32.onnx", ARTIFACTS / "mlp_int8.onnx")
        _parity("mlp_fp32.onnx", ref, ARTIFACTS / "mlp_fp32.onnx", Xchk)
        _parity("mlp_int8.onnx", ref, ARTIFACTS / "mlp_int8.onnx", Xchk)
