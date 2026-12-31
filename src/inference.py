"""Prédicteurs unifiés (sklearn / PyTorch / ONNX Runtime). Imports paresseux pour mesurer
l'empreinte mémoire réelle de chaque runtime."""
import numpy as np

from .config import ARTIFACTS

MODEL_FILES = {
    "rf_full": ("sklearn", "rf_full.joblib"),
    "rf_compact": ("sklearn", "rf_compact.joblib"),
    "rf_full_onnx": ("onnx", "rf_full.onnx"),
    "rf_compact_onnx": ("onnx", "rf_compact.onnx"),
    "mlp_torch": ("torch", "mlp.pt"),
    "mlp_onnx_fp32": ("onnx", "mlp_fp32.onnx"),
    "mlp_onnx_int8": ("onnx", "mlp_int8.onnx"),
}


class SklearnPredictor:
    def __init__(self, path):
        import joblib
        self.clf = joblib.load(path)
        self.clf.set_params(n_jobs=1)  # 1 thread : conditions "edge"

    def predict_proba(self, X):
        return self.clf.predict_proba(np.ascontiguousarray(X, dtype=np.float32))


class TorchPredictor:
    def __init__(self, path):
        import torch
        from .models import IoTMLP
        self.torch = torch
        torch.set_num_threads(1)
        ck = torch.load(path, map_location="cpu")
        self.model = IoTMLP(ck["n_features"], ck["n_classes"], tuple(ck["hidden"]))
        self.model.load_state_dict(ck["state_dict"])
        self.model.eval()

    def predict_proba(self, X):
        with self.torch.inference_mode():
            x = self.torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
            return self.torch.softmax(self.model(x), 1).numpy()


class OnnxPredictor:
    def __init__(self, path):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name
        names = [o.name for o in self.sess.get_outputs()]
        self.prob_idx = names.index("probabilities") if "probabilities" in names else len(names) - 1

    def predict_proba(self, X):
        return self.sess.run(None, {self.inp: np.ascontiguousarray(X, dtype=np.float32)})[self.prob_idx]


_KINDS = {"sklearn": SklearnPredictor, "torch": TorchPredictor, "onnx": OnnxPredictor}


def available_models():
    return [k for k, (_, f) in MODEL_FILES.items() if (ARTIFACTS / f).exists()]


def load_predictor(key):
    kind, fname = MODEL_FILES[key]
    path = ARTIFACTS / fname
    return _KINDS[kind](path), path
