"""Lit un fichier .pth (state_dict PyTorch) SANS PyTorch : dépickling manuel + numpy."""
import pickle, zipfile
from collections import OrderedDict
import numpy as np

_DTYPES = {"FloatStorage": np.float32, "LongStorage": np.int64, "DoubleStorage": np.float64,
           "HalfStorage": np.float16, "IntStorage": np.int32}

class _Storage:
    def __init__(self, dtype, raw): self.dtype, self.raw = dtype, raw

def _rebuild_tensor_v2(storage, offset, size, stride, requires_grad=False, hooks=None, metadata=None):
    base = np.frombuffer(storage.raw, dtype=storage.dtype)
    item = base.itemsize
    arr = np.lib.stride_tricks.as_strided(base[offset:], shape=tuple(size),
                                          strides=tuple(s * item for s in stride))
    return np.array(arr)  # copie contiguë

def load_state_dict(path):
    z = zipfile.ZipFile(path)
    names = z.namelist()
    pkl = [n for n in names if n.endswith("data.pkl")][0]
    prefix = pkl[: -len("data.pkl")]
    class U(pickle.Unpickler):
        def find_class(self, module, name):
            if name == "_rebuild_tensor_v2": return _rebuild_tensor_v2
            if module == "collections" and name == "OrderedDict": return OrderedDict
            if module == "torch" and name in _DTYPES: return name
            return super().find_class(module, name)
        def persistent_load(self, pid):
            _, stype, key, _loc, _n = pid
            return _Storage(_DTYPES[stype], z.read(f"{prefix}data/{key}"))
    return U(z.open(pkl)).load()
