"""Construit le modèle ONNX (ResNet18 + tête 512-256-128-2) directement à partir des poids,
sans PyTorch. Entrée : image RGB [1,3,224,224] valeurs 0..1. Sortie : probabilités [NORMAL, PNEUMONIA]."""
import sys, numpy as np, onnx
from onnx import helper, numpy_helper, TensorProto
from pth_reader import load_state_dict

EPS = 1e-5  # valeur par défaut de nn.BatchNorm2d

def build(sd, fold_bn=True, fp16_storage=False):
    nodes, inits = [], []
    def const(name, arr):
        arr = np.asarray(arr, dtype=np.float32)
        if fp16_storage and arr.size > 1000:   # gros tenseurs : stockés en float16, reconvertis en float32 au chargement
            inits.append(numpy_helper.from_array(arr.astype(np.float16), name + "_h16"))
            nodes.append(helper.make_node("Cast", [name + "_h16"], [name], to=TensorProto.FLOAT))
            return name
        inits.append(numpy_helper.from_array(arr, name)); return name
    cnt = [0]
    def uid(p): cnt[0] += 1; return f"{p}_{cnt[0]}"

    def conv_bn(x, prefix_conv, prefix_bn, stride, pad):
        W = sd[prefix_conv + ".weight"].astype(np.float32)
        g, b = sd[prefix_bn + ".weight"], sd[prefix_bn + ".bias"]
        m, v = sd[prefix_bn + ".running_mean"], sd[prefix_bn + ".running_var"]
        k = W.shape[2]; out = uid("conv")
        attrs = dict(kernel_shape=[k, k], strides=[stride, stride], pads=[pad] * 4)
        if fold_bn:
            s = g / np.sqrt(v + EPS)
            nodes.append(helper.make_node("Conv", [x, const(uid("W"), W * s[:, None, None, None]),
                                                   const(uid("B"), b - m * s)], [out], **attrs))
            return out
        nodes.append(helper.make_node("Conv", [x, const(uid("W"), W)], [out], **attrs))
        bn = uid("bn")
        nodes.append(helper.make_node("BatchNormalization",
            [out, const(uid("g"), g), const(uid("b"), b), const(uid("m"), m), const(uid("v"), v)],
            [bn], epsilon=EPS))
        return bn

    def relu(x):
        o = uid("relu"); nodes.append(helper.make_node("Relu", [x], [o])); return o

    # normalisation ImageNet intégrée au graphe
    mean = const("mean", np.array([0.485, 0.456, 0.406]).reshape(1, 3, 1, 1))
    std = const("std", np.array([0.229, 0.224, 0.225]).reshape(1, 3, 1, 1))
    nodes.append(helper.make_node("Sub", ["image", mean], ["x_sub"]))
    nodes.append(helper.make_node("Div", ["x_sub", std], ["x_norm"]))

    x = relu(conv_bn("x_norm", "conv1", "bn1", 2, 3))
    mp = uid("maxpool")
    nodes.append(helper.make_node("MaxPool", [x], [mp], kernel_shape=[3, 3], strides=[2, 2], pads=[1] * 4))
    x = mp

    for layer in range(1, 5):
        for blk in range(2):
            p = f"layer{layer}.{blk}"
            stride = 2 if (layer > 1 and blk == 0) else 1
            y = relu(conv_bn(x, p + ".conv1", p + ".bn1", stride, 1))
            y = conv_bn(y, p + ".conv2", p + ".bn2", 1, 1)
            idt = conv_bn(x, p + ".downsample.0", p + ".downsample.1", stride, 0) \
                if (p + ".downsample.0.weight") in sd else x
            s = uid("add"); nodes.append(helper.make_node("Add", [y, idt], [s]))
            x = relu(s)

    gap = uid("gap"); nodes.append(helper.make_node("GlobalAveragePool", [x], [gap]))
    fl = uid("flat"); nodes.append(helper.make_node("Flatten", [gap], [fl], axis=1))
    for i, last in [(0, False), (3, False), (6, True)]:
        o = uid("fc")
        nodes.append(helper.make_node("Gemm", [fl, const(uid("fcW"), sd[f"fc.{i}.weight"]),
                                               const(uid("fcB"), sd[f"fc.{i}.bias"])], [o], transB=1))
        fl = o if last else relu(o)   # Dropout = identité en inférence
    nodes.append(helper.make_node("Softmax", [fl], ["probabilities"], axis=1))

    graph = helper.make_graph(nodes, "pneumonie_resnet18",
        [helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, 3, 224, 224])],
        [helper.make_tensor_value_info("probabilities", TensorProto.FLOAT, [1, 2])], inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    return model

if __name__ == "__main__":
    # usage : python build_onnx_notorch.py best_model.pth pneumonie_resnet18_v1.onnx
    sd = load_state_dict(sys.argv[1])
    out = sys.argv[2] if len(sys.argv) > 2 else "pneumonie_resnet18_v1.onnx"
    onnx.save(build(sd, fold_bn=True, fp16_storage=True), out)
    print("modèle écrit :", out)
