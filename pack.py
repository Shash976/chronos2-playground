"""Write a 4-bit model as a truly packed file, and read it back.

    python pack.py chronos2_gptq chronos2_gptq-packed        # model names in models.json

The file holds, for each quantized layer, two 4-bit codes per byte and one 32-bit scale per group
of weights, and every other tensor of the model as released. Packing is lossless: each unpacked
weight must equal the input weight, or nothing is written.
"""

import sys

import numpy as np

QMAX = 7  # codes run from -7 to 7


def find_codes(groups):
    """groups: float32 (n, size). Returns codes and one scale per group, with codes * scale
    equal to the input."""
    largest = np.abs(groups).max(1)
    codes = np.zeros(groups.shape, np.int8)
    scales = np.zeros(len(groups), np.float32)
    todo = largest > 0  # an all-zero group keeps codes and scale of zero
    for k in range(QMAX, 0, -1):  # the largest value of a group has code k
        for ulps in (0, 1, -1, 2, -2):
            index = np.flatnonzero(todo)
            if not len(index):
                return codes, scales
            s = largest[index] / np.float32(k)
            for _ in range(abs(ulps)):
                s = np.nextafter(s, np.float32(np.inf if ulps > 0 else 0))
            q = np.clip(np.rint(groups[index] / s[:, None]), -QMAX, QMAX)
            exact = (q.astype(np.float32) * s[:, None] == groups[index]).all(1)
            codes[index[exact]], scales[index[exact]] = q[exact], s[exact]
            todo[index[exact]] = False
    if todo.any():
        raise SystemExit(f"{todo.sum()} groups are not 4-bit values; nothing was written")
    return codes, scales


def pack_layer(weight):
    rows, cols = weight.shape
    group = 128 if cols % 128 == 0 else cols
    codes, scales = find_codes(weight.reshape(-1, group))
    u = (codes.reshape(-1) + QMAX).astype(np.uint8)
    if u.size % 2:
        u = np.append(u, np.uint8(QMAX))
    return u[0::2] | (u[1::2] << 4), scales


def unpack_layer(packed, scales, shape):
    u = np.stack([packed & 15, packed >> 4], 1).reshape(-1)[:shape[0] * shape[1]]
    groups = (u.astype(np.int8) - QMAX).astype(np.float32).reshape(len(scales), -1)
    return (groups * scales[:, None]).reshape(shape)


def read(path):
    """A packed file -> (quantized weights, other tensors), ready to load into the model."""
    import torch
    from safetensors import safe_open

    weights, others = {}, {}
    with safe_open(path, framework="pt") as f:
        keys = set(f.keys())
        for key in keys:
            if key.endswith("::codes"):
                layer = key[:-len("::codes")]
                shape = f.get_tensor(layer + "::shape").tolist()
                w = unpack_layer(f.get_tensor(key).numpy(), f.get_tensor(layer + "::scales").numpy(),
                                 shape)
                weights[layer] = torch.from_numpy(w)
            elif "::" not in key:
                others[key] = f.get_tensor(key)
    return weights, others


def main():
    import torch
    from safetensors.torch import save_file

    import play

    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    source, target = sys.argv[1:]
    path = play.resolve(play.MODELS[target]["packed"])
    model = play.load_model("chronos2", gpu=False, batch=1)
    weights = model._weights(source)
    quantized = {f"{layer}.weight" for layer in weights}
    tensors = {k: v.detach().cpu().clone().contiguous()
               for k, v in model.pipe.model.state_dict().items() if k not in quantized}
    for layer, w in weights.items():
        codes, scales = pack_layer(w.numpy())
        tensors[layer + "::codes"] = torch.from_numpy(codes)
        tensors[layer + "::scales"] = torch.from_numpy(scales)
        tensors[layer + "::shape"] = torch.tensor(w.shape)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    save_file(tensors, str(temporary))
    back = read(str(temporary))[0]
    differ = [k for k, w in weights.items() if not torch.equal(back[k], w)]
    if differ or set(back) != set(weights):
        temporary.unlink()
        raise SystemExit(f"unpacked weights differ in {differ[:3]}; nothing was written")
    temporary.replace(path)
    print(f"{path}\n{len(weights)} layers packed, all unpack to exactly the {source} weights\n"
          f"size: {path.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
