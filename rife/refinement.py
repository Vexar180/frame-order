"""One pass over the metadata-reviewed order using RIFE 4.25 Lite on CPU."""
from collections import deque
from functools import lru_cache
from pathlib import Path

from .thumbnails import pixels
import torch
from torch.nn.functional import pad

from .IFNet_HDv3 import IFNet


@lru_cache(maxsize=1)
def network():
    torch.set_num_threads(2)
    net = IFNet().cpu().eval()
    weights = torch.load(Path(__file__).with_name("flownet.pkl"),
                         map_location="cpu", weights_only=True)
    net.load_state_dict({key: weights["module." + key] for key in net.state_dict()})
    return net


def thumbnail(path):
    return torch.from_numpy(pixels(path)).permute(2, 0, 1).float() / 255


@torch.inference_mode()
def refine(directory, order):
    result = list(order)
    window = deque(maxlen=4)
    next_allowed = 1
    times = torch.tensor([1/3, 2/3]).reshape(2, 1, 1, 1)
    for end, name in enumerate(order):
        window.append(thumbnail(directory / name))
        i = end - 2
        if i < next_allowed:
            continue
        a, b, c, d = window
        outer = pad(torch.cat((a, d))[None], (0, 0, 0, 48), mode="replicate")
        predictions = network()(outer.expand(2, -1, -1, -1), times, [32, 16, 8, 4, 1])[2][-1]
        early, late = predictions[:, :, :80, :]
        if (early-c).abs().mean() < (early-b).abs().mean() and (late-b).abs().mean() < (late-c).abs().mean():
            result[i], result[i+1] = result[i+1], result[i]
            next_allowed = i + 3
    return result
