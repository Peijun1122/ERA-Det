import re
from pathlib import Path

import torch

NEW_MODULES = ("mdl.era.", "mdl.rgb_pool.")  # routing modules and the pooling of the RGB pyramid
CLASS_ROWS = re.compile(r"^mdl\.(yolox_head\.cls_preds\.\d+|era\.levels\.\d+\.aux_[re])\.(weight|bias)$")


def read_weights(path):
    """Detector weights (mdl.*) of a file: the moving average of a checkpoint of train.py, or the released weights."""
    checkpoint = torch.load(Path(path), map_location="cpu", weights_only=False)
    state = checkpoint.get("state_dict", checkpoint)
    ema = {"mdl." + k[len("ema_mdl."):]: v for k, v in state.items() if k.startswith("ema_mdl.")}
    return ema or state


def load_eval_weights(module, path):
    """Weights of the detector to evaluate."""
    module.load_state_dict(read_weights(path))


def map_class_rows(state, own, class_map):
    """Class-specific tensors (classification convolutions of the head, single-modality classifiers) of a checkpoint
    with another label set: row j of the new tensor is the mean of the checkpoint rows class_map[j]."""
    out = dict(state)
    for k, v in state.items():
        if not CLASS_ROWS.match(k) or k not in own or own[k].shape == v.shape:
            continue
        assert own[k].shape[1:] == v.shape[1:] and len(class_map) == own[k].shape[0], (k, v.shape, own[k].shape)
        out[k] = torch.stack([v[rows].mean(0) for rows in class_map])
    return out


def init_from_checkpoint(module, path, class_map=None):
    """Start of the fine-tuning: every tensor of the checkpoint is loaded; only NEW_MODULES may be missing from it and
    keep their initialisation. class_map: see map_class_rows, for a checkpoint with another label set."""
    state = read_weights(path)
    own = module.state_dict()
    if class_map is not None:
        state = map_class_rows(state, own, class_map)
    unexpected = sorted(set(state) - set(own))
    assert not unexpected, f"unexpected tensors in {path}: {unexpected[:10]}"
    missing = sorted(k for k in set(own) - set(state) if not k.startswith(("ema_mdl.", *NEW_MODULES)))
    assert not missing, f"tensors missing from {path}: {missing[:10]}"
    module.load_state_dict({**own, **state})
    print(f"[weights] initialised from {path}: {len(state)} tensors")
