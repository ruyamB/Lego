"""Save and load a model together with its vocabulary."""

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from lego.model import Config, Lego
from lego.tokenizer import WordTokenizer


def save(path, model, tokenizer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {name: p.value for name, p in model.parameters().items()}
    about = json.dumps({"config": asdict(model.config), "words": tokenizer.words})
    np.savez(path, about=np.array(about), **arrays)


def load(path):
    with np.load(path, allow_pickle=False) as saved:
        about = json.loads(str(saved["about"]))
        model = Lego(Config(**about["config"]), np.random.default_rng(0))
        for name, parameter in model.parameters().items():
            if saved[name].shape != parameter.value.shape:
                raise ValueError(f"{name}: saved shape does not match the model")
            parameter.value[...] = saved[name]
    return model, WordTokenizer(about["words"])
