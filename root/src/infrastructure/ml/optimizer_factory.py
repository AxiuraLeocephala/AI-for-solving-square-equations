from typing import overload

import keras.optimizers as opt
import keras as kr

from root.src.domain.model_config import OptimizerType

OPTIMIZERS = {
    "ada_delta": opt.Adadelta,
    "ada_factor": opt.Adafactor,
    "ada_grad": opt.Adagrad,
    "adam": opt.Adam,
    "adam_w": opt.AdamW,
    "adam_ax": opt.Adamax,
    "ftrl": opt.Ftrl,
    "lion": opt.Lion,
    "nadam": opt.Nadam,
    "rms_prop": opt.RMSprop,
    "sgd": opt.SGD,
}

class BuildOptimizer:
    def __init__(self, optimizer_name: OptimizerType, **kwargs):
        try:
            optimizer_cls = OPTIMIZERS[optimizer_name]
        except KeyError:
            raise KeyError(f"Unknown optimizer: {optimizer_name}")