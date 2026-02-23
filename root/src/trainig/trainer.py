from typing import List
from dataclasses import dataclass

import tensorflow as tf
import keras as kr
import numpy as np

from root.src.domain.model_config import ExperimentConfig, validate_model_config, DeviceType
from root.src.infrastructure.ml import build_optimizer

@dataclass
class TrainingHistory:
    train_loss: List[float]
    train_accuracy: List[float]
    val_loss: List[float]
    val_accurancy: List[float]

class Trainer:
    def __init__(
            self,
            model: kr.Model, experiment_config: ExperimentConfig
        ):
        validate_model_config(experiment_config.model_config)

        self.model = model
        self.experiment_config = experiment_config
        self.training_history = TrainingHistory([], [], [], [])

        self._set_seed(self.experiment_config.seed)
        self._configure_device(self.experiment_config.device)

        self.optimizer = self._build_optimizer()

    
    def _set_seed(self, seed: int) -> None:
        """
            seed необходим для обеспечения воспроизводимости результатов.
            Он инициализирует генератор случайных числе таким образом, чтобы
            при повторной генерации получить ту же последовательность чисел, 
            что и при первой
        """
        np.random.seed(seed)
        tf.random.set_seed(seed)

    def _configure_device(self, device: DeviceType) -> None:
        match device:
            case "cpu":
                tf.config.set_visible_device([], "CPU")
            case "gpu":
                tf.config.set_visible_device([], "GPU")
            case "auto":
                pass

    def _build_optimizer(self) -> kr.optimizers.Optimizer:
        lr = self.experiment_config.training_config.learning_rate
        wd = self.experiment_config.training_config.weight_decay

        optimizer = build_optimizer(
            self.experiment_config.training_config.optimizer_type,
            
        )