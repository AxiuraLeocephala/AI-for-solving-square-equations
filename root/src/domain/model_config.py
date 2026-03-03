from dataclasses import dataclass
from typing import overload, Literal, Tuple, Optional

Activation = Literal[
    "exponential", "gelu", "hard_sigmoid",
    "hard_silu", "hard_swish", "leaky_relu",
    "linear", "log_softmax", "mish", 
    "relu6", "sigmoid", "silu",
    "softplus", "softsign", "swish",
    "tanh"
]
OptimizerType = Literal[
    "ada_delta", "ada_factor", "ada_grad",
    "adam", "adam_w", "adam_ax",
    "ftrl", "lion", "nadam", 
    "rms_prop", "sgd"
]

DeviceType = Literal["cpu", "gpu", "auto"]

@dataclass(frozen=True)
class ModelConfig:
    "Конфигурация архитектуры сети"
    
    input_size: int # Количество входов
    hidden_layers: Tuple[int, ...] # Количество слоев
    output_size: int # Количество выходов

    activation: Activation # Функция активации узла сети
    use_bias: bool # Использовать смещение?
    dropout_rate: float # Процент отсева

@dataclass(frozen=True)
class TrainingConfig:
    "Конфигурация процесса обучения"

    batch_size: int  # Размер партии
    clipnorm: float # максимальная длина градиента
    clipvalue: float # максимальное значение градиента
    ema_momentum: float # конфициент импульса
    ema_overwrite_frequency: int # частота перезаписи переменных    
    epochs: int  # Количество эпох
    epsilon: float # Случайность в процедуре выбора действий в алгоримте 
    global_clipnorm: float # максимальное значение грдиентов всех весов модели
    gradient_acculation_steps: int # Чилов шагов накопления градиентов
    learning_rate: float  # Скорость обучения
    loss_scale_factor: float # Фактор, маштабирующий функцию потерь
    optimizer_type: OptimizerType  # Тип оптимизатора
    rho: float # Евклидово расстояние входного вектора x до точки, сопоставленной j-му нейрону
    shuffle: bool  # Использовать тасовку обучающих данных?
    weight_decay: float  # Значение изменения веса

@dataclass
class ExperimentConfig:
    "Конфигурация эксперимента"

    model_config: ModelConfig
    training_config: TrainingConfig

    seed: int
    device: DeviceType
    experiment_name: str

def validate_model_config(config: ModelConfig) -> None:
    "Доменный валидатор модели"

    if config.input_size <= 0:
        raise ValueError("input_size must be > 0")

    if config.output_size <= 0:
        raise ValueError("output_size must be > 0")

    if not config.hidden_layers:
        raise ValueError("hidden_layers must not be empty")

    if any(size <= 0 for size in config.hidden_layers):
        raise ValueError("hidden layer sizes must be > 0")

    if not (0.0 <= config.dropout_rate < 1.0):
        raise ValueError("dropout_rate must be in [0, 1)")