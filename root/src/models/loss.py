from abc import ABC, abstractmethod

import tensorflow as tf 

class Loss(ABC):
    @abstractmethod
    def __call__(self, target: tf.Tensor, prediction: tf.Tensor) -> tf.Tensor: pass

class PermInvariantLossMin(Loss):
    def __call__(self, target: tf.Tensor, prediction: tf.Tensor) -> tf.Tensor:
        # a и b - реальные корни квадратного уравления
        # x1 и x2 - предсказанные моделью корни
        # split разбивает значение тензора на список подтензоров
        a_re, a_im, b_re, b_im =  tf.split(
            value=target, num_or_size_splits=4, axis=-1
        )
        x1_re, x1_im, x2_re, x2_im =  tf.split(
            value=prediction, num_or_size_splits=4, axis=-1
        )

        # complex преобразует два числа (действительную и мнимую часть 
        # комплексного числа) в одно число
        a = tf.complex(a_re, a_im)
        b = tf.complex(b_re, b_im)

        x1 = tf.complex(x1_re, x1_im)
        x2 = tf.complex(x2_re, x2_im)

        E_ab = tf.square(tf.abs(x1 - a)) + tf.square(tf.abs(x2 - b))
        E_ba = tf.square(tf.abs(x1 - b)) + tf.square(tf.abs(x2 - a))

        loss_per_sample= tf.minimum(E_ab, E_ba)
        
        return tf.reduce_mean(loss_per_sample) 



        