import os
os.environ["KERAS_BACKEND"] = "tensorflow"

import keras
from keras.models import Model
from keras.applications.vgg16 import VGG16  # Only needed if you use VGG16


import tensorflow as tf

@keras.saving.register_keras_serializable()
def mse(y_true, y_pred):
    return keras.losses.mean_squared_error(y_true, y_pred)

def build_vgg_loss(subresolution=300):
    vgg = VGG16(
        weights="imagenet",
        include_top=False,
        input_shape=(subresolution, subresolution, 3),
    )
    vgg_outputs = [
        vgg.get_layer("block1_conv1").output,
        vgg.get_layer("block1_conv2").output,
        vgg.get_layer("block2_conv2").output,
    ]
    model = Model(inputs=vgg.inputs, outputs=vgg_outputs)
    model.trainable = False
    return model

#vgg_model = build_vgg_loss()  # ugly... but it works

@keras.saving.register_keras_serializable()
def mix_mse_perceptual(y_true, y_pred):
    alpha_p1, alpha_p2, alpha_p3 = 0.5, 0.5, 0.5

    # duplicate images so it has 3 "color" channels (to fit VGG input)
    y_true = keras.ops.concatenate((y_true, y_true, y_true), axis=-1)
    y_pred = keras.ops.concatenate((y_pred, y_pred, y_pred), axis=-1)

    # Feed the VGG model
    out_vgg_true = vgg_model(y_true)
    out_vgg_pred = vgg_model(y_pred)

    # Get the loss terms for each output layer
    p1 = keras.ops.mean(keras.ops.square(out_vgg_true[0] - out_vgg_pred[0]))
    p2 = keras.ops.mean(keras.ops.square(out_vgg_true[1] - out_vgg_pred[1]))
    p3 = keras.ops.mean(keras.ops.square(out_vgg_true[2] - out_vgg_pred[2]))

    return alpha_p1 * p1 + alpha_p2 * p2 + alpha_p3 * p3


@keras.saving.register_keras_serializable()
def coeff_determination(y_true, y_pred, eps=1e-5):    
    # kind of accuracy metric for regression problems : see Gillet+19
    SS_res = keras.ops.sum(keras.ops.square(y_true - y_pred))
    SS_tot = keras.ops.sum(keras.ops.square(y_true - keras.ops.mean(y_true)))
    return 1.0 - SS_res / (SS_tot + eps)


@keras.saving.register_keras_serializable()
def mass_coeff_determination(y_true, y_pred, eps=1e-5):
    # kind of accuracy metric for regression problems : see Gillet+19
    SS_res = keras.ops.sum(keras.ops.square(y_true[...,0] - y_pred[...,0]))
    SS_tot = keras.ops.sum(keras.ops.square(y_true[...,0] - keras.ops.mean(y_true[...,0])))
    return 1.0 - SS_res / (SS_tot + eps)

@keras.saving.register_keras_serializable()
def flux_coeff_determination(y_true, y_pred, eps=1e-5):
    # kind of accuracy metric for regression problems : see Gillet+19
    SS_res = keras.ops.sum(keras.ops.square(y_true[...,1] - y_pred[...,1]))
    SS_tot = keras.ops.sum(keras.ops.square(y_true[...,1] - keras.ops.mean(y_true[...,1])))
    return 1.0 - SS_res / (SS_tot + eps)


@keras.saving.register_keras_serializable()
def age_coeff_determination(y_true, y_pred, eps=1e-5):
    # kind of accuracy metric for regression problems : see Gillet+19
    SS_res = keras.ops.sum(keras.ops.square(y_true[...,0] - y_pred[...,0]))
    SS_tot = keras.ops.sum(keras.ops.square(y_true[...,0] - keras.ops.mean(y_true[...,0])))
    return 1.0 - SS_res / (SS_tot + eps)

@keras.saving.register_keras_serializable()
def dis_coeff_determination(y_true, y_pred, eps=1e-5):
    # kind of accuracy metric for regression problems : see Gillet+19
    SS_res = keras.ops.sum(keras.ops.square(y_true[...,1] - y_pred[...,1]))
    SS_tot = keras.ops.sum(keras.ops.square(y_true[...,1] - keras.ops.mean(y_true[...,1])))
    return 1.0 - SS_res / (SS_tot + eps)

@keras.saving.register_keras_serializable() #WARNING renamed to _old -> this is the main one. Change names of the sum versions to use this
def mass_loss(y_true, y_pred):
    return keras.losses.mean_squared_error(y_true[...,0], y_pred[...,0])

@keras.saving.register_keras_serializable()
def flux_loss(y_true, y_pred):
    return keras.losses.mean_squared_error(y_true[...,1], y_pred[...,1])

@keras.saving.register_keras_serializable()
def combined_loss(y_true, y_pred, weight = 0.5):
    flux_loss_ = flux_loss(y_true, y_pred)
    mass_loss_ = mass_loss(y_true, y_pred)
    
    combined = weight*mass_loss_ + (1 - weight) * flux_loss_
    return combined


@keras.saving.register_keras_serializable()
def age_loss(y_true, y_pred):
    age_mse = keras.losses.mean_squared_error(y_true[...,0], y_pred[...,0])
    return age_mse

@keras.saving.register_keras_serializable()
def dis_loss(y_true, y_pred):
    dis_mse = keras.losses.mean_squared_error(y_true[...,1], y_pred[...,1])
    return dis_mse

@keras.saving.register_keras_serializable()
def combined_loss_dage(y_true, y_pred, weight = 0.5):
    age_loss_ = age_loss(y_true, y_pred)
    dis_loss_ = dis_loss(y_true, y_pred)

    combined = weight*age_loss_ + (1 - weight) * dis_loss_
    return combined



#Classes - helpful when additional arguments are passed, e.g. weights 

#TODO: Change the names of the functions and re-run everything
@keras.saving.register_keras_serializable()
class CombinedLoss(keras.losses.Loss):
    def __init__(self, weight=0.5, name='combined_loss', **kwargs):
        super().__init__(name=name, **kwargs)
        self.weight = weight

    def call(self, y_true, y_pred):
        return combined_loss(y_true, y_pred, self.weight)

    def get_config(self):
        config = super().get_config()
        config.update({
            'weight': self.weight,
        })
        return config

    @classmethod
    def from_config(cls, config):
        return cls(**config)

@keras.saving.register_keras_serializable()
class CombinedLossDage(keras.losses.Loss):
    def __init__(self, weight=0.5, name='combined_loss', **kwargs):
        super().__init__(name=name, **kwargs)
        self.weight = weight

    def call(self, y_true, y_pred):
        return combined_loss_dage(y_true, y_pred, self.weight)

    def get_config(self):
        config = super().get_config()
        config.update({
            'weight': self.weight,
        })
        return config
    
    @classmethod
    def from_config(cls, config):
        return cls(**config)


@keras.saving.register_keras_serializable()
class AgeLossMetric(keras.metrics.Metric):
    def __init__(self, name='age_loss', **kwargs):
        super().__init__(name=name, **kwargs)
        self.loss_fn = keras.losses.MeanSquaredError()
        self.total = self.add_weight(name='total', initializer='zeros')
        self.count = self.add_weight(name='count', initializer='zeros')

    def update_state(self, y_true, y_pred, sample_weight=None):
        loss = self.loss_fn(y_true[..., 0], y_pred[..., 0])
        self.total.assign_add(loss)
        self.count.assign_add(1.0)

    def result(self):
        return self.total / (self.count + keras.backend.epsilon())

    def reset_states(self):
        self.total.assign(0.0)
        self.count.assign(0.0)

@keras.saving.register_keras_serializable()
class DisLossMetric(keras.metrics.Metric):
    def __init__(self, name='dis_loss', **kwargs):
        super().__init__(name=name, **kwargs)
        self.loss_fn = keras.losses.MeanSquaredError()
        self.total = self.add_weight(name='total', initializer='zeros')
        self.count = self.add_weight(name='count', initializer='zeros')

    def update_state(self, y_true, y_pred, sample_weight=None):
        loss = self.loss_fn(y_true[..., 1], y_pred[..., 1])
        self.total.assign_add(loss)
        self.count.assign_add(1.0)

    def result(self):
        return self.total / (self.count + keras.backend.epsilon())

    def reset_states(self):
        self.total.assign(0.0)
        self.count.assign(0.0)

@keras.saving.register_keras_serializable()
class AgeCoeffDetermination(keras.metrics.Metric):
    def __init__(self, name='age_coeff_determination', **kwargs):
        super().__init__(name=name, **kwargs)
        self.ss_res = self.add_weight(name='ss_res', initializer='zeros')
        self.ss_tot = self.add_weight(name='ss_tot', initializer='zeros')

    def update_state(self, y_true, y_pred, sample_weight=None):
        y_true_dis = y_true[..., 0]
        y_pred_dis = y_pred[..., 0]
        mean_true = tf.reduce_mean(y_true_dis)

        ss_res_batch = tf.reduce_sum(tf.square(y_true_dis - y_pred_dis))
        ss_tot_batch = tf.reduce_sum(tf.square(y_true_dis - mean_true))

        self.ss_res.assign_add(ss_res_batch)
        self.ss_tot.assign_add(ss_tot_batch)

    def result(self):
        eps = 1e-8
        return 1.0 - self.ss_res / (self.ss_tot + eps)

    def reset_states(self):
        self.ss_res.assign(0.0)
        self.ss_tot.assign(0.0)


@keras.saving.register_keras_serializable()
class DisCoeffDetermination(keras.metrics.Metric):
    def __init__(self, name='dis_coeff_determination', **kwargs):
        super().__init__(name=name, **kwargs)
        self.ss_res = self.add_weight(name='ss_res', initializer='zeros')
        self.ss_tot = self.add_weight(name='ss_tot', initializer='zeros')

    def update_state(self, y_true, y_pred, sample_weight=None):
        y_true_dis = y_true[..., 1]
        y_pred_dis = y_pred[..., 1]
        mean_true = tf.reduce_mean(y_true_dis)

        ss_res_batch = tf.reduce_sum(tf.square(y_true_dis - y_pred_dis))
        ss_tot_batch = tf.reduce_sum(tf.square(y_true_dis - mean_true))

        self.ss_res.assign_add(ss_res_batch)
        self.ss_tot.assign_add(ss_tot_batch)

    def result(self):
        eps = 1e-8
        return 1.0 - self.ss_res / (self.ss_tot + eps)

    def reset_states(self):
        self.ss_res.assign(0.0)
        self.ss_tot.assign(0.0)