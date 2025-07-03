import os
os.environ["KERAS_BACKEND"] = "tensorflow"

import keras
from keras.models import Model
from keras.applications.vgg16 import VGG16  # Only needed if you use VGG16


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
def coeff_determination(y_true, y_pred, eps=1e-8):    
    # kind of accuracy metric for regression problems : see Gillet+19
    SS_res = keras.ops.sum(keras.ops.square(y_true - y_pred))
    SS_tot = keras.ops.sum(keras.ops.square(y_true - keras.ops.mean(y_true)))
    return 1.0 - SS_res / (SS_tot + eps)

@keras.saving.register_keras_serializable()
def flux_coeff_determination(y_true, y_pred, eps=1e-8):
    # kind of accuracy metric for regression problems : see Gillet+19
    SS_res = keras.ops.sum(keras.ops.square(y_true[...,1] - y_pred[...,1]))
    SS_tot = keras.ops.sum(keras.ops.square(y_true[...,1] - keras.ops.mean(y_true[...,1])))
    return 1.0 - SS_res / (SS_tot + eps)

@keras.saving.register_keras_serializable()
def mass_coeff_determination(y_true, y_pred, eps=1e-8):

    # kind of accuracy metric for regression problems : see Gillet+19
    SS_res = keras.ops.sum(keras.ops.square(y_true[...,0] - y_pred[...,0]))
    SS_tot = keras.ops.sum(keras.ops.square(y_true[...,0] - keras.ops.mean(y_true[...,0])))

    return 1.0 - SS_res / (SS_tot + eps)


@keras.saving.register_keras_serializable()
def age_coeff_determination(y_true, y_pred, eps=1e-8):

    # kind of accuracy metric for regression problems : see Gillet+19
    SS_res = keras.ops.sum(keras.ops.square(y_true[...,0] - y_pred[...,0]))
    SS_tot = keras.ops.sum(keras.ops.square(y_true[...,0] - keras.ops.mean(y_true[...,0])))

    return 1.0 - SS_res / (SS_tot + eps)

@keras.saving.register_keras_serializable()
def dis_coeff_determination(y_true, y_pred, eps=1e-8):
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
def age_loss(y_true, y_pred):
    return keras.losses.mean_squared_error(y_true[...,0], y_pred[...,0])

@keras.saving.register_keras_serializable()
def dis_loss(y_true, y_pred):
    return keras.losses.mean_squared_error(y_true[...,1], y_pred[...,1])

@keras.saving.register_keras_serializable()
def combined_loss(y_true, y_pred, weight = 0.5):
    flux_loss_ = flux_loss(y_true, y_pred)
    mass_loss_ = mass_loss(y_true, y_pred)
    
    combined = weight*mass_loss_ + (1 - weight) * flux_loss_

    return combined

@keras.saving.register_keras_serializable()
def combined_loss_dage(y_true, y_pred, weight = 0.5):
    age_loss_ = age_loss(y_true, y_pred)
    dis_loss_ = dis_loss(y_true, y_pred)

    combined = weight*age_loss_ + (1 - weight) * dis_loss_

    return combined