
import tensorflow.keras as K

from K.models import Model
from tf.keras.applications.vgg16 import VGG16  # Only needed if you use VGG16


def mse(y_true, y_pred):
    return K.losses.mean_squared_error(y_true, y_pred)

def build_vgg_loss(subresolution=160):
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


vgg_model = build_vgg_loss()  # ugly... but it works

@K.saving.register_keras_serializable()
def mix_mse_perceptual(y_true, y_pred):
    alphap = 0.5
    alphap2 = 0.5
    alphap3 = 0.5
    y_true = K.ops.concatenate((y_true, y_true, y_true), axis=-1)
    y_pred = K.ops.concatenate((y_pred, y_pred, y_pred), axis=-1)

    vgg = VGG16(include_top=False, weights="imagenet", input_shape=(160, 160, 3))

    loss_model = Model(inputs=vgg.input, outputs=vgg.get_layer("block1_conv1").output)
    loss_model.trainable = False
    perceptual = K.ops.mean(K.ops.square(loss_model(y_true) - loss_model(y_pred)))

    loss_model = Model(inputs=vgg.input, outputs=vgg.get_layer("block1_conv2").output)
    loss_model.trainable = False
    perceptual2 = K.ops.mean(K.ops.square(loss_model(y_true) - loss_model(y_pred)))

    loss_model = Model(inputs=vgg.input, outputs=vgg.get_layer("block2_conv2").output)
    loss_model.trainable = False
    perceptual3 = K.ops.mean(K.ops.square(loss_model(y_true) - loss_model(y_pred)))

    mix = alphap * perceptual + alphap2 * perceptual2 + alphap3 * perceptual3
    mix = K.ops.mean(K.ops.square(y_true - y_pred))
    return mix

@K.saving.register_keras_serializable()
def coeff_determination(y_true, y_pred, eps=1e-8):    
    # kind of accuracy metric for regression problems : see Gillet+19
    SS_res = K.ops.sum(K.ops.square(y_true - y_pred))
    SS_tot = K.ops.sum(K.ops.square(y_true - K.ops.mean(y_true)))
    return 1.0 - SS_res / (SS_tot + eps)

@K.saving.register_keras_serializable()
def flux_coeff_determination(y_true, y_pred, eps=1e-8):
    # kind of accuracy metric for regression problems : see Gillet+19
    SS_res = K.ops.sum(K.ops.square(y_true[...,1] - y_pred[...,1]))
    SS_tot = K.ops.sum(K.ops.square(y_true[...,1] - K.ops.mean(y_true[...,1])))
    return 1.0 - SS_res / (SS_tot + eps)

@K.saving.register_keras_serializable()
def mass_coeff_determination(y_true, y_pred, eps=1e-8):

    # kind of accuracy metric for regression problems : see Gillet+19
    SS_res = K.ops.sum(K.ops.square(y_true[...,0] - y_pred[...,0]))
    SS_tot = K.ops.sum(K.ops.square(y_true[...,0] - K.ops.mean(y_true[...,0])))

    return 1.0 - SS_res / (SS_tot + eps)


@K.saving.register_keras_serializable()
def age_coeff_determination(y_true, y_pred, eps=1e-8):

    # kind of accuracy metric for regression problems : see Gillet+19
    SS_res = K.ops.sum(K.ops.square(y_true[...,0] - y_pred[...,0]))
    SS_tot = K.ops.sum(K.ops.square(y_true[...,0] - K.ops.mean(y_true[...,0])))

    return 1.0 - SS_res / (SS_tot + eps)

@K.saving.register_keras_serializable()
def dis_coeff_determination(y_true, y_pred, eps=1e-8):
    # kind of accuracy metric for regression problems : see Gillet+19
    SS_res = K.ops.sum(K.ops.square(y_true[...,1] - y_pred[...,1]))
    SS_tot = K.ops.sum(K.ops.square(y_true[...,1] - K.ops.mean(y_true[...,1])))

    return 1.0 - SS_res / (SS_tot + eps)

@K.saving.register_keras_serializable() #WARNING renamed to _old -> this is the main one. Change names of the sum versions to use this
def mass_loss(y_true, y_pred):
    return K.losses.mean_squared_error(y_true[...,0], y_pred[...,0])

@K.saving.register_keras_serializable()
def flux_loss(y_true, y_pred):
    return K.losses.mean_squared_error(y_true[...,1], y_pred[...,1])

@K.saving.register_keras_serializable()
def age_loss(y_true, y_pred):
    return K.losses.mean_squared_error(y_true[...,0], y_pred[...,0])

@K.saving.register_keras_serializable()
def dis_loss(y_true, y_pred):
    return K.losses.mean_squared_error(y_true[...,1], y_pred[...,1])


@K.saving.register_keras_serializable()
def combined_loss(y_true, y_pred, weight = 0.5):
    #mass_loss_ = K.losses.mean_squared_error(y_true[...,0], y_pred[...,0])
    #flux_loss_ = K.losses.mean_squared_error(y_true[...,1], y_pred[...,1])
    flux_loss_ = flux_loss(y_true, y_pred)
    mass_loss_ = mass_loss(y_true, y_pred)
    
    combined = weight*mass_loss_ + (1 - weight) * flux_loss_

    return combined

@K.saving.register_keras_serializable()
def combined_loss_dage(y_true, y_pred, weight = 0.5):
    
    age_loss_ = age_loss(y_true, y_pred)
    dis_loss_ = dis_loss(y_true, y_pred)

    combined = weight*age_loss_ + (1 - weight) * dis_loss_

    return combined