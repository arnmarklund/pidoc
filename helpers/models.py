import numpy as np

import tensorflow as tf
import tensorflow.keras as K
from tf.keras.models import Model
from tf.keras.applications.vgg16 import VGG16  # Only needed if you use VGG16
from tf.keras.layers import (
    Input, Conv2D, MaxPooling2D, UpSampling2D, Concatenate, BatchNormalization, concatenate,
    SpatialDropout2D, Activation, Flatten, Dropout, Dense, Layer, Add, Multiply, Resizing)


def encoder(input_layer, dp=10.0 ** (-2.5) ):

    #input_source = Input(shape=(subresolution, subresolution, 1)) moved

    def filters_pair_conv(inp, nfilter, dp):
        c1 = Conv2D(nfilter, (3, 3), activation="relu", padding="same")(inp)
        c1 = BatchNormalization()(c1)
        c1 = SpatialDropout2D(dp)(c1)
        c2 = Conv2D(nfilter, (3, 3), activation="relu", padding="same")(c1)
        c2 = BatchNormalization()(c2)
        c2 = SpatialDropout2D(dp)(c2)
        c2 = concatenate([c2, c1])
        c2 = MaxPooling2D((2, 2), padding="same")(c2)
        return c1, c2

    # original 8 layers
    # create filter for the source field
    S1, S2 = filters_pair_conv(input_layer, 32, dp)
    S3, S4 = filters_pair_conv(S2, 64, dp)
    S5, S6 = filters_pair_conv(S4, 128, dp)
    S7, encoded = filters_pair_conv(S6, 128, dp)
    print('Encoded shape', encoded.shape)
    return encoded, [S1, S2, S3, S4, S5, S6, S7]

def decoder(encoded_source, encoded_dens, source_connections, dens_connections, output_name, dp=0.1):
    
    def filters_pair_deconv(inp, nfilter1, nfilter2, dconc1, sconc1, dconc2, sconc2, dp):
        dc1 = Conv2D(nfilter1, (3, 3), activation="relu", padding="same")(inp)
        dc1 = BatchNormalization()(dc1)
        dc1 = SpatialDropout2D(dp)(dc1)
        dc1 = UpSampling2D((2, 2))(dc1)
        
        dc1 = Resizing(dconc1.shape[1], dconc1.shape[2])(dc1) #Ensure the same shape
        dc2 = concatenate([dc1, dconc1, sconc1])
        
        dc3 = Conv2D(nfilter2, (3, 3), activation="relu", padding="same")(dc2)
        dc3 = BatchNormalization()(dc3)
        dc3 = SpatialDropout2D(dp)(dc3)
        
        dc3 = Resizing(dconc2.shape[1], dconc2.shape[2])(dc3)
        dc3 = concatenate([dc3, dconc2, sconc2])
        return dc3

    def filters_single_deconv(inp, nfilter1, dconc1, sconc1, dp):
        dc1 = Conv2D(nfilter1, (3, 3), activation="relu", padding="same")(inp)
        dc1 = BatchNormalization()(dc1)
        dc1 = SpatialDropout2D(dp)(dc1)
        dc1 = UpSampling2D((2, 2))(dc1)
        
        dc1 = Resizing(dconc1.shape[1], dconc1.shape[2])(dc1)
        dc1 = concatenate([dc1, dconc1, sconc1])
        return dc1

    S1, S2, S3, S4, S5, S6, S7 = source_connections #From encoder
    D1, D2, D3, D4, D5, D6, D7 = dens_connections   
    
    X1 = concatenate([encoded_source, encoded_dens])
    print('X1 shape:', X1.shape)
    # deconvolution
    X2 = filters_pair_deconv(X1, 128, 128, D7, S7, D6, S6, dp)
    print('X2 shape:', X2.shape)
    print(f'Encoded sources; D7:{D7.shape} ; S7:{S7.shape} ; D6:{D6.shape} ; S6:{S6.shape}')
    X3 = filters_pair_deconv(X2, 128, 64, D5, S5, D4, S4, dp)
    print('X3 shape:', X3.shape)
    print(f'Encoded sources; D5:{D5.shape} ; S5:{S5.shape} ; D4:{D4.shape} ; S4:{S4.shape}')
    X4 = filters_pair_deconv(X3, 64, 32, D3, S3, D2, S2, dp)
    print('X4 shape:', X4.shape)
    print(f'Encoded sources; D:{D3.shape} ; S3:{S3.shape} ; D2:{D2.shape} ; S2:{S2.shape}')
    X5 = filters_single_deconv(X4, 32, D1, S1, dp)
    print('X5 shape:', X5.shape)
    print(f'Encoded sources; D1:{D1.shape} ; S1:{S1.shape}')
    # decoder
    decoded = Conv2D(1, (3, 3), activation="linear", padding="same", name=output_name)(X5)
    
    return decoded


def decoder_modified(encoded_source, encoded_dens, encoded_comb,
            source_connections, dens_connections, comb_connections,
            output_name, dp=0.1):
    
    def filters_triple_deconv(inp, nfilter1, nfilter2, dconc1, sconc1, cconc1, dconc2, sconc2, cconc2, dp):
        dc1 = Conv2D(nfilter1, (3, 3), activation="relu", padding="same")(inp)
        dc1 = BatchNormalization()(dc1)
        dc1 = SpatialDropout2D(dp)(dc1)
        dc1 = UpSampling2D((2, 2))(dc1)
        dc1 = Resizing(dconc1.shape[1], dconc1.shape[2])(dc1)
        dc2 = concatenate([dc1, dconc1, sconc1, cconc1])  # include combined skip
        
        dc3 = Conv2D(nfilter2, (3, 3), activation="relu", padding="same")(dc2)
        dc3 = BatchNormalization()(dc3)
        dc3 = SpatialDropout2D(dp)(dc3)
        dc3 = Resizing(dconc2.shape[1], dconc2.shape[2])(dc3)
        dc3 = concatenate([dc3, dconc2, sconc2, cconc2])  # include combined skip
        return dc3

    def filters_single_deconv(inp, nfilter1, dconc1, sconc1, cconc1, dp):
        dc1 = Conv2D(nfilter1, (3, 3), activation="relu", padding="same")(inp)
        dc1 = BatchNormalization()(dc1)
        dc1 = SpatialDropout2D(dp)(dc1)
        dc1 = UpSampling2D((2, 2))(dc1)

        dc1 = Resizing(dconc1.shape[1], dconc1.shape[2])(dc1)
        dc1 = concatenate([dc1, dconc1, sconc1, cconc1])  # include combined skip
        return dc1

    # Unpack skip connections
    S1, S2, S3, S4, S5, S6, S7 = source_connections
    D1, D2, D3, D4, D5, D6, D7 = dens_connections
    C1, C2, C3, C4, C5, C6, C7 = comb_connections

    # Combine encodings
    X1 = concatenate([encoded_source, encoded_dens, encoded_comb])
    X2 = filters_triple_deconv(X1, 128, 128, D7, S7, C7, D6, S6, C6, dp)
    X3 = filters_triple_deconv(X2, 128, 64,  D5, S5, C5, D4, S4, C4, dp)
    X4 = filters_triple_deconv(X3, 64,  32,  D3, S3, C3, D2, S2, C2, dp)
    X5 = filters_single_deconv(X4, 32, D1, S1, C1, dp)

    decoded = Conv2D(1, (3, 3), activation="linear", padding="same", name=output_name)(X5)

    return decoded



def CNN_CMD(input_CMDs, dp = 10**(-2.5)): 
        
    def CMD_branch(input_CMDs, iteration, dp=0.01):
        x = Conv2D(16, (5, 5), activation="relu", name=f"Conv-CMD-1-{iteration}", padding="valid")(input_CMDs)
        x = BatchNormalization()(x)
        x = MaxPooling2D(pool_size=(2, 2), name=f"Pool-CMD-1-{iteration}")(x)
        x = SpatialDropout2D(dp)(x)

        x = Conv2D(32, (3, 3), activation="relu", name=f"Conv-CMD-2-{iteration}", padding="valid")(x)
        x = BatchNormalization()(x)
        x = MaxPooling2D(pool_size=(2, 2), name=f"Pool-CMD-2-{iteration}")(x)
        x = SpatialDropout2D(dp)(x)

        x = Flatten(name=f"Flat-CMD-{iteration}")(x)
        x = Dense(32, activation="relu", name=f"Dens-CMD-{iteration}")(x)
        x = BatchNormalization()(x)
        x = Dropout(dp)(x)
        return x

    if len(input_CMDs) == 1:
        input_CMDs1 = input_CMDs
        ver = 1
    elif len(input_CMDs) == 2:
        input_CMDs1, input_CMDs2 = input_CMDs
        ver = 2
    elif len(input_CMDs) == 3:
        input_CMDs1, input_CMDs2, input_CMDs3 = input_CMDs
        ver = 3
    
    encoded_CMD1 = CMD_branch(input_CMDs1, 1, dp)
    if ver > 1:
        encoded_CMD2 = CMD_branch(input_CMDs2, 2, dp)
    else:
        combined_input = encoded_CMD1

    if ver > 2:
        encoded_CMD3 = CMD_branch(input_CMDs3, 3, dp)
        combined_input = Concatenate(axis=-1)([encoded_CMD1, encoded_CMD2, encoded_CMD3])
    elif ver > 1:
        combined_input = Concatenate(axis=-1)([encoded_CMD1, encoded_CMD2])

    if ver > 2:
        D4  = Dense(64, activation='relu', name='Dense-4')(combined_input) 
        D4  = BatchNormalization()(D4)
        D4  = Dropout(0.1)(D4)
    else:
        D4  = combined_input

    if ver > 1:
        D5  = Dense(32, activation='relu', name='Dense-5')(D4) 
        D5  = BatchNormalization()(D5)
        D5  = Dropout(0.1)(D5)
    else:
        D5  = combined_input

    D6  = Dense(16, activation='relu', name='Dense-f')(D5)
    D6  = BatchNormalization()(D6)
    D6  = Dropout(0.1)(D6)
    
    out = Dense(2, activation='linear', name='Out')(D6)

    return out

def network_CNN(subresolution, dp=10.0 ** (-2.5), ver = 1):
    return

def network_CNN_CMD(cmdresolution, dp=10.0 ** (-2.5), ver = 1):

    # Inputs
    input_CMDs1 = Input(shape=(cmdresolution, cmdresolution, 3))
    
    if ver > 1:
        input_CMDs2 = Input(shape=(cmdresolution, cmdresolution, 3))
        cnn_outputs = CNN_CMD((input_CMDs1, input_CMDs2), dp) 

        model   = Model(inputs  = [input_CMDs1, input_CMDs2],
                        outputs =  cnn_outputs)

    elif ver > 2:
        input_CMDs3 = Input(shape=(cmdresolution, cmdresolution, 3))
        cnn_outputs = CNN_CMD((input_CMDs1, input_CMDs2, input_CMDs3), dp) 
        
        model   = Model(inputs  = [input_CMDs1, input_CMDs2, input_CMDs3],
                        outputs =  cnn_outputs)
    else:

        #CNN
        cnn_outputs = CNN_CMD(input_CMDs1, dp) 

        # Model
        model   = Model(inputs  = input_CMDs1,
                        outputs = cnn_outputs)
        
    return model



def network_CED(subresolution, dp=10.0 ** (-2.5), ver = 1):
    return

def network_CED_CMD(subresolution, cmdresolution, dp=10.0 ** (-2.5), ver = 1):
    return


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