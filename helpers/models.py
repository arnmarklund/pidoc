import os
os.environ["KERAS_BACKEND"] = "tensorflow"
import numpy as np

import keras
from keras.models import Model

import tensorflow as tf

from keras.layers import (
    Input, 
    Conv2D, 
    MaxPooling2D,
    UpSampling2D, 
    Concatenate, 
    BatchNormalization, 
    concatenate,
    SpatialDropout2D, 
    Activation, 
    Flatten, 
    Dropout, 
    Dense, 
    Layer, 
    Add, 
    Multiply, 
    Resizing)


# =======================
# Functions
# =======================

def filters_single_deconv(inp, nfilter1, dconc1, sconc1, cconc1, dp):
    dc1 = Conv2D(nfilter1, (3, 3), activation="relu", padding="same")(inp)
    dc1 = BatchNormalization()(dc1)
    dc1 = SpatialDropout2D(dp)(dc1)
    dc1 = UpSampling2D((2, 2))(dc1)
    dc1 = Resizing(dconc1.shape[1], dconc1.shape[2])(dc1)
    dc1 = concatenate([dc1, dconc1, sconc1, cconc1])
    return dc1

def filters_single_deconv_b(inp, nfilter1, dconc1, sconc1, dp):
    dc1 = Conv2D(nfilter1, (3, 3), activation="relu", padding="same")(inp)
    dc1 = BatchNormalization()(dc1)
    dc1 = SpatialDropout2D(dp)(dc1)
    dc1 = UpSampling2D((2, 2))(dc1)
    dc1 = Resizing(dconc1.shape[1], dconc1.shape[2])(dc1)
    dc1 = concatenate([dc1, dconc1, sconc1])
    return dc1

def filters_single_deconv_noskip(inp, nfilter1, shape, dp):
    dc1 = Conv2D(nfilter1, (3, 3), activation="relu", padding="same")(inp)
    dc1 = BatchNormalization()(dc1)
    dc1 = SpatialDropout2D(dp)(dc1)
    dc1 = UpSampling2D((2, 2))(dc1)
    dc1 = Resizing(shape[1], shape[2])(dc1)
    return dc1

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

def filters_deconv(inp, nfilter, sconc, dp):    
    x = UpSampling2D((2, 2))(inp)
    x = Resizing(sconc.shape[1], sconc.shape[2])(x) if sconc is not None else x
    x = concatenate([x, sconc]) if sconc is not None else x
    c1 = Conv2D(nfilter, (3, 3), activation="relu", padding="same")(x)
    c1 = BatchNormalization()(c1)
    c1 = SpatialDropout2D(dp)(c1)    
    c2 = Conv2D(nfilter, (3, 3), activation="relu", padding="same")(c1)
    c2 = BatchNormalization()(c2)
    c2 = SpatialDropout2D(dp)(c2)    
    out = concatenate([c2, c1])
    return out

def filters_pair_deconv(inp, nfilter1, nfilter2,
                          dconc1, dconc2, dp):

    x = UpSampling2D((2, 2))(inp)
    x = Resizing(dconc1.shape[1], dconc1.shape[2])(x)
    x = Conv2D(nfilter1, (3, 3), activation="relu", padding="same")(x)
    x = BatchNormalization()(x)
    x = SpatialDropout2D(dp)(x)
    x = concatenate([x, dconc1])
    x = Conv2D(nfilter2, (3, 3), activation="relu", padding="same")(x)
    x = BatchNormalization()(x)
    x = SpatialDropout2D(dp)(x)
    if dconc2 is not None:
        x = Resizing(dconc2.shape[1], dconc2.shape[2])(x)
        x = concatenate([x, dconc2])
    return x


def filters_double_deconv(inp, nfilter1, nfilter2,
                          dconc1, sconc1,
                          dconc2, sconc2, dp):
    dc1 = Conv2D(nfilter1, (3, 3), activation="relu", padding="same")(inp)
    dc1 = BatchNormalization()(dc1)
    dc1 = SpatialDropout2D(dp)(dc1)
    dc1 = UpSampling2D((2, 2))(dc1)
    dc1 = Resizing(dconc1.shape[1], dconc1.shape[2])(dc1)
    dc2 = concatenate([dc1, dconc1, sconc1])

    dc3 = Conv2D(nfilter2, (3, 3), activation="relu", padding="same")(dc2)
    dc3 = BatchNormalization()(dc3)
    dc3 = SpatialDropout2D(dp)(dc3)
    dc3 = Resizing(dconc2.shape[1], dconc2.shape[2])(dc3)
    dc3 = concatenate([dc3, dconc2, sconc2])
    return dc3


def filters_triple_deconv(inp, nfilter1, nfilter2,
                          dconc1, sconc1, cconc1,
                          dconc2, sconc2, cconc2, dp):
    dc1 = Conv2D(nfilter1, (3, 3), activation="relu", padding="same")(inp)
    dc1 = BatchNormalization()(dc1)
    dc1 = SpatialDropout2D(dp)(dc1)
    dc1 = UpSampling2D((2, 2))(dc1)
    dc1 = Resizing(dconc1.shape[1], dconc1.shape[2])(dc1)
    dc2 = concatenate([dc1, dconc1, sconc1, cconc1])

    dc3 = Conv2D(nfilter2, (3, 3), activation="relu", padding="same")(dc2)
    dc3 = BatchNormalization()(dc3)
    dc3 = SpatialDropout2D(dp)(dc3)
    dc3 = Resizing(dconc2.shape[1], dconc2.shape[2])(dc3)
    dc3 = concatenate([dc3, dconc2, sconc2, cconc2])
    return dc3


# =======================
# Encoders
# =======================

def encoder_slim(input_layer, dp=10.0 ** (-2.5)):

    # Encoder with 4 blocks
    S1, S2 = filters_pair_conv(input_layer, 32, dp)
    S3, S4 = filters_pair_conv(S2, 64, dp)
    S5, S6 = filters_pair_conv(S4, 128, dp)
    S7, encoded = filters_pair_conv(S6, 256, dp)

    #print("Encoded shape:", encoded.shape)
    return encoded, [S1, S2, S3, S4, S5, S6, S7]

def encoder_slim2(input_layer, dp=10.0 ** (-2.5)):

    # Encoder with 4 blocks
    S1, S2 = filters_pair_conv(input_layer, 32, dp)
    S3, S4 = filters_pair_conv(S2, 64, dp)
    S5, S6 = filters_pair_conv(S4, 128, dp)
    S7, S8 = filters_pair_conv(S6, 128, dp)
    S9, encoded = filters_pair_conv(S8, 256, dp)

    #print("Encoded shape:", encoded.shape)
    return encoded, [S1, S2, S3, S4, S5, S6, S7, S8, S9]


def encoder6(input_layer, dp=10.0 ** (-2.5)):

    # Encoder with 5 blocks
    S1, S2 = filters_pair_conv(input_layer, 32, dp)
    S3, S4 = filters_pair_conv(S2, 64, dp)
    S5, S6 = filters_pair_conv(S4, 128, dp)
    S7, S8 = filters_pair_conv(S6, 128, dp)
    S9, encoded = filters_pair_conv(S8, 256, dp)  # extra layer

    #print("Encoded shape:", encoded.shape)
    return encoded, [S1, S2, S3, S4, S5, S6, S7, S8, S9]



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


# =======================
# Decoders
# =======================

def decoder_slim(encoded_source, source_connections, nfilters, dp=0.1):
    S1, S2, S3, S4, S5, S6, S7 = source_connections

    # Decoder with 4 blocks, in reverse order
    X1 = filters_pair_deconv(encoded_source, 256, 256, S7, S6, dp) 
    X2 = filters_pair_deconv(X1, 128, 128, S5, S4, dp) 
    X3 = filters_pair_deconv(X2, 64, 64, S3, S2, dp)
    X4 = filters_deconv(X3, 32, S1, dp)

    # Final convolution
    flux = Conv2D(nfilters, (3, 3), activation="linear", padding="same", name='flux')(X4)
    mass = Conv2D(1, (3, 3), activation="linear", padding="same", name='mass')(X4)
    return flux, mass

def decoder_slim2_new(encoded_source, source_connections, nfilters, dp=0.1):
    S1, S2, S3, S4, S5, S6, S7, S8, S9 = source_connections

    # Decoder with 4 blocks, in reverse order
    X1 = filters_pair_deconv(encoded_source, 256, 256, S9, S8, dp) 
    X2 = filters_pair_deconv(X1, 128, 128, S7, S6, dp) 
    X3 = filters_pair_deconv(X2, 128, 128, S5, S4, dp) 
    X4 = filters_pair_deconv(X3, 64, 64, S3, S2, dp)
    X5 = filters_deconv(X4, 32, S1, dp)

    # Final convolution
    return X5

def decoder_slim2(encoded_source, source_connections, nfilters, dp=0.1):
    S1, S2, S3, S4, S5, S6, S7, S8, S9 = source_connections

    # Decoder with 4 blocks, in reverse order
    X1 = filters_pair_deconv(encoded_source, 256, 256, S9, S8, dp) 
    X2 = filters_pair_deconv(X1, 128, 128, S7, S6, dp) 
    X3 = filters_pair_deconv(X2, 128, 128, S5, S4, dp) 
    X4 = filters_pair_deconv(X3, 64, 64, S3, S2, dp)
    X5 = filters_deconv(X4, 32, S1, dp)

    # Final convolution
    flux = Conv2D(nfilters, (3, 3), activation="linear", padding="same", name='flux')(X5)
    mass = Conv2D(1, (3, 3), activation="linear", padding="same", name='mass')(X5)
    return flux, mass


def decoder_flux6(encoded_source, encoded_dens, encoded_comb,
                 source_connections, dens_connections, comb_connections,
                 output_name, dp=0.1):

    S1, S2, S3, S4, S5, S6, S7, S8, S9 = source_connections
    D1, D2, D3, D4, D5, D6, D7, D8, D9 = dens_connections
    C1, C2, C3, C4, C5, C6, C7, C8, C9 = comb_connections

    X1 = concatenate([encoded_source, encoded_dens, encoded_comb])
    X2 = filters_triple_deconv(X1, 256, 128, D9, S9, C9, D8, S8, C8, dp)
    X3 = filters_triple_deconv(X2, 128, 128, D7, S7, C7, D6, S6, C6, dp)
    X4 = filters_triple_deconv(X3, 128, 64,  D5, S5, C5, D4, S4, C4, dp)
    X5 = filters_triple_deconv(X4, 64,  32,  D3, S3, C3, D2, S2, C2, dp)
    X6 = filters_single_deconv(X5, 32, D1, S1, C1, dp)

    #Same structure for colour decontamination, split into two heads!
    if isinstance(output_name, (list, tuple)):
        col1 = Conv2D(1, (3, 3), activation="linear", padding="same", name=output_name[0])(X6) 
        col2 = Conv2D(1, (3, 3), activation="linear", padding="same", name=output_name[1])(X6) 
        name = "".join(c1 for c1, c2 in zip(*output_name) if c1 == c2)
        decoded = Concatenate(axis=-1, name=name)([col1, col2])
    else:
        decoded = Conv2D(1, (3, 3), activation="linear", padding="same", name=output_name)(X6)

    return decoded

def decoder_flux6b(
        encoded_source, encoded_dens,
        source_connections, dens_connections,
        output_name, nfilters, dp=0.1):

    S1, S2, S3, S4, S5, S6, S7, S8, S9 = source_connections                  
    D1, D2, D3, D4, D5, D6, D7, D8, D9 = dens_connections 

    X1 = concatenate([encoded_source, encoded_dens])
    X2 = filters_double_deconv(X1, 256, 128, D9, S9, D8, S8, dp)
    X3 = filters_double_deconv(X2, 128, 128, D7, S7, D6, S6, dp)
    X4 = filters_double_deconv(X3, 128, 64,  D5, S5, D4, S4, dp)
    X5 = filters_double_deconv(X4, 64,  32,  D3, S3, D2, S2, dp)
    X6 = filters_single_deconv_b(X5, 32, D1, S1, dp)

    decoded = Conv2D(nfilters, (3, 3), activation="linear", padding="same", name=output_name)(X6)

    return decoded

def decoder_mass6(encoded_source, encoded_dens, encoded_comb,
                 source_connections, dens_connections, comb_connections,
                 output_name, dp=0.1):
    S1, S2, S3, S4, S5, S6, S7, S8, S9 = source_connections 
    D1, D2, D3, D4, D5, D6, D7, D8, D9 = dens_connections 
    C1, C2, C3, C4, C5, C6, C7, C8, C9 = comb_connections 

    X1 = concatenate([encoded_source, encoded_dens, encoded_comb])
    X2 = filters_triple_deconv(X1, 256, 128, D9, S9, C9, D8, S8, C8, dp)
    X3 = filters_triple_deconv(X2, 128, 128, D7, S7, C7, D6, S6, C6, dp)
    X4 = filters_triple_deconv(X3, 128, 64,  D5, S5, C5, D4, S4, C4, dp)
    X5 = filters_triple_deconv(X4, 64,  32,  D3, S3, C3, D2, S2, C2, dp)
    X6 = filters_single_deconv_noskip(X5, 32, D1.shape, dp)
    decoded = Conv2D(1, (3, 3), activation="linear", padding="same", name=output_name)(X6)
    return decoded

def decoder_mass6b(encoded_source, encoded_dens,
                 source_connections, dens_connections,
                 output_name, dp=0.1):
    S1, S2, S3, S4, S5, S6, S7, S8, S9 = source_connections 
    D1, D2, D3, D4, D5, D6, D7, D8, D9 = dens_connections     

    X1 = concatenate([encoded_source, encoded_dens])
    X2 = filters_double_deconv(X1, 256, 128, D9, S9, D8, S8, dp)
    X3 = filters_double_deconv(X2, 128, 128, D7, S7, D6, S6, dp)
    X4 = filters_double_deconv(X3, 128, 64,  D5, S5, D4, S4, dp)
    X5 = filters_double_deconv(X4, 64,  32,  D3, S3, D2, S2, dp)
    X6 = filters_single_deconv_noskip(X5, 32, D1.shape, dp)
    decoded = Conv2D(1, (3, 3), activation="linear", padding="same", name=output_name)(X6)
    return decoded

def decoder_cmdimg(encoded, nfili, ndense):
    fusion  = Concatenate(axis=-1)(encoded)
    fusion  = Flatten()(fusion)
    x       = Dense(nfili, activation='relu')(fusion)

    for n in range(ndense):
        nf  = nfili // (2*(n+1))
        x   = Dense(nf, activation='relu')(x)

    age = Dense(1, activation = 'linear', name = 'age')(x)
    dis = Dense(1, activation = 'linear', name = 'dis')(x)
    ell = Dense(1, activation = 'linear', name = 'ell')(x)
    
    p_a_cos2 = Dense(1, activation = 'linear', name = 'p_a_cos2')(x)
    p_a_sin2 = Dense(1, activation = 'linear', name = 'p_a_sin2')(x)    

    return age, dis, ell, p_a_cos2, p_a_sin2
    
def decoder_cmd(encoded, nfili, ndense): #WORK IN PROGRESS
    """Decoder that predicts angle as (cos(2*theta), sin(2*theta)).

    Returns: age, dis, ell, p_a_cos2, p_a_sin2
    - Use targets: cos(2*theta_true), sin(2*theta_true)
    - Recover theta_pred = 0.5 * atan2(sin2, cos2)
    """
    fusion  = Concatenate(axis=-1)(encoded)
    fusion  = Flatten()(fusion)
    x       = Dense(nfili, activation='relu')(fusion)

    for n in range(ndense):
        nf  = nfili // (2*(n+1))
        x   = Dense(nf, activation='relu')(x)

    age = Dense(1, activation = 'linear', name = 'age')(x)
    dis = Dense(1, activation = 'linear', name = 'dis')(x)
    ell = Dense(1, activation = 'linear', name = 'ell')(x)
    
    p_a_raw = Dense(2, activation = 'linear', name = 'p_a_raw')(x)
    p_a_norm = UnitNormalization(axis=-1, name = 'p_a_norm')(p_a_raw)
    # Split then assign explicit output names so compile(metrics=...) keys match.
    p_a_cos2, p_a_sin2 = SplitCosSin(name='p_a_split')(p_a_norm)
    p_a_cos2 = Activation('linear', name='p_a_cos2')(p_a_cos2)
    p_a_sin2 = Activation('linear', name='p_a_sin2')(p_a_sin2)

    return age, dis, ell, p_a_cos2, p_a_sin2


# =======================
# Networks
# =======================

def network(subresolution, cmdresolution, nfilters, dp):
    #Uses a non-scaled standardisation to preserve the colour information
    # E.g. mags_std = mags - mean
    
    if nfilters == 3:
        input_flux = Input(shape=(subresolution, subresolution, 3))        
        input_cols = Input(shape=(subresolution, subresolution, 3))
            
        if cmdresolution is not None:
            input_CMDs1 = Input(shape=(cmdresolution, cmdresolution, 3))    
            input_CMDs2 = Input(shape=(cmdresolution, cmdresolution, 3))    
            input_CMDs3 = Input(shape=(cmdresolution, cmdresolution, 3))    
            input_CMDs  = [input_CMDs1, input_CMDs2, input_CMDs3]
    elif nfilters == 2:
        input_flux = Input(shape=(subresolution, subresolution, 2))          
        input_cols = Input(shape=(subresolution, subresolution, 1))
        if cmdresolution is not None:
            input_CMDs = Input(shape=(cmdresolution, cmdresolution, 3))    

    # Encode the flux and colours, both separately and concatenated
    encoded_flux, skip_connect_flux = encoder6(input_flux, dp)
    encoded_cols, skip_connect_cols = encoder6(input_cols, dp)

    flat_flux, flat_cols = Flatten()(encoded_flux), Flatten()(encoded_cols)

    #START HERE
    inputs = [input_flux, input_cols]
    # Encode the CMDs
    if cmdresolution is not None:
        if nfilters == 3:
            inputs += input_CMDs
            encoded_CMDs = []
            for i,inp in enumerate(input_CMDs):
                i += 1
                encoded_CMDs.append(CMD_branch(inp, i, dp))
            encoded_CMD = Concatenate(axis=-1)(encoded_CMDs)    
            init_filter = 256
            dense_iters = int(np.sqrt(init_filter / 32))    #last Dense has length 32
        elif nfilters == 2:
            inputs.append(input_CMDs)
            encoded_CMD = CMD_branch(input_CMDs, 1, dp)
            init_filter = 128
            dense_iters = int(np.sqrt(init_filter / 32))

    # Decode the encoded space
    flux = decoder_flux6b(
        encoded_flux, 
        encoded_cols,         
        skip_connect_flux, 
        skip_connect_cols,         
        "flux", 
        nfilters,
        dp)
    
    mass = decoder_mass6b(
        encoded_flux, 
        encoded_cols,         
        skip_connect_flux, 
        skip_connect_cols,         
        "mass", 
        dp)

    if cmdresolution is not None:
        cmdimg_inp = [encoded_CMD, flat_flux, flat_cols]
    else:
        init_filter = 128
        dense_iters = int(np.sqrt(init_filter / 32))
        cmdimg_inp = [flat_flux, flat_cols]

    age, dis, ell, p_a_cos2, p_a_sin2 = decoder_cmdimg(
        cmdimg_inp,                         #to be concatenated and flattened
        init_filter, 
        dense_iters, 
        )

    model = Model(
        inputs  =   inputs,
        outputs =   {
            "flux"      : flux,            
            "mass"      : mass,
            "age"       : age,
            "dis"       : dis,
            "ell"       : ell,
            #"p_a"       : p_a
            "p_a_cos2"  : p_a_cos2,
            "p_a_sin2"  : p_a_sin2
        }
    )

    return model


def network_enorm(subresolution, cmdresolution, nfilters, dp):
    #Uses a non-scaled standardisation to preserve the colour information
    # E.g. mags_std = mags - mean
    
    if nfilters == 3:
        input_flux = Input(shape=(subresolution, subresolution, 3))        
        input_cols = Input(shape=(subresolution, subresolution, 3))
            
        if cmdresolution is not None:
            input_CMDs1 = Input(shape=(cmdresolution, cmdresolution, 3))    
            input_CMDs2 = Input(shape=(cmdresolution, cmdresolution, 3))    
            input_CMDs3 = Input(shape=(cmdresolution, cmdresolution, 3))    
            input_CMDs  = [input_CMDs1, input_CMDs2, input_CMDs3]
    elif nfilters == 2:
        input_flux = Input(shape=(subresolution, subresolution, 2))          
        input_cols = Input(shape=(subresolution, subresolution, 1))
        if cmdresolution is not None:
            input_CMDs = Input(shape=(cmdresolution, cmdresolution, 3))    

    # Encode the flux and colours, both separately and concatenated
    encoded_flux, skip_connect_flux = encoder6(input_flux, dp)
    encoded_cols, skip_connect_cols = encoder6(input_cols, dp)

    flat_flux, flat_cols = Flatten()(encoded_flux), Flatten()(encoded_cols)

    #START HERE
    inputs = [input_flux, input_cols]
    # Encode the CMDs
    if cmdresolution is not None:
        if nfilters == 3:
            inputs += input_CMDs
            encoded_CMDs = []
            for i,inp in enumerate(input_CMDs):
                i += 1
                encoded_CMDs.append(CMD_branch(inp, i, dp))
            encoded_CMD = Concatenate(axis=-1)(encoded_CMDs)    
            init_filter = 256
            dense_iters = int(np.sqrt(init_filter / 32))    #last Dense has length 32
        elif nfilters == 2:
            inputs.append(input_CMDs)
            encoded_CMD = CMD_branch(input_CMDs, 1, dp)
            init_filter = 128
            dense_iters = int(np.sqrt(init_filter / 32))

    # Decode the encoded space
    flux = decoder_flux6b(
        encoded_flux, 
        encoded_cols,         
        skip_connect_flux, 
        skip_connect_cols,         
        "flux", 
        nfilters,
        dp)
    
    mass = decoder_mass6b(
        encoded_flux, 
        encoded_cols,         
        skip_connect_flux, 
        skip_connect_cols,         
        "mass", 
        dp)

    if cmdresolution is not None:
        cmdimg_inp = [encoded_CMD, flat_flux, flat_cols]
    else:
        init_filter = 128
        dense_iters = int(np.sqrt(init_filter / 32))
        cmdimg_inp = [flat_flux, flat_cols]

    age, dis, ell, p_a_cos2, p_a_sin2 = decoder_cmd(
        cmdimg_inp,                         #to be concatenated and flattened
        init_filter, 
        dense_iters, 
        )

    model = Model(
        inputs  =   inputs,
        outputs =   {
            "flux"      : flux,            
            "mass"      : mass,
            "age"       : age,
            "dis"       : dis,
            "ell"       : ell,
            #"p_a"       : p_a
            "p_a_cos2"  : p_a_cos2,
            "p_a_sin2"  : p_a_sin2
        }
    )

    return model


def network_slim(subresolution, cmdresolution, nfilters, dp):
    #Uses a non-scaled standardisation to preserve the colour information
    # E.g. mags_std = mags - mean
    
    if nfilters == 3:
        input_flux = Input(shape=(subresolution, subresolution, 3))
        if cmdresolution is not None:
            input_CMDs1 = Input(shape=(cmdresolution, cmdresolution, 3))    
            input_CMDs2 = Input(shape=(cmdresolution, cmdresolution, 3))    
            input_CMDs3 = Input(shape=(cmdresolution, cmdresolution, 3))    
            input_CMDs  = [input_CMDs1, input_CMDs2, input_CMDs3]
    elif nfilters == 2:
        input_flux = Input(shape=(subresolution, subresolution, 2))                  
        if cmdresolution is not None:
            input_CMDs = Input(shape=(cmdresolution, cmdresolution, 3))    

    # Encode the flux
    encoded_flux, skip_connect_flux = encoder_slim(input_flux, dp)
    flat_flux = Flatten()(encoded_flux)

    
    # Encode the CMDs
    inputs = [input_flux]
    if cmdresolution is not None:
        if nfilters == 3:
            inputs += input_CMDs
            encoded_CMDs = []
            for i,inp in enumerate(input_CMDs):
                i += 1
                encoded_CMDs.append(CMD_branch(inp, i, dp))
            encoded_CMD = Concatenate(axis=-1)(encoded_CMDs)    
            init_filter = 256
            dense_iters = int(np.sqrt(init_filter / 32))    #last Dense has length 32
        elif nfilters == 2:
            inputs.append(input_CMDs)
            encoded_CMD = CMD_branch(input_CMDs, 1, dp)
            init_filter = 128
            dense_iters = int(np.sqrt(init_filter / 32))

    # Decode the encoded flux into "clean" flux + mass
    flux, mass = decoder_slim(
        encoded_flux,         
        skip_connect_flux,                 
        nfilters,
        dp)

    if cmdresolution is not None:
        cmdimg_inp = [encoded_CMD, flat_flux]
    else:
        init_filter = 128
        dense_iters = int(np.sqrt(init_filter / 32))
        cmdimg_inp = [flat_flux]

    age, dis, ell, p_a_cos2, p_a_sin2 = decoder_cmd(
        cmdimg_inp,                         #to be concatenated and flattened
        init_filter, 
        dense_iters, 
        )

    model = Model(
        inputs  =   inputs,
        outputs =   {
            "flux"      : flux,            
            "mass"      : mass,
            "age"       : age,
            "dis"       : dis,
            "ell"       : ell,
            "p_a_cos2"  : p_a_cos2, 
            "p_a_sin2"  : p_a_sin2       
        }
    )
    return model

def network_slim2(subresolution, cmdresolution, nfilters, dp):
    #Uses a non-scaled standardisation to preserve the colour information
    # E.g. mags_std = mags - mean
    
    if nfilters == 3:
        input_flux = Input(shape=(subresolution, subresolution, 3))                            
        if cmdresolution is not None:
            input_CMDs1 = Input(shape=(cmdresolution, cmdresolution, 3))    
            input_CMDs2 = Input(shape=(cmdresolution, cmdresolution, 3))    
            input_CMDs3 = Input(shape=(cmdresolution, cmdresolution, 3))    
            input_CMDs  = [input_CMDs1, input_CMDs2, input_CMDs3]
    elif nfilters == 2:
        input_flux = Input(shape=(subresolution, subresolution, 2))                  
        if cmdresolution is not None:
            input_CMDs = Input(shape=(cmdresolution, cmdresolution, 3))    

    # Encode the flux
    encoded_flux, skip_connect_flux = encoder_slim2(input_flux, dp)    
    flat_flux = Flatten()(encoded_flux)

    # Encode the CMDs
    inputs = [input_flux]
    if cmdresolution is not None:
        if nfilters == 3:
            inputs += input_CMDs
            encoded_CMDs = []
            for i,inp in enumerate(input_CMDs):
                i += 1
                encoded_CMDs.append(CMD_branch(inp, i, dp))
            encoded_CMD = Concatenate(axis=-1)(encoded_CMDs)    
            init_filter = 256
            dense_iters = int(np.sqrt(init_filter / 32))    #last Dense has length 32
        elif nfilters == 2:
            inputs.append(input_CMDs)
            encoded_CMD = CMD_branch(input_CMDs, 1, dp)
            init_filter = 128
            dense_iters = int(np.sqrt(init_filter / 32))

    # Decode the encoded flux into "clean" flux + mass
    flux, mass = decoder_slim2(
        encoded_flux,         
        skip_connect_flux,                 
        nfilters,
        dp)

    if cmdresolution is not None:
        cmdimg_inp = [encoded_CMD, flat_flux]
    else:
        init_filter = 128
        dense_iters = int(np.sqrt(init_filter / 32))
        cmdimg_inp = [flat_flux]

    age, dis, ell, p_a_cos2, p_a_sin2 = decoder_cmdimg(
        cmdimg_inp,                         #to be concatenated and flattened
        init_filter, 
        dense_iters, 
        )

    model = Model(
        inputs  =   inputs,
        outputs =   {
            "flux"      : flux,            
            "mass"      : mass,
            "age"       : age,
            "dis"       : dis,
            "ell"       : ell,
            "p_a_cos2"  : p_a_cos2, 
            "p_a_sin2"  : p_a_sin2             
        }
    )
    return model

#### Other layers

@keras.saving.register_keras_serializable()
class SplitCosSin(Layer):
    def call(self, x):
        return tf.split(x, num_or_size_splits=2, axis=-1)

    def get_config(self):
        return super().get_config()


@keras.saving.register_keras_serializable()
class UnitNormalization(Layer):
    """Normalize input to unit norm along specified axis."""
    def __init__(self, axis=-1, **kwargs):
        super().__init__(**kwargs)
        self.axis = axis

    def call(self, x):
        # Normalize to unit length
        norm = tf.norm(x, axis=self.axis, keepdims=True)
        return x / (norm + 1e-7)  # small epsilon to avoid division by zero

    def get_config(self):
        config = super().get_config()
        config.update({'axis': self.axis})
        return config


#### Domain Adapation


#@keras.saving.register_keras_serializable()
class GradientReversalLayer(tf.keras.layers.Layer):
    def __init__(self, lambda_=0.0, **kwargs):
        super().__init__(**kwargs)
        self.lambda_ = tf.Variable(lambda_, trainable=False, dtype=tf.float32)

    @tf.custom_gradient
    def _reverse_gradient(self, x):
        lambda_ = self.lambda_
        def grad(dy):
            return -self.lambda_ * dy
        return x, grad

    def call(self, x):
        return self._reverse_gradient(x)

# update lambda per epoch in a callback
#@keras.saving.register_keras_serializable()
class GRLScheduler(tf.keras.callbacks.Callback):
    def __init__(self, grl_layer_name, max_epochs):
        self.grl_layer_name = grl_layer_name
        self.max_epochs = max_epochs
    def on_epoch_begin(self, epoch, logs=None):
        p = epoch / float(self.max_epochs)
        new_lambda = 2.0 / (1.0 + np.exp(-10.0 * p)) - 1.0
        grl = self.model.get_layer(self.grl_layer_name)
        grl.lambda_.assign(new_lambda)


def build_domain_adaptation_model(base_model, lambda_adv = 1.0, dp = 0.1, freeze = True):

    #flatten_layers = [l for l in base_model.layers if 'flatten' in l.name]
    #if len(flatten_layers) < 3:
    #    raise ValueError("Could not find enough Flatten layers for DA feature extraction.")

    try: #TODO: once changed in network, change to those names!
        encoded_flux = base_model.get_layer("flatten").output       #flatten_layers[0].output
        encoded_cols = base_model.get_layer("flatten_1").output     #flatten_layers[1].output
        encoded_comb = base_model.get_layer("flatten_2").output     #flatten_layers[2].output
    except KeyError:
        raise ValueError('Could not find given layers. Check layer names in base_model.summary()')

    for layer in base_model.layers:
        if layer.name not in ["flatten", "flatten_1", "flatten_2"]:  # maybe keep domain path trainable
            layer.trainable = False


    shared_features = Concatenate(axis=-1, name = "shared_encoded_features")(
        [encoded_flux, encoded_cols, encoded_comb])
    #Domain discriminator
    #Add a Dense layer here?
    grl = GradientReversalLayer(lambda_adv, name = "gradient_reversal")(shared_features)
    d = Dense(1024, activation = 'relu', name = 'da_dense1')(grl)
    d = BatchNormalization(name = 'da_batch_norm1')(d)
    d = Dropout(dp, name = 'da_dropout1')(d)
    d = Dense(512, activation = 'relu', name = 'da_dense2')(d)
    d = Dropout(dp, name = 'da_dropout2')(d)
    d = Dense(256, activation = 'relu', name = 'da_dense3')(d)
    d = Dropout(dp, name = 'da_dropout3')(d)
    d = Dense(128, activation='relu', name = 'da_dense4')(d)
    domain_out = Dense(1, activation='sigmoid', name = 'domain')(d)

    # Combine outputs
    da_outputs = {k: v for k, v in zip(base_model.output_names, base_model.outputs)}
    da_outputs["domain"] = domain_out
    da_model = Model(inputs=base_model.input, outputs=da_outputs, name="domain_adaptation_model")

    return da_model


def build_discriminator_optuna(trial, input_tensor):
    n_layers = trial.suggest_int("disc_n_layers", 2, 5)
    hidden = input_tensor

    for i in range(n_layers):
        n_units = trial.suggest_categorical(f"disc_units_l{i}", [128, 256, 512, 1024, 2048])
        use_bn = trial.suggest_categorical(f"disc_bn_l{i}", [True, False])
        dropout_rate = trial.suggest_uniform(f"disc_dropout_l{i}", 0.0, 0.5)

        hidden = Dense(n_units, activation='relu', name=f'da_dense{i+1}')(hidden)
        if use_bn:
            hidden = BatchNormalization(name=f'da_bn{i+1}')(hidden)
        if dropout_rate > 0:
            hidden = Dropout(dropout_rate, name=f'da_dropout{i+1}')(hidden)

    domain_out = Dense(1, activation='sigmoid', name='domain')(hidden)
    return domain_out

def build_discriminator(input_tensor, dropout_rate):
    x = Dense(512, activation='relu', name='da_dense1')(input_tensor)
    x = BatchNormalization(name='da_bn1')(x)
    x = Dropout(dropout_rate, name='da_dropout1')(x)

    x = Dense(512, activation='relu', name='da_dense2')(x)
    x = BatchNormalization(name='da_bn2')(x)
    x = Dropout(dropout_rate, name='da_dropout2')(x)

    x = Dense(256, activation='relu', name='da_dense3')(x)
    x = BatchNormalization(name='da_bn3')(x)
    x = Dropout(dropout_rate, name='da_dropout3')(x)

    domain_out = Dense(1, activation='sigmoid', name='domain')(x)
    return domain_out

def build_domain_adaptation_model_optuna(base_model, dropout_rate): #trial

    #lambda_adv = trial.suggest_uniform("lambda_adv", 0.1, 1.0)
    lambda_adv = 0.0 #let the scheduler take care of it!
    #dropout_rate = trial.suggest_uniform(f"dropout_rate", 0.1, 0.3)


    try: #TODO: once changed in network, change to those names!
        encoded_flux = base_model.get_layer("flatten").output       
        encoded_cols = base_model.get_layer("flatten_1").output     
        encoded_comb = base_model.get_layer("flatten_2").output     
    except KeyError:
        raise ValueError('Could not find given layers. Check layer names in base_model.summary()')

    for layer in base_model.layers:
        if layer.name not in ["flatten", "flatten_1", "flatten_2"]:  # maybe keep domain path trainable
            layer.trainable = False

    shared_features = Concatenate(axis=-1, name = "shared_encoded_features")(
        [encoded_flux, encoded_cols, encoded_comb])

    #Domain discriminator
    #Add a Dense layer here?
    grl = GradientReversalLayer(lambda_adv, name = "gradient_reversal")(shared_features)
    domain_out = build_discriminator(grl, dropout_rate)
    #domain_out = build_discriminator_optuna(trial, grl)

    # Combine outputs
    da_outputs = {k: v for k, v in zip(base_model.output_names, base_model.outputs)}
    da_outputs["domain"] = domain_out
    da_model = Model(inputs=base_model.input, outputs=da_outputs, name="domain_adaptation_model")

    return da_model

    