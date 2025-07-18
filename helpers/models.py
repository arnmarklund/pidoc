import os
os.environ["KERAS_BACKEND"] = "tensorflow"

import tensorflow as tf
from keras.models import Model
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
    Resizing,
    Lambda)

#TODO: For CED, consider using strides in conv2d to avoid enourmous tensors (16,300,300,32)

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

def fuse_cmd_to_encoded(encoded_cmd, encoded_comb):
    def tile_fn(inputs):
        cmd, comb = inputs
        shape = tf.shape(comb)
        cmd = tf.expand_dims(tf.expand_dims(cmd, 1), 1)  # (None, 1, 1, D)
        tiled = tf.tile(cmd, [1, shape[1], shape[2], 1])  # (None, H, W, D)
        return tiled

    tiled_cmd = Lambda(tile_fn)([encoded_cmd, encoded_comb])
    return Concatenate(axis=-1)([encoded_comb, tiled_cmd])


def CNN(input_flux, input_cols, dp=10.0 ** (-2.5)):

    def structure(input_source, iteration, dp=10.0 ** (-2.5)):
        ### CONV 1
        c1 = Conv2D(16, (10, 10), activation="relu", name=f"Conv-{iteration}-1", padding="valid")(input_source)
        c1 = BatchNormalization()(c1)
        c1 = SpatialDropout2D(dp)(c1)
        c1 = Activation("relu")(c1)
        ### MAXPOOL 1
        c1 = MaxPooling2D(pool_size=(2, 2), name=f"Pool-{iteration}-1")(c1)
        
        ### CONV 2
        c2 = Conv2D(32, (10, 10), activation="relu", name=f"Conv-{iteration}-2", padding="valid")(c1)
        c2 = BatchNormalization()(c2)
        c2 = SpatialDropout2D(dp)(c2)
        c2 = Activation("relu")(c2)
        ### MAXPOOL 2
        c2 = MaxPooling2D(pool_size=(2, 2), name=f"Pool-{iteration}-2")(c2)
        
        ### CONV 3
        c2 = Conv2D(64, (5, 5), activation="relu", name=f"Conv-{iteration}-3", padding="valid")(c2)
        c2 = BatchNormalization()(c2)
        c2 = SpatialDropout2D(dp)(c2)
        c2 = Activation("relu")(c2)
        ### MAXPOOL 3
        c2 = MaxPooling2D(pool_size=(2, 2), name=f"Pool-{iteration}-3")(c2)

        ### CONV 4
        c2 = Conv2D(128, (5, 5), activation="relu", name=f"-{iteration}Conv-4", padding="valid")(c2)
        c2 = BatchNormalization()(c2)
        c2 = SpatialDropout2D(dp)(c2)
        c2 = Activation("relu")(c2)
        ### MAXPOOL 4
        c2 = MaxPooling2D(pool_size=(2, 2), name=f"Pool-{iteration}-4")(c2)

        ### FLATTEN
        c2 = Flatten(name=f"Flat-{iteration}")(c2)
        c2 = Dropout(0.1)(c2)
        ### DENSE 1
        D1 = Dense(64, activation="relu", name=f"Dense-{iteration}-1")(c2)
        D1 = BatchNormalization()(D1)
        D1 = Activation("relu")(D1)
        ### DENSE 2
        D2 = Dense(32, activation="relu", name=f"Dense-{iteration}-2")(D1)
        D2 = BatchNormalization()(D2)
        D2 = Activation("relu")(D2)
        ### DENSE 3
        D3 = Dense(16, activation="relu", name=f"Dense-{iteration}-3")(D2)
        D3 = BatchNormalization()(D3)
        D3 = Activation("relu")(D3)
        
        ### DENSE OUT
        #xi = Dense(2, activation="linear", name=f"Out-{iteration}")(D3)
        
        return D3
    
    to_concat = []
    for inp,iter in zip([input_flux, input_cols],[1,2]):
        to_concat.append(structure(inp, iter, dp)) #x1, x2
    
    #Add a third input that is concatenated - if possible remove the previous two (try it out)
    combined_input = Concatenate(axis=-1)([input_flux, input_cols])
    to_concat.append(structure(combined_input,3,dp))

    outp_conc = concatenate(to_concat)
    
    D4  = Dense(24, activation='relu', name='Dense-4')(outp_conc) 
    D4  = BatchNormalization()(D4)
    D4  = Dropout(0.1)(D4)
    
    D5  = Dense(12, activation='relu', name='Dense-5')(D4)
    D5  = BatchNormalization()(D5)
    D5  = Dropout(0.1)(D5)
    
    out = Dense(2, activation='linear', name='Out')(D5)

    return out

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


    if isinstance(input_CMDs, (tuple, list)):
        if len(input_CMDs) == 2:
            input_CMDs1, input_CMDs2 = input_CMDs
            ver = 2
        elif len(input_CMDs) == 3:
            input_CMDs1, input_CMDs2, input_CMDs3 = input_CMDs
            ver = 3
    else:
        input_CMDs1 = input_CMDs
        ver = 1


    encoded_CMD1 = CMD_branch(input_CMDs1, 1, dp)
    
    if ver > 1:
        encoded_CMD2 = CMD_branch(input_CMDs2, 2, dp)
    elif ver == 1:
        combined_input = encoded_CMD1

    if ver == 3:
        encoded_CMD3 = CMD_branch(input_CMDs3, 3, dp)
        combined_input = Concatenate(axis=-1)([encoded_CMD1, encoded_CMD2, encoded_CMD3])
    elif ver == 2:
        combined_input = Concatenate(axis=-1)([encoded_CMD1, encoded_CMD2])

    if ver == 3:
        D4  = Dense(64, activation='relu', name='Dense-4')(combined_input) 
        D4  = BatchNormalization()(D4)
        D4  = Dropout(dp)(D4)
    elif ver == 2:
        D4  = combined_input

    if ver > 1:
        D5  = Dense(32, activation='relu', name='Dense-5')(D4) 
        D5  = BatchNormalization()(D5)
        D5  = Dropout(dp)(D5)
    elif ver == 1:
        D5  = combined_input

    D6  = Dense(16, activation='relu', name='Dense-f')(D5)
    D6  = BatchNormalization()(D6)
    D6  = Dropout(dp)(D6)
    
    out = Dense(2, activation='linear', name='Out')(D6)

    return out

def CNN_ALL(input_flux, input_cols, input_CMDs, dp=10.0 ** (-2.5)):

    def structure(input_source, iteration, dp=10.0 ** (-2.5)):
        ### CONV 1
        c1 = Conv2D(16, (10, 10), activation="relu", name=f"Conv-{iteration}-1", padding="valid")(input_source)
        c1 = BatchNormalization()(c1)
        c1 = SpatialDropout2D(dp)(c1)
        c1 = Activation("relu")(c1)
        ### MAXPOOL 1
        c1 = MaxPooling2D(pool_size=(2, 2), name=f"Pool-{iteration}-1")(c1)
        
        ### CONV 2
        c2 = Conv2D(32, (10, 10), activation="relu", name=f"Conv-{iteration}-2", padding="valid")(c1)
        c2 = BatchNormalization()(c2)
        c2 = SpatialDropout2D(dp)(c2)
        c2 = Activation("relu")(c2)
        ### MAXPOOL 2
        c2 = MaxPooling2D(pool_size=(2, 2), name=f"Pool-{iteration}-2")(c2)
        
        ### CONV 3
        c2 = Conv2D(64, (5, 5), activation="relu", name=f"Conv-{iteration}-3", padding="valid")(c2)
        c2 = BatchNormalization()(c2)
        c2 = SpatialDropout2D(dp)(c2)
        c2 = Activation("relu")(c2)
        ### MAXPOOL 3
        c2 = MaxPooling2D(pool_size=(2, 2), name=f"Pool-{iteration}-3")(c2)

        ### CONV 4
        c2 = Conv2D(128, (5, 5), activation="relu", name=f"-{iteration}Conv-4", padding="valid")(c2)
        c2 = BatchNormalization()(c2)
        c2 = SpatialDropout2D(dp)(c2)
        c2 = Activation("relu")(c2)
        ### MAXPOOL 4
        c2 = MaxPooling2D(pool_size=(2, 2), name=f"Pool-{iteration}-4")(c2)

        ### FLATTEN
        c2 = Flatten(name=f"Flat-{iteration}")(c2)
        c2 = Dropout(0.1)(c2)
        ### DENSE 1
        D1 = Dense(64, activation="relu", name=f"Dense-{iteration}-1")(c2)
        D1 = BatchNormalization()(D1)
        D1 = Activation("relu")(D1)
        ### DENSE 2
        D2 = Dense(32, activation="relu", name=f"Dense-{iteration}-2")(D1)
        D2 = BatchNormalization()(D2)
        D2 = Activation("relu")(D2)
        ### DENSE 3
        D3 = Dense(16, activation="relu", name=f"Dense-{iteration}-3")(D2)
        D3 = BatchNormalization()(D3)
        D3 = Activation("relu")(D3)
        
        ### DENSE OUT
        #xi = Dense(2, activation="linear", name=f"Out-{iteration}")(D3)
        return D3
    
    def CMD_branch(input_CMDs, dp=0.01):
        x = Conv2D(16, (5, 5), activation="relu", name="Conv-CMD-1", padding="valid")(input_CMDs)
        x = BatchNormalization()(x)
        x = MaxPooling2D(pool_size=(2, 2), name="Pool-CMD-1")(x)
        x = SpatialDropout2D(dp)(x)

        x = Conv2D(32, (3, 3), activation="relu", name="Conv-CMD-2", padding="valid")(x)
        x = BatchNormalization()(x)
        x = MaxPooling2D(pool_size=(2, 2), name="Pool-CMD-2")(x)
        x = SpatialDropout2D(dp)(x)

        x = Flatten(name="Flat-CMD")(x)
        x = Dense(32, activation="relu", name="Dens-CMD")(x)
        x = BatchNormalization()(x)
        x = Dropout(dp)(x)
        return x


    encoded_CMD = CMD_branch(input_CMDs, dp)
    
    to_concat = []
    for inp,iter in zip([input_flux, input_cols],[1,2]):
        to_concat.append(structure(inp, iter, dp)) #x1, x2
    
    #Add a third input that is concatenated - if possible remove the previous two (try it out)
    combined_input = Concatenate(axis=-1)([input_flux, input_cols])
    to_concat.append(structure(combined_input,3,dp))

    outp_conc = Concatenate(axis=-1)(to_concat + [encoded_CMD]) #concatenate(to_concat)
        
    D4  = Dense(64, activation='relu', name='Dense-4')(outp_conc) 
    D4  = BatchNormalization()(D4)
    D4  = Dropout(0.1)(D4)

    D5  = Dense(32, activation='relu', name='Dense-5')(D4)
    D5  = BatchNormalization()(D5)
    D5  = Dropout(0.1)(D5)

    D6  = Dense(16, activation='relu', name='Dense-6')(D5)
    D6  = BatchNormalization()(D6)
    D6  = Dropout(0.1)(D6)
    
    out = Dense(2, activation='linear', name='Out')(D6)

    return out

###################################################################
##------------------------ Model Network ------------------------##
###################################################################

def network_CNN(subresolution, dp=10.0 ** (-2.5), ver = 1):

    # Inputs
    input_flux = Input(shape=(subresolution, subresolution, 1))
    input_cols = Input(shape=(subresolution, subresolution, 1))

    #CNN
    cnn_outputs = CNN(input_flux, input_cols, dp) 

    # Model
    model   = Model(inputs=[input_flux, input_cols],
                    outputs=cnn_outputs)
    return model


def network_CMD(cmdresolution, dp=10.0 ** (-2.5), ver = 1):
    "CMDs only: ver = 1, 2 or 3 and sets the number of CMDs to use"

    # Inputs
    input_CMDs1 = Input(shape=(cmdresolution, cmdresolution, 3))
    

    if ver == 3:
        input_CMDs2 = Input(shape=(cmdresolution, cmdresolution, 3))
        input_CMDs3 = Input(shape=(cmdresolution, cmdresolution, 3))
        cnn_outputs = CNN_CMD((input_CMDs1, input_CMDs2, input_CMDs3), dp) 
        
        model   = Model(inputs  = [input_CMDs1, input_CMDs2, input_CMDs3],
                        outputs =  cnn_outputs)

    elif ver == 2:
        input_CMDs2 = Input(shape=(cmdresolution, cmdresolution, 3))
        cnn_outputs = CNN_CMD((input_CMDs1, input_CMDs2), dp) 

        model   = Model(inputs  = [input_CMDs1, input_CMDs2],
                        outputs =  cnn_outputs)

    else:

        # CNN for 1 CMD
        cnn_outputs = CNN_CMD(input_CMDs1, dp) 

        # Model
        model   = Model(inputs  = input_CMDs1,
                        outputs = cnn_outputs)
        
    return model

def network_CNN_CMD(subresolution, cmdresolution, dp=10.0 ** (-2.5), ver = 1):
    
    
    # Inputs
    input_flux = Input(shape=(subresolution, subresolution, 1))
    input_cols = Input(shape=(subresolution, subresolution, 1))
    input_CMDs = Input(shape=(cmdresolution, cmdresolution, 3))

    #CNN
    cnn_outputs = CNN_ALL(input_flux, input_cols, input_CMDs, dp) #independent of the CED for now

    # Model
    model   = Model(inputs=[input_flux, input_cols, input_CMDs],
                    outputs=cnn_outputs)
    
    return model


def network_CED(subresolution, dp=10.0 ** (-2.5), ver = 1):
    # Inputs
    input_flux = Input(shape=(subresolution, subresolution, 1))
    input_cols = Input(shape=(subresolution, subresolution, 1))

    
    # Shared encoder
    combined_flux_cols = Concatenate(axis=-1)([input_flux, input_cols])
    
    encoded_flux, skip_connections_flux = encoder(input_flux, dp)
    encoded_cols, skip_connections_cols = encoder(input_cols, dp)
    encoded_comb, skip_connections_comb = encoder(combined_flux_cols, dp)
    
    # Decoders #WARNING
    background_output = decoder_modified(encoded_flux, encoded_cols, encoded_comb,
                                skip_connections_flux, skip_connections_cols, skip_connections_comb,
                                "background_output", dp)
    
    mass_map_output   = decoder_modified(encoded_flux, encoded_cols, encoded_comb,
                                skip_connections_flux, skip_connections_cols, skip_connections_comb,
                                "mass_map_output", dp)

    combined_output     = Concatenate(axis=-1, name = 'combined_output')([mass_map_output, background_output])

    # Model
    model   = Model(inputs=[input_flux, input_cols],
                    outputs=combined_output)
    #model = Model(inputs=input_source, outputs=[cnn_outputs, mass_map_output, background_output])
    return model


def network_CED_CMD(subresolution, cmdresolution, dp=10.0 ** (-2.5), ver = 1):

    # Inputs
    input_flux = Input(shape=(subresolution, subresolution, 1))
    input_cols = Input(shape=(subresolution, subresolution, 1))
    input_CMDs = Input(shape=(cmdresolution, cmdresolution, 3))
    
    # Shared encoder
    combined_flux_cols = Concatenate(axis=-1)([input_flux, input_cols])
    
    encoded_flux, skip_connections_flux = encoder(input_flux, dp)
    encoded_cols, skip_connections_cols = encoder(input_cols, dp)
    encoded_comb, skip_connections_comb = encoder(combined_flux_cols, dp)
    
    encoded_CMD = CNN_CMD(input_CMDs, dp) 
    #TODO: For now CNN_CMD returns 2 values, we add this to the two maps 
    #Might be worth trying to return more values, and combine the CMD in
    #other ways to (or with) the encoded flux and colours.
    #FiLM-style fusion is also possible; can we use CMD to shift pixel values?

    #Potentially give encoded_CMD as a separate input instead of 

    
    encoded_comb_fused = fuse_cmd_to_encoded(encoded_CMD, encoded_comb)

    # Decoders
    background_output = decoder_modified(encoded_flux, encoded_cols, encoded_comb_fused,
                                skip_connections_flux, skip_connections_cols, skip_connections_comb,
                                "background_output", dp)
    
    mass_map_output   = decoder_modified(encoded_flux, encoded_cols, encoded_comb_fused,
                                skip_connections_flux, skip_connections_cols, skip_connections_comb,
                                "mass_map_output", dp)

    combined_output     = Concatenate(axis=-1, name = 'combined_output')([mass_map_output, background_output])

    # Model
    model   = Model(inputs=[input_flux, input_cols],
                    outputs=combined_output)
    #model = Model(inputs=input_source, outputs=[cnn_outputs, mass_map_output, background_output])


    return model



# CMD4


def network_CMD4(cmdresolution, dp=10.0 ** (-2.5)):
    
    # Inputs
    input_CMDs1 = Input(shape=(cmdresolution, cmdresolution, 3))
    input_CMDs2 = Input(shape=(cmdresolution, cmdresolution, 3))
    input_CMDs3 = Input(shape=(cmdresolution, cmdresolution, 3))


    #TODO: Run once with CMD4, then switch to CNN_CMD which should be the same 

    #CNN
    cnn_outputs = CMD4((input_CMDs1, input_CMDs2, input_CMDs3), dp) 

    # Model
    model   = Model(inputs  = [input_CMDs1, input_CMDs2, input_CMDs3],
                    outputs =   cnn_outputs)
    
    return model



def CMD4(input_CMDs, dp = 10**(-2.5)): #Add an extra channel for SBF?
        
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

    input_CMDs1, input_CMDs2, input_CMDs3 = input_CMDs
    

    encoded_CMD1 = CMD_branch(input_CMDs1, 1, dp)
    encoded_CMD2 = CMD_branch(input_CMDs2, 2, dp)
    encoded_CMD3 = CMD_branch(input_CMDs3, 3, dp)
    
    #combined_input = Concatenate(axis=-1)([encoded_CMD1, encoded_CMD2])
    combined_input = Concatenate(axis=-1)([encoded_CMD1, encoded_CMD2, encoded_CMD3])


    D4  = Dense(64, activation='relu', name='Dense-4')(combined_input) 
    D4  = BatchNormalization()(D4)
    D4  = Dropout(0.1)(D4)

    D5  = Dense(32, activation='relu', name='Dense-5')(D4) #if encoded_CMD3 -> change to D4
    D5  = BatchNormalization()(D5)
    D5  = Dropout(0.1)(D5)

    D6  = Dense(16, activation='relu', name='Dense-f')(D5)
    D6  = BatchNormalization()(D6)
    D6  = Dropout(0.1)(D6)
    
    out = Dense(2, activation='linear', name='Out')(D6)

    return out

