# train_keras.py
# Written by Arn Marklund, Paul Magron
# Based on the version of pi-DOC from
# Jonathan Chardin & Paolo Bianchini 2021

# CONVOLUTIONAL NEURAL NETWORK  (config_name=CNN)
# CONVOLUTIONAL ENCODER-DECODER (config_name=CED)
# -*- coding: utf-8 -*-

import os
os.environ["KERAS_BACKEND"] = "tensorflow"
print("CUDA_VISIBLE_DEVICES:", os.environ.get("CUDA_VISIBLE_DEVICES"))

import subprocess

import tensorflow as tf

print("Built with CUDA:", tf.test.is_built_with_cuda())
print("GPU available:", tf.config.list_physical_devices('GPU'))
gpus = tf.config.experimental.list_physical_devices('GPU')
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)

import keras
keras.backend.clear_session()
from keras.models import model_from_json


import time
import inspect
import hydra
from omegaconf import DictConfig
from functools import partial, update_wrapper

from helpers.generator import build_dataset
import helpers.models as models
import helpers.utils as utils
import helpers.eval as pidoc_eval

class NvidiaSMICallback(keras.callbacks.Callback):
    def on_train_batch_begin(self, batch, logs=None):
        if batch == 0:  # Only for the very first batch
            print("\n\n=== GPU MEMORY USAGE (during training) ===")
            print(subprocess.run(['nvidia-smi'], capture_output=True, text=True).stdout)
            print("==========================================\n")
        # Only print once
        self.model.stop_training = False  # Just in case someone thinks about stopping



#TODO: To be able to fine-tune the model, in helpers/model.py, change dense.out(2) to two dense.out(1)
# Give them names, e.g. age_out = Dense(1, activation='linear', name='age')(D5) and then specify them 
# as a list in Model(..., outputs=[age_out, dis_out] etc.
# 
# In this file, specify losses and metrics below as dictionaries instead of lists to "set" weights to 0




@hydra.main(config_path="conf", config_name="CED", version_base=None)
def train(cfg: DictConfig):
    """ In the cfg tree, the following should be specified
    
    NEED TO DIVIDE INTO dset, optim and model!!!!!!!!!!!!!


    data_dir      : str, 
        out_dir       : str, 
        filters       : tuple, 
        n_train_set   : int, 
        n_val_set     : int,
        loss_weight   : float, 
        batch_size    : int, 
        chunk_size    : int,    
        lr            : float, 
        epochs          : int, 
        nstart        : int, 
        stepsaving    : int, 
        subresolution : int, 
          
    cmdresolution   : 64 (128, 256)

    version         : needs to specify either 'CNN' or 'CED'    
                        optional:   CMD 
                        
                        if only 2 CMDs and 3 filters specify:
                                    CMD12, CMD13 or CMD23.
                                    
                    
    
    """

    utils.model_setup(cfg)

    out_dir = os.path.join(cfg.out_dir, cfg.out_mod)
    utils.create_dir(out_dir)

    cfg_dset    = cfg.dset
    cfg_model   = cfg.model
    cfg_optim   = cfg.optim

    if cfg_dset.chunk_size is None:
        cfg_dset.chunk_size = cfg_dset.batch_size

    #TODO: Need a better way to do this... maybe define in config.yaml and append that to dset.version?
    if not any(x in cfg_dset.version.upper() for x in ['CED', 'CNN']):
        raise ValueError('Please specify CED or CNN in "version"; see configs/dset/ced or configs/dset/cnn')

    if cfg_dset.cmdresolution is not None and 'CMD' not in cfg_dset.version.upper():
        print('Ambiguous input: CMD is not specified in dset.version, but CMD resolution is. ',
              'Enabling CMD per default.')
        cfg_dset.version += 'CMD'
    elif cfg_dset.cmdresolution is None and 'CMD' in cfg_dset.version.upper():
        print('Ambiguous input: CMD is specified in dset.version, but CMD resolution is not. ',
              'Enabling CMD per default (cmdresolution set to 64).')
        cfg_dset.cmdresolution = 64


    last_weight_path    = os.path.join(out_dir, "last.weights.h5") 
    best_weight_path    = os.path.join(out_dir, "best.weights.h5")
    csv_log_path        = os.path.join(out_dir, "training-log.csv")

    start_time = time.time()
        
    # Initialize the paralell GPU strategy
    strategy = tf.distribute.MirroredStrategy()
    ngpus = strategy.num_replicas_in_sync
    print("Number of devices: {}".format(ngpus))
    
    with strategy.scope():
    
        # Load the data
        train_data, val_data = build_dataset(cfg_dset, ngpus=ngpus, std_col=cfg.std_col)

        # Optimizer and model compilation with losses / val metrics
        losses, metrics, custom_objects = [], [], {}
        for l in cfg_optim.loss_fn:
            loss_fn = getattr(pidoc_eval, l)
            
            if inspect.isclass(loss_fn):
                
                if "weight" in inspect.signature(loss_fn.__init__).parameters: 
                    loss_fn = loss_fn(weight=cfg_optim.loss_weight)
                else:
                    loss_fn = loss_fn()
                            
            losses.append(loss_fn)
            custom_objects[l] = loss_fn

        for m in cfg_optim.metrics:
            
            metric_fn = getattr(pidoc_eval, m)

            if inspect.isclass(metric_fn):
                metric_fn = metric_fn()

            metrics.append(metric_fn)
            custom_objects[m] = metric_fn

        if len(losses) != len(metrics):
            if len(losses) == 1:
                losses = losses[0]
            else:
                raise ValueError(
                    f'Shape mismatch between losses ({len(losses)}), and metrics ({len(metrics)}) \n',
                    'Alternatively specify one loss only')
            

        # Instanciate the model
        if cfg.resume_version is not None and os.path.exists(last_weight_path) and os.path.exists(best_weight_path):
            # If resume training, load model and get the epoch number from which resuming

            json_file       = open(os.path.join(out_dir, "model.json"), 'r')
            loaded_model    = json_file.read()
            json_file.close()
        
            model : keras.Model = model_from_json(loaded_model, custom_objects=custom_objects)
            model.load_weights(os.path.join(out_dir, f'{cfg.model_version}.weights.h5'))

            initial_epoch = cfg_optim.nstart + 1
            print(f"Resuming from epoch {initial_epoch}, model: {last_weight_path}")
            
        else:
            # otherwise instanciate the model from scratch
            print("Instanciate model")
            
            NN_model_fn = getattr(models, cfg_model.model)

            if "cmdresolution" in inspect.signature(NN_model_fn).parameters:
                
                if len(cfg_dset.filters) > 2:
                    if any(f in cfg_dset.version for f in ['CMD12', 'CMD13', 'CMD23']):
                        ver = 2
                    else:
                        ver = 3
                else:
                    ver = 1

                if "subresolution" in inspect.signature(NN_model_fn).parameters:
                    NN_model = partial( NN_model_fn,
                                        cfg_dset.subresolution, 
                                        cfg_dset.cmdresolution,
                                        cfg_optim.dropout_rate,
                                        ver)
                else:
                    NN_model = partial( NN_model_fn,
                                        cfg_dset.cmdresolution,
                                        cfg_optim.dropout_rate,
                                        ver)
            else:
                NN_model = partial( NN_model_fn,
                                    cfg_dset.subresolution,
                                    cfg_optim.dropout_rate,
                                    ver = 1)                                    

                update_wrapper(NN_model, getattr(models, cfg_model.model))
                    
            model : keras.Model = NN_model()
            initial_epoch = 0

        model.summary()

        if ngpus > 0 and isinstance(ngpus, int):
            learning_rate = cfg_optim.lr*ngpus
        else:
            learning_rate = cfg_optim.lr

        adam = keras.optimizers.Adam(learning_rate=learning_rate)
        model.compile(optimizer=adam, loss=losses, metrics=metrics)


        #TODO: If all models passed are wrapped in classes, we save the entire model (and not json, weights separately)
        # Save architecture to JSON 
        model_json = model.to_json()
        with open(os.path.join(out_dir, "model.json"), "w") as json_file:
            json_file.write(model_json)


        # Most recent / last model checkpoint
        last_model_callback = keras.callbacks.ModelCheckpoint(
            filepath=last_weight_path, 
            save_weights_only=True, 
            save_best_only=False
        )

        # Best model checkpoint
        best_model_callback = keras.callbacks.ModelCheckpoint(
            filepath=best_weight_path,
            monitor=cfg_optim.monitor,
            mode="max",
            save_weights_only=True, 
            save_best_only=True,
        )

        # Early stopping
        es_callback = keras.callbacks.EarlyStopping(
            monitor=cfg_optim.monitor, patience=cfg_optim.es_patience, mode="max"
        )

        csv_logger = keras.callbacks.CSVLogger(csv_log_path, separator=",", append=True)

        # Fit
        model.fit(
            train_data,
            epochs=cfg_optim.epochs,
            verbose=cfg.verbose,
            callbacks=[
                NvidiaSMICallback(),
                last_model_callback,
                best_model_callback,
                csv_logger,
                es_callback],
            validation_data=val_data,
            initial_epoch=initial_epoch
        )

    end_time = time.time()
    print("Training complete! Total time: {} s".format(int(end_time - start_time)))

    return

if __name__ == '__main__':
    train()

#EOF
#git add .
#git commit -m "Updated"
#git push
