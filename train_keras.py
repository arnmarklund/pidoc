# train_keras.py
# Written by Arn Marklund, Paul Magron
# Based on the work by 
# Jonathan Chardin & Paolo Bianchini

# CONVOLUTIONAL NEURAL NETWORK  (config_name=cnn)
# CONVOLUTIONAL ENCODER-DECODER (config_name=ced)
# -*- coding: utf-8 -*-
import os
os.environ["KERAS_BACKEND"] = "tensorflow"
print("CUDA_VISIBLE_DEVICES:", os.environ.get("CUDA_VISIBLE_DEVICES"))

import tensorflow as tf
import keras

import time
import inspect
import hydra
from omegaconf import DictConfig
from functools import partial, update_wrapper

from helpers.generator import build_sampler
import helpers.models as models
import helpers.utils as utils
import helpers.eval as pidoc_eval

@hydra.main(config_path="conf", config_name="config", version_base=None)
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
                        optional:   CMD, if only 2 CMDs specify:
                                    CMD12, CMD13 or CMD23.
                                    
                    
    
    """

    utils.model_setup(cfg, cfg.verbose)

    out_dir = os.path.join(cfg.out_dir, cfg.out_mod)
    utils.create_dir(out_dir)

    cfg_dset    = cfg.dset
    cfg_model   = cfg.model
    cfg_optim   = cfg.optim

    if cfg_dset.chunk_size is None:
        cfg_dset.chunk_size = cfg_dset.batch_size

    if not any(x in cfg_dset.version.upper() for x in ['CED', 'CNN']):
        raise ValueError('Please specify CED or CNN in configs/dset/cnn or configs/dset/cnn')

    if cfg_dset.cmdresolution is not None and 'CMD' not in cfg_dset.version.upper():
        print('Ambiguous input: CMD is not specified in dset.version, but CMD resolution is. ',
              'Enabling CMD per default.')
        cfg_dset.version += 'CMD'
    elif cfg_dset.cmdresolution is None and 'CMD' in cfg_dset.version.upper():
        print('Ambiguous input: CMD is specified in dset.version, but CMD resolution is not. ',
              'Enabling CMD per default.')
        cfg_dset.cmdresolution = 64

    # Define the experiment directory for the current model / framework
    if cfg.resume_version is None:
        curr_version = utils.get_current_version_dir(out_dir)
    else:
        curr_version = cfg.resume_version
    curr_exp_dir = os.path.join(out_dir, "version_" + str(curr_version))
    utils.create_dir(curr_exp_dir)

    last_model_path = os.path.join(curr_exp_dir, "last-model.keras")
    best_model_path = os.path.join(curr_exp_dir, "best-model.keras")
    csv_log_path    = os.path.join(curr_exp_dir, "training-log.csv")

    start_time = time.time()
        
    # Initialize the paralell GPU strategy
    strategy = tf.distribute.MirroredStrategy()
    ngpus = strategy.num_replicas_in_sync
    print("Number of devices: {}".format(ngpus))
    
    with strategy.scope():
    
        # Load the data
        train_sampler, val_sampler = build_sampler(cfg_dset, ngpus=ngpus)

        # Instanciate the model
        if cfg.resume_version is not None and os.path.exists(last_model_path):
            # If resume training, load model and get the epoch number from which resuming
            model : keras.Model = keras.saving.load_model(last_model_path)
            initial_epoch = cfg_optim.nstart + 1
            print(f"Resuming from epoch {initial_epoch}, model: {last_model_path}")
            #initial_epoch = int(pd.read_csv(csv_log_path)["epoch"].iloc[-1]) + 1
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

        # Optimizer and model compilation with losses / val metrics
        losses, metrics = [], []
        for l in cfg_optim.loss_fn:
            loss_fn = getattr(pidoc_eval, l)
            
            # Check if 'weight' is a parameter in the function signature
            if "weight" in inspect.signature(loss_fn).parameters:
                loss_fn = partial(loss_fn, weight=cfg_optim.loss_weight)
                update_wrapper(loss_fn, getattr(pidoc_eval, l))
                
            losses.append(loss_fn)

        for m in cfg_optim.metrics:
            
            metric_fn = getattr(pidoc_eval, m)

            if inspect.isclass(metric_fn):
                metric_fn = metric_fn()

            metrics.append(metric_fn)

        if len(losses) != len(metrics):
            if len(losses) == 1:
                losses = losses[0]
            else:
                raise ValueError(f'Shape mismatch between losses ({len(losses)}), and metrics ({len(metrics)}) \n',
                                    'Alternatively specify only one loss')

        adam = keras.optimizers.Adam(learning_rate=cfg_optim.lr)
        model.compile(optimizer=adam, loss=losses, metrics=metrics)
        print(losses, metrics)
        # Most recent / last model checkpoint
        last_model_callback = keras.callbacks.ModelCheckpoint(
            filepath=last_model_path, save_weights_only=False, save_best_only=False
        )

        # Best model checkpoint
        best_model_callback = keras.callbacks.ModelCheckpoint(
            filepath=best_model_path,
            monitor=cfg_optim.monitor,
            mode="max",
            save_best_only=True,
        )

        # Early stopping
        es_callback = keras.callbacks.EarlyStopping(
            monitor=cfg_optim.monitor, patience=cfg_optim.es_patience, mode="max"
        )

        csv_logger = keras.callbacks.CSVLogger(csv_log_path, separator=",", append=True)


        print(train_sampler)
        print(cfg_optim.epochs)
        print(cfg.verbose)
        print(last_model_callback)
        print(best_model_callback)
        print(csv_logger)
        print(es_callback)
        print(val_sampler)
        print(initial_epoch)
        
        
        # Fit
        model.fit(
            train_sampler,
            epochs=cfg_optim.epochs,
            verbose=cfg.verbose,
            callbacks=[
                last_model_callback,
                best_model_callback,
                csv_logger,
                es_callback],
            #shuffle=False,
            validation_data=val_sampler,
            initial_epoch=initial_epoch
        )

    end_time = time.time()
    print("Training complete! Total time: {} s".format(int(end_time - start_time)))

    return

if __name__ == '__main__':
    train()


#git add .
#git commit -m "Updated"
#git push
