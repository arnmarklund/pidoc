# CONVOLUTIONAL ENCODER-DECODER, one input
# -*- coding: utf-8 -*-
import os
os.environ["KERAS_BACKEND"] = "tensorflow"

import tensorflow as tf
import tensorflow.keras as K

import time
import hydra
from omegaconf import DictConfig

from helpers.generator import build_sampler

import helpers.models as models
import helpers.utils as utils
import helpers.eval as eval

@hydra.main(config_path="conf", config_name="ced", version_base=None)
def train(cfg: DictConfig, verbose = True):
    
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
        nepochs       : int, 
        nstart        : int, 
        stepsaving    : int, 
        subresolution : int, 
          
    cmdresolution   : 64, 128, 256
    version         : needs to specify either 'cnn' or 'ced' and optionally 'cmd'
    
    """
    
    utils.model_setup(cfg, cfg.verbose)

    out_dir = os.path.join(cfg.out_dir, cfg.out_mod)
    utils.create_dir(out_dir)

    cfg_dset    = cfg["dset"]
    cfg_model   = cfg["model"]
    cfg_optim   = cfg["optim"]

    if 'CED' not in cfg_dset.version:
        raise ValueError('Please specify CED in version (configs/dset/)')


    # Define the experiment directory for the current model / framework
    exp_dir = os.path.join(out_dir, model_type)
    if resume_version is None:
        curr_version = get_current_version_dir(exp_dir)
    else:
        curr_version = resume_version
    curr_exp_dir = os.path.join(exp_dir, "version_" + str(curr_version))
    create_dir(curr_exp_dir)


    last_model_path = os.path.join(curr_exp_dir, "last-model.keras")
    best_model_path = os.path.join(curr_exp_dir, "best-model.keras")
    csv_log_path = os.path.join(curr_exp_dir, "training-log.csv")


    start_time = time.time()
        
    # Initialize the paralell GPU strategy
    strategy = tf.distribute.MirroredStrategy()
    ngpus = strategy.num_replicas_in_sync
    print("Number of devices: {}".format(ngpus))
    
    with strategy.scope():
    
        # Load the data
    
        train_sampler, val_sampler = build_sampler(cfg_dset, ngpus=ngpus)


        if cfg.resume_model is None:
            CED_model = getattr(models, cfg_model.model)
            
            model = CED_model(cfg_dset.subresolution, cfg_optim.dropout_rate)
            
            with open(os.path.join(out_dir, "model.json"), "w") as json_file:
                json_file.write(model.to_json())

        else:
            # Load model from its json config
            json_file = open(os.path.join(out_dir, "model.json"), "r")
            loaded_model_json = json_file.read()
            json_file.close()
            model = K.models.model_from_json(loaded_model_json)

        model.summary()


        # Optimizer and model compilation with losses / val metrics
        losses, metrics = [], []
        for l in cfg_optim["loss_fn"]:
            losses.append(getattr(eval, l))
        for m in cfg_optim["metrics"]:
            metrics.append(getattr(eval, m))

        adam = K.optimizers.Adam(learning_rate=cfg_optim["lr"])
        model.compile(optimizer=adam, loss=losses, metrics=metrics)


        # Most recent / last model checkpoint
        last_model_callback = K.callbacks.ModelCheckpoint(
            filepath=last_model_path, save_weights_only=False, save_best_only=False
        )

        # Best model checkpoint
        best_model_callback = K.callbacks.ModelCheckpoint(
            filepath=best_model_path,
            monitor="val_coeff_determination",
            mode="max",
            save_best_only=True,
        )

        csv_logger = K.callbacks.CSVLogger(csv_log_path, separator=",", append=True)
        


        # Fit
        model.fit(
            train_sampler,
            epochs=cfg_optim["max_epochs"],
            verbose=cfg["verbose"],
            callbacks=[
                last_model_callback,
                best_model_callback,
                csv_logger,
                es_callback,
            ],
            shuffle=True,
            validation_data=val_sampler,
            initial_epoch=initial_epoch,
        )

    end_time = time.time()
    print("Training complete! Total time: {} s".format(int(end_time - start_time)))

    return

if __name__ == 'main':
    train()


#git add .
#git commit -m "Updated"
#git push
