import os
os.environ["KERAS_BACKEND"] = "tensorflow"
print("CUDA_VISIBLE_DEVICES:", os.environ.get("CUDA_VISIBLE_DEVICES"))

import numpy as np
import tensorflow as tf

print("Built with CUDA:", tf.test.is_built_with_cuda())
print("GPU available:", tf.config.list_physical_devices('GPU'))
gpus = tf.config.experimental.list_physical_devices('GPU')
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)

import keras
keras.backend.clear_session()

import time
import hydra
from omegaconf import DictConfig

import helpers.eval as eval
from helpers.models import network, network_cols
from helpers.utils import *
from helpers.generator import DataGenerator

@hydra.main(config_path="conf", config_name="CED", version_base=None)
def train(cfg: DictConfig):
    
    model_setup(cfg, cfg.verbose)

    out_dir = os.path.join(cfg.out_dir, cfg.out_mod)
    create_dir(out_dir)

    cfg_dset        = cfg.dset    
    cfg_optim       = cfg.optim    

    last_model_path = os.path.join(out_dir, "last-model.keras") 
    best_model_path = os.path.join(out_dir, "best-model.keras")
    csv_log_path    = os.path.join(out_dir, "training-log.csv")

    # Initialize the paralell GPU strategy
    strategy        = tf.distribute.MirroredStrategy()
    ngpus           = strategy.num_replicas_in_sync
    print("Number of devices: {}".format(ngpus))

    print(f'Using a smoothing of {cfg_dset.smoothing}')

    train_generator = DataGenerator(
        cfg_dset.data_dir,
        cfg_dset.n_train_set,
        cfg_dset.batch_size * ngpus,
        'train',
        cfg_dset.filters,
        cfg_dset.subresolution,
        cfg_dset.cmdresolution,        
        smoothing       = cfg_dset.smoothing,
        smooth_all      = cfg_dset.smooth_all,
        use_extinction  = cfg_dset.use_extinction,
        xtra            = cfg_dset.dataset,
        cstd            = cfg.std_col,
        mocca_force     = cfg_dset.mocca_force
    )

    val_generator   = DataGenerator(
        cfg_dset.data_dir,
        cfg_dset.n_val_set,
        cfg_dset.batch_size * ngpus,
        'val',
        cfg_dset.filters,
        cfg_dset.subresolution,
        cfg_dset.cmdresolution,
        smoothing       = cfg_dset.smoothing,
        smooth_all      = cfg_dset.smooth_all,
        use_extinction  = cfg_dset.use_extinction,
        xtra            = cfg_dset.dataset,
        cstd            = cfg.std_col
    )
    
    with strategy.scope():

        if cfg.resume_version is not None and os.path.exists(last_model_path):
            model : keras.Model = keras.saving.load_model(last_model_path)
            initial_epoch = cfg.resume_version + 1
            print(f"Resuming from epoch {initial_epoch}, model: {last_model_path}")        

        else:                    
            if cfg.std_col == -1: #Disables colour maps
                model : keras.Model = network(
                    cfg_dset.subresolution, 
                    cfg_dset.cmdresolution, 
                    len(cfg_dset.filters),
                    cfg_optim.dropout_rate)
            else:                
                model : keras.Model = network_cols(
                    cfg_dset.subresolution, 
                    cfg_dset.cmdresolution, 
                    len(cfg_dset.filters),
                    cfg_optim.dropout_rate)
            
            initial_epoch = 0

        model.summary()



        #adam = keras.optimizers.Adam(learning_rate=cfg_optim.lr)
        optimizer = keras.optimizers.AdamW(learning_rate=cfg_optim.lr, weight_decay = 1e-5)

        #Keras callbacks
        last_model_callback = keras.callbacks.ModelCheckpoint(
            filepath=last_model_path, 
            save_weights_only=False, 
            save_best_only=False
        )
        
        best_model_callback = keras.callbacks.ModelCheckpoint(
            filepath=best_model_path,
            monitor=cfg_optim.monitor,
            mode="max",
            save_best_only=True,
        )
        
        es_callback = keras.callbacks.EarlyStopping(
            monitor=cfg_optim.monitor, 
            patience=cfg_optim.es_patience, 
            mode="max"
        )

        # Create the LR scheduler
        lr_scheduler = keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",      
            factor=0.5,                 # reduce LR by this factor (e.g., 0.5 → half)
            patience=cfg_optim.lr_patience,                
            min_lr=1e-8,                # lower bound for LR
            verbose=1               
        )

        csv_logger = keras.callbacks.CSVLogger(csv_log_path, 
                                            separator=",", 
                                            append=True)

        callbacks = [
            last_model_callback,
            best_model_callback,
            es_callback,
            lr_scheduler,
            csv_logger
        ]

        losses = {
            "flux"      : eval.mse,
            "mass"      : eval.mse,
            "age"       : eval.mse,
            "dis"       : eval.mse,
            "ell"       : eval.mse,
            "p_a_cos2"  : eval.mse,
            "p_a_sin2"  : eval.mse,
        }

        metrics = {
            "flux"      : [eval.coeff_determination_norank],            
            "mass"      : [eval.coeff_determination_norank, eval.TotalMassLoss(train_generator.mass_stds)],
            #"age"       : [eval.coeff_determination_norank],
            #"dis"       : [eval.coeff_determination_norank],
            #"ell"       : [eval.coeff_determination_norank],
            #"p_a_cos2"  : [eval.coeff_determination_norank],
            #"p_a_sin2"  : [eval.coeff_determination_norank],
        }

        model.compile(
            optimizer=optimizer, 
            loss=losses, 
            metrics=metrics,
            loss_weights={
                "flux"      : cfg_optim.loss_weight["flux"],
                "mass"      : cfg_optim.loss_weight["mass"],
                "age"       : cfg_optim.loss_weight["age"],
                "dis"       : cfg_optim.loss_weight["dis"],
                "ell"       : cfg_optim.loss_weight["ell"],
                "p_a_cos2"  : cfg_optim.loss_weight["p_a_cos2"],
                "p_a_sin2"  : cfg_optim.loss_weight["p_a_sin2"],
                }
                )


    start_time = time.time()    
            
    model.fit(
        train_generator,
        epochs          = cfg_optim.epochs,
        verbose         = cfg.verbose,
        callbacks       = callbacks,        
        validation_data = val_generator,
        initial_epoch   = initial_epoch,
        )

    end_time = time.time()        
    print("Training complete! Total time: {} s".format(int(end_time - start_time)))
    return

if __name__ == '__main__':
    train()