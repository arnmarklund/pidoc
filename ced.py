# CONVOLUTIONAL ENCODER-DECODER, one input
# -*- coding: utf-8 -*-

import numpy as np

import tensorflow as tf
import tensorflow.keras as K

import hydra
from omegaconf import DictConfig



def train(data_dir, 
          out_dir, 
          filters, 
          n_train_set, 
          n_val_set,
          loss_weight, 
          batch_size, 
          chunk_size, 
          lr, 
          nepoch, 
          nstart, 
          stepsaving, 
          subresolution, 
          cmdresolution,
          version):
    
    
    return None








@hydra.main(config_path="conf", config_name="ced", version_base=None)
def main(cfg: DictConfig):
    # Access epochs via cfg.training.epochs
    epochs = cfg.training.epochs
    print(f"Training for {epochs} epochs")

    # Access model params similarly
    num_layers = cfg.model.num_layers
    print(f"Model layers: {num_layers}")


