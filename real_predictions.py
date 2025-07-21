import os
import hydra
from omegaconf import DictConfig

import numpy as np

import helpers.utils as utils
import helpers.analysis as analysis
import helpers.generator as gen

from matplotlib.colors import LogNorm, LinearSegmentedColormap


import tensorflow as tf

print("Built with CUDA:", tf.test.is_built_with_cuda())
print("GPU available:", tf.config.list_physical_devices('GPU'))
gpus = tf.config.experimental.list_physical_devices('GPU')
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)


@hydra.main(config_path="conf", config_name="CED", version_base=None)
def predict(cfg: DictConfig):

    data_path = os.path.join(cfg.out_dir, cfg.out_mod)
    
    utils.model_setup(cfg)

    analysis.make_predictions_real(
        cfg, 
        data_path, 
        '/home2020/home/observatoire/marklund/pidoc/piDOC/M31/Catalogues/Marklund+2025'
        )


if __name__ == '__main__' :
    predict()