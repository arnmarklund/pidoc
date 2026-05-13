import os
import hydra
from omegaconf import DictConfig

import numpy as np
import tensorflow as tf

print("Built with CUDA:", tf.test.is_built_with_cuda())
print("GPU available:", tf.config.list_physical_devices('GPU'))
gpus = tf.config.experimental.list_physical_devices('GPU')
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)

from matplotlib.colors import LogNorm, LinearSegmentedColormap

import helpers.utils as utils
import helpers.analysis as analysis


# Create a custom colormap
colors = ["black", "sienna", "xkcd:tangerine", "seashell"]
custom_cmap = LinearSegmentedColormap.from_list("my_cmap", colors, N=256)


@hydra.main(config_path="conf", config_name="CED", version_base=None)
def predict(cfg: DictConfig):

    utils.model_setup(cfg)
    analysis.make_real_predictions(cfg)


if __name__ == '__main__' :
    predict()
