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

# Create a custom colormap
colors = ["black", "sienna", "xkcd:tangerine", "seashell"]
custom_cmap = LinearSegmentedColormap.from_list("my_cmap", colors, N=256)



@hydra.main(config_path="conf", config_name="CED", version_base=None)
def predict(cfg: DictConfig):

    data_path = os.path.join(cfg.out_dir, cfg.out_mod)
    
    utils.model_setup(cfg)

    #x_set, y_set are pi-DOC inputs and ground truths, respectively
    outd, predictions, (x_set, y_set) = analysis.make_predictions(cfg, data_path)

    if cfg.plot_predictions:
        
        if 'CNN' in cfg.dset.version:
            
            age = y_set[:,0]
            dis = y_set[:,1]
            
            analysis.display_predicted_vs_true_age(outd, age, predictions[:,0], custom_cmap, save=cfg.dset.version) #pathimage,agedistance_testset,agedistance_prediction, cmap = 'viridis', save = ''
            analysis.display_predicted_vs_true_dis(outd, dis, predictions[:,1], custom_cmap, save=cfg.dset.version)

        elif 'CED' in cfg.dset.version:
            
            mass = y_set[...,0]

            if len(cfg.dset.filters) == 3:                
                raise NotImplementedError('You probably need to implement this...')
            else:
                if cfg.dset.cmdresolution is not None: #Actually magnitude

                    lums = y_set[...,1] 
                else:
                    lums = y_set[...,1] 

            #TODO: get rid of the kpc2 in the mass for the figures below!!!!!


            analysis.display_predicted_vs_true_mass(outd, mass, predictions[...,0], -2, 3, custom_cmap, save=cfg.dset.version)
            analysis.display_predicted_vs_true_cluster(outd, lums, predictions[...,1], -12, -2, custom_cmap, save=cfg.dset.version)

            analysis.display_predicted_vs_true_total_mass(outd, mass, predictions[...,0], 4, 6, custom_cmap, save=cfg.dset.version)
            analysis.display_predicted_vs_true_total_cluster(outd, lums, predictions[...,1], -3, 0, custom_cmap, save=cfg.dset.version)


if __name__ == '__main__' :
    predict()


