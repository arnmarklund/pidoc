import os
import hydra
from omegaconf import DictConfig
from pathlib import Path 

import numpy as np

import helpers.utils as utils
import helpers.analysis as analysis
from helpers.generator import DataGenerator


from matplotlib.colors import LogNorm, LinearSegmentedColormap

colors = ["black", "sienna", "xkcd:tangerine", "seashell"]

# Create the colormap
custom_cmap = LinearSegmentedColormap.from_list("my_cmap", colors, N=256)



@hydra.main(config_path="conf", config_name="CNN", version_base=None)
def predict(cfg: DictConfig):

    
    data_path           = os.path.join(cfg.out_dir, cfg.out_mod)
    
    utils.model_setup(cfg)

    outd, predictions = analysis.make_predictions(cfg, data_path)

    if cfg.plot_predictions:
        
        _, _, Ntest = np.loadtxt(cfg.dset.data_dir + 'dataset/data_lengths.txt').astype(np.int64)
        
        #Load test-set in one big batch, if not possible - try to load it in batches?
        test_generator = DataGenerator(cfg.dset.data_dir,
                                       Ntest,
                                       Ntest,
                                       Ntest,
                                       "test",
                                       cfg.dset.filters,
                                       cfg.dset.subresolution,
                                       cfg.dset.cmdresolution,
                                       cfg.dset.version
                                       )

        x_set, y_set = test_generator[0]

        if 'CNN' in cfg.dset.version:
            
            age = y_set[:,0] * test_generator.age_stds[1] + test_generator.age_stds[0]
            dis = y_set[:,1] * test_generator.dis_stds[1] + test_generator.dis_stds[0]
            
            analysis.display_predicted_vs_true_age(outd, age, predictions[:,0], custom_cmap, save=cfg.dset.version) #pathimage,agedistance_testset,agedistance_prediction, cmap = 'viridis', save = ''
            analysis.display_predicted_vs_true_dis(outd, dis, predictions[:,1], custom_cmap, save=cfg.dset.version)

        elif 'CED' in cfg.dset.version:
            
            mass = y_set[...,0] * test_generator.mass_stds[1] + test_generator.mass_stds[0]

            if len(cfg.dset.filters) == 3:                
                raise NotImplementedError('You probably need to implement this...')
            else:
                if cfg.dset.cmdresolution is not None: #Actually magnitude

                    lums = y_set[...,1] * test_generator.mag_stds2[1] + test_generator.mag_stds2[0]
                else:
                    lums = y_set[...,1] * test_generator.lum_stds2[1] + test_generator.lum_stds2[0]

            analysis.display_predicted_vs_true_mass(outd, mass, predictions[...,0], -2, 2, custom_cmap, save=cfg.dset.version)
            analysis.display_predicted_vs_true_cluster(outd, lums, predictions[...,1], -12, -4, custom_cmap, save=cfg.dset.version)

            analysis.display_predicted_vs_true_total_mass(outd, mass, predictions[...,0], 1, 6, custom_cmap, save=cfg.dset.version)
            analysis.display_predicted_vs_true_total_cluster(outd, lums, predictions[...,1], -6, -1, custom_cmap, save=cfg.dset.version)


if __name__ == '__main__' :
    predict()


