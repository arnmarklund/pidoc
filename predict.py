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

column_indices = {
    'age'       : 0,
    'dis'       : 1,
    'ell'       : 2,
    'p_a'       : 3,
    'mF336W'    : 4, 
    'mF475W'    : 5, 
    'mF814W'    : 6, 
    'mass'      : 7, 
    'bF336W'    : 8, 
    'bF475W'    : 9, 
    'bF814W'    :10, 
    'p_age'     :11, 
    's_age'     :12, 
    'p_dis'     :13, 
    's_dis'     :14, 
    'p_ell'     :15,
    's_ell'     :16,
    'p_p_a'     :17,
    's_p_a'     :18,
    'p_mF336W'  :19, 
    's_mF336W'  :20, 
    'p_mF475W'  :21,
    's_mF475W'  :22,
    'p_mF814W'  :23, 
    's_mF814W'  :24, 
    'p_mass'    :25,
    's_mass'    :26,
    'OOD'       :27
}


@hydra.main(config_path="conf", config_name="CED", version_base=None)
def predict(cfg: DictConfig):

    utils.model_setup(cfg)


    #We should make a file with the paths, and the different global values, age, dis, mass etc. (maybe both predicted + truth)
    outd = os.path.join(cfg.out_dir, cfg.out_mod)
    save = ''

    filters = [f.upper() for f in cfg.dset.filters]

    if cfg.dset.make_predict:
        histograms, edges = analysis.make_predictions(
            cfg, 
            weights     = False, 
            make_list   = cfg.make_list, 
            make_figs   = cfg.plot_predictions,     #Plot the statistics of the predictions!
            save_predictions = cfg.save_predictions,                #Saves each prediction for the test set, attrs include paths to mock and background
            Nbins       = 100,
            flux_min    = 10    , flux_max  = 40,                        
            mass_min    = -4    , mass_max  = 3,
            age_min     = 0     , age_max   = 15,
            dis_min     = 650   , dis_max   = 900,
            ell_min     = 0     , ell_max   = 0.6,
            p_a_min     = -90   , p_a_max   = 90,
            Ltot_min    = 4     , Ltot_max  = 7,
            Mtot_min    = 4     , Mtot_max  = 6,
            outd = outd
            ) 
        
        #histograms['p_a'] = (histograms['p_a'] + 180) % 180

        #Pixel based and their total lum/mass
        if 'F336W' in filters:
            analysis.display_predicted_vs_true_flux(outd, histograms['F336W'], edges['F336W'], custom_cmap, save=save, filters = 'F336W')
            analysis.display_predicted_vs_true_lums(outd, histograms['LF336W'], edges['LF336W'], custom_cmap, save='total', filters = 'F336W', prop = 'LF336W')

        if 'F475W' in filters:
            analysis.display_predicted_vs_true_flux(outd, histograms['F475W'], edges['F475W'], custom_cmap, save=save, filters = 'F475W')
            analysis.display_predicted_vs_true_lums(outd, histograms['LF475W'], edges['LF475W'], custom_cmap, save='total', filters = 'F475W', prop = 'LF475W')

        if 'F814W' in filters:
            analysis.display_predicted_vs_true_flux(outd, histograms['F814W'], edges['F814W'], custom_cmap, save=save, filters = 'F814W')
            analysis.display_predicted_vs_true_lums(outd, histograms['LF814W'], edges['LF814W'], custom_cmap, save='total', filters = 'F814W', prop = 'LF814W')


        analysis.display_predicted_vs_true_mass(outd, histograms['mass'], edges['mass'], custom_cmap, save=save)
        analysis.display_predicted_vs_true_mass(outd, histograms['Mtot'], edges['Mtot'], custom_cmap, save='total', prop = 'mass_tot')
        
        #CNN based properties
        analysis.display_predicted_vs_true_age(outd, histograms['age'], edges['age'], custom_cmap, save=save)
        
        analysis.display_predicted_vs_true_dis(outd, histograms['dis'], edges['dis'], custom_cmap, save=save)
        
        analysis.display_predicted_vs_true_ell(outd, histograms['ell'], edges['ell'], custom_cmap, save=save)
        
        analysis.display_predicted_vs_true_p_a(outd, histograms['p_a'], edges['p_a'], custom_cmap, save=save)

    
    #Make a mosaic using the analysis functions display_mosaic_prediction and load_predictions?
    
    if cfg.save_predictions:
        
        if cfg.make_list:
            saved_info  = np.loadtxt(os.path.join(outd, 'predictions.txt'), dtype=str, delimiter=' ')
            indices     = []
            predictions = saved_info[:,0].copy()
            saved_info  = saved_info[:,1:].astype(np.float64)

            if saved_info.shape[1] > 25:
                uncertainties = True
            else:
                uncertainties = False

            print(saved_info, saved_info.dtype, saved_info.shape)
            
            if False:
                # Massive GC
                mindices = np.where(saved_info[:,7] > 5.)[0]
                if mindices.size:
                    print('Masses', saved_info[mindices,7], saved_info[mindices,7].shape)

                    indices += mindices.tolist()
                    print(f'{mindices.size} mock images added in massive GCs category')
                #Young GC
                yindices = np.where(saved_info[:,0] < 2.)[0]
                if yindices.size:
                    
                    indices += yindices.tolist()
                    print(f'{yindices.size} mock images added in young GCs category')

                #Old GC
                oindices = np.where(saved_info[:,0] > 10.)[0]
                if oindices.size:
                    
                    indices += oindices.tolist()
                    print(f'{oindices.size} mock images added in old GCs category')

                #Low background
                lindices = np.where(saved_info[:,10] > 20.)[0]
                if lindices.size:
                    indices += lindices.tolist()
                    print(f'{lindices.size} mock images added in low background category')
                
            
                indices = np.unique(indices)
            else:
                print('Indices have been chosen manually')
                indices = [39068, 49571, 17485, 10521] #416 : SIM_500k_A_R4_ff05/pred_6158, 341:47Tuc-w03-rh1/pred_542, 307:SIM_A_R4_ff05/pred_6408, 868:N2e6-rh1-w08/pred_107
            
            seed = np.random.randint(0, 1000)
            print('Seed:', seed)
            
            preds, maps, inputs, info, sigmas, OOD = analysis.load_predictions(
                predictions     = predictions[indices],
                subresolution   = 300,
                sigma           = cfg.dset.smoothing,
                smooth_all      = cfg.dset.smooth_all,
                filters         = filters,
                use_extinction  = cfg.dset.use_extinction
                )

            for i,f in enumerate(filters):
                
                info[:,3,:] = (np.rad2deg(info[:,3,:])+180)%180

                analysis.display_mosaic_prediction(
                        pathimage       =   outd,
                        L_testset       =   inputs[...,i],
                        M_testset       =   maps[...,len(filters)],
                        B_testset       =   maps[...,i],
                        age_testset     =   info[:,0,1],
                        dis_testset     =   info[:,1,1],
                        ell_testset     =   info[:,2,1],
                        p_a_testset     =   info[:,3,1],
                        #Prediction
                        prediction_M    =   preds[...,len(filters)],
                        prediction_B    =   preds[...,i],
                        prediction_age  =   info[:,0,0],
                        prediction_dis  =   info[:,1,0],
                        prediction_ell  =   info[:,2,0],
                        prediction_p_a  =   info[:,3,0],
                        #Uncertainties
                        uncertainty_M   =   None, #sigmas[:,-1],
                        uncertainty_B   =   None, #sigmas[:,4+i], 
                        uncertainty_age =   None, #sigmas[:,0], 
                        uncertainty_dis =   None, #sigmas[:,1], 
                        uncertainty_ell =   None, #sigmas[:,2], 
                        uncertainty_p_a =   None, #sigmas[:,3],
                        #Plotting changes 
                        seed            =   seed,
                        vminL           =   22,
                        vmaxL           =   29,
                        vminM           =   -1.0,
                        vmaxM           =   2.0,
                        filters         =   f,
                        plot_ellipse    =   True,
                        radius          =   True,
                        factor          =   1.5,
                        OOD             =   OOD
                        )



            if len(filters) == 3:
                analysis.display_mosaic_prediction_rgb(
                        pathimage       =   outd,
                        L_testset       =   inputs[...,:3],
                        M_testset       =   maps[...,3],
                        B_testset       =   maps[...,:3],
                        age_testset     =   info[:,0,1],
                        dis_testset     =   info[:,1,1],
                        ell_testset     =   info[:,2,1],
                        p_a_testset     =   info[:,3,1],                 
                        prediction_M    =   preds[...,3],
                        prediction_B    =   preds[...,:3],
                        prediction_age  =   info[:,0,0],
                        prediction_dis  =   info[:,1,0],
                        prediction_ell  =   info[:,2,0],
                        prediction_p_a  =   info[:,3,0],
                        uncertainty_M   = None,
                        uncertainty_B   = None,
                        uncertainty_age = None, 
                        uncertainty_dis = None, 
                        uncertainty_ell = None,
                        uncertainty_p_a = None,
                        seed            =   seed,
                        vmin            =   1e-12,
                        vmax            =   100,
                        vminL           =   22,
                        vmaxL           =   29,
                        vminM           =   -0.5,
                        vmaxM           =   2.0,
                        filters         =   filters,
                        plot_ellipse    =   True,
                        radius          =   True,
                        factor          =   1.5,
                        OOD             =   OOD
                        )


if __name__ == '__main__' :
    predict()
