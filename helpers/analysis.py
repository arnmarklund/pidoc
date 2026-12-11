#Functions for the analysis of pi-DOC

import os
os.environ["KERAS_BACKEND"] = "tensorflow"
import h5py
import joblib

import numpy as np

from pandas import DataFrame
from astropy.table import Table
from astropy.visualization import simple_norm
import astropy

from scipy.ndimage import gaussian_filter

import tensorflow as tf
import keras
from keras.models import model_from_json


import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import matplotlib.gridspec as gridspec
from matplotlib.patches import Ellipse

#plt.style.use(os.path.join(os.getcwd(),"aas_style.mplstyle"))

from inspect import signature, isclass
from tabulate import tabulate

import time

from . import utils
from . import eval as pidoc_eval
from . import generator as gen
from .constants import *
from .models import UnitNormalization, SplitCosSin

def load_model(cfg):

    # Initialize the paralell GPU strategy
    strategy = tf.distribute.MirroredStrategy()
    ngpus = strategy.num_replicas_in_sync
    print("Number of devices: {}".format(ngpus))
    custom_objects = {'UnitNormalization': UnitNormalization}

    with strategy.scope():
            
        model = keras.models.load_model(
            os.path.join(
            cfg.out_dir, 
            cfg.out_mod,
            f"{cfg.model_version}-model.keras"),
            custom_objects = custom_objects
            )
            
    print('Loaded model: ', os.path.join(
        cfg.out_dir, 
        cfg.out_mod,
        f"{cfg.model_version}-model.keras"))

    return model, ngpus

def make_predictions(cfg, make_list = True, make_figs = True, **kwargs):

    filters = [f.upper() for f in cfg.dset.filters]

    model, ngpus = load_model(cfg)

    if cfg.dset.mc_dropouts > 1:
        mc_factor = cfg.dset.mc_factor
    else:
        mc_factor = 1

    batch_size = int(cfg.dset.batch_size*ngpus/mc_factor)
    generator = gen.DataGenerator(
        cfg.dset.data_dir,
        cfg.dset.n_test_set,
        batch_size,
        'test',
        filters,
        cfg.dset.subresolution,
        cfg.dset.cmdresolution,        
        cfg.dset.smoothing,
        use_extinction=cfg.dset.use_extinction,
        xtra = cfg.dset.dataset,
        cstd = cfg.std_col
        )
        
    if cfg.dset.n_test_set is None:
        Nimgs = generator.data_length
    else:
        Nimgs = cfg.dset.n_test_set

    save_predictions = kwargs.get('save_predictions', False)

    if make_list:
        pred_list_path  = cfg.dset.data_dir
        outd = kwargs.get('outd', pred_list_path)
        
        if cfg.dset.mc_dropouts < 2:
            header          = (
                'Path age dis ell p_a mF336W m475W m814W mass ' +    # Ground truths
                'bF336W bF475W bF814W ' +                                # Backgrounds
                'p_age p_dis p_ell p_p_a p_mF336W p_m475W p_m814W p_mass '    # Predictions
                )
        else:
            header          = (
                'Path age dis ell p_a mF336W m475W m814W mass ' +    # Ground truths
                'bF336W bF475W bF814W ' +                            # Backgrounds
                'p_age s_age p_dis s_dis p_ell s_ell p_p_a s_p_a ' + # Predictions
                'p_mF336W s_mF336W p_m475W s_mF475W p_m814W s_mF814W p_mass s_mass D_M'    
                )
            for layer in model.layers:
                if isinstance(layer, tf.keras.layers.BatchNormalization):
                    layer.trainable = False
        
    savepath = os.path.join(cfg.out_dir, cfg.out_mod, cfg.ood.path)
    if os.path.exists(os.path.join(savepath, 'ood_ipca.joblib')):
        run_ood     = True
        OOD         = pidoc_eval.OODDetection(model=model, feature_layer=cfg.ood.feature_layer)
        ipca        = joblib.load(os.path.join(savepath, 'ood_ipca.joblib'))
        mean        = np.load(os.path.join(savepath, 'ood_mean.npy'))
        cov_inv     = np.load(os.path.join(savepath, 'ood_cov_inv.npy'))
        tau_ood     = np.load(os.path.join(savepath, 'ood_threshold.npy'))

        #print(mean, cov_inv,)
        #print('tau',tau_ood)

    else:
        run_ood     = False

    if make_figs:
        F336W_hist  = None
        F475W_hist  = None
        F814W_hist  = None
        
        LF336W_hist = None                
        LF475W_hist = None
        LF814W_hist = None
        
        mass_hist   = None
        Mtot_hist   = None

        age_hist    = None
        dis_hist    = None
        ell_hist    = None
        p_a_hist    = None

        histograms  = {}
        bin_edges   = {}


    print('\n****************************************************')
    print('*******  compute predictions with pi-DOC  ********\n')
    print('total number of maps used as input:', Nimgs, f'({int(np.ceil(Nimgs/batch_size))}) batches')

    start_prediction = time.time()

    print('- - - - - - - - - - - - - - - - - - - - - - - - - ')
    print('                 start predictions                ')
    print('- - - - - - - - - - - - - - - - - - - - - - - - \n')
    

    for i in range(len(generator)):
        print(f'Batch {i+1}/{int(np.ceil(Nimgs/batch_size))}')
        X, y, *_ = generator[i]
        
        y['p_a'] = 0.5 * np.arctan2(y['p_a_sin2'], y['p_a_cos2'])

        if run_ood:
            feats   = OOD.extract(X)
            z       = ipca.transform(feats)
            md      = OOD.mahalanobis(z, mean, cov_inv)            
            is_ood  = md > tau_ood                      # True means it IS OOD
        else:
            is_ood  = None

        if cfg.dset.mc_dropouts < 2:
            predictions = model.predict(X, verbose=1)
            
            if isinstance(predictions, list):
                pred_dict = {}
                for j, key in enumerate(['mass', 'flux', 'age', 'dis', 'ell', 'p_a']):
                    pred_dict[key] = predictions[j]
                predictions = pred_dict

            N = len(predictions["mass"])

            #Unstandardise the data
            predictions["flux"] = predictions["flux"] + generator.mags_stds[0] #* generator.mags_stds[1] #WARNING: If generator is updated, this needs to be changed as well
            predictions["mass"] = predictions["mass"] * generator.mass_stds[1] + generator.mass_stds[0]
            
            predictions["age"] = predictions["age"].squeeze(-1) * generator.age_stds[1] + generator.age_stds[0]
            predictions["dis"] = predictions["dis"].squeeze(-1) * generator.dis_stds[1] + generator.dis_stds[0]
            predictions["ell"] = predictions["ell"].squeeze(-1) * generator.ell_stds[1] + generator.ell_stds[0]
            #predictions["p_a"] = predictions["p_a"].squeeze(-1) * generator.p_a_stds[1] + generator.p_a_stds[0]
            p_a_cos2_mean = predictions["p_a_cos2"].squeeze(-1)
            p_a_sin2_mean = predictions["p_a_sin2"].squeeze(-1)
            p_a = 0.5 * np.arctan2(p_a_sin2_mean, p_a_cos2_mean)
            predictions["p_a"] = p_a

            uncertainties = None
        else:
            #Initiate Monte-Carlo dropout uncertainty calculations
            predictions     = {}                    
            uncertainties   = {}
            

            mean_preds, std_preds, samples = pidoc_eval.mc_dropout_predict_stream2(
                model, 
                X, 
                n_samples=cfg.dset.mc_dropouts,
                angle_keys = ['p_a_cos2', 'p_a_sin2'])
            
            mean_preds = {k: v.numpy() for k, v in mean_preds.items()}
            std_preds  = {k: v.numpy() for k, v in std_preds.items()}

            #Give uncertainties in physical values
            predictions["flux"]     = mean_preds["flux"] + generator.mags_stds[0]            
            uncertainties["flux"]   = std_preds["flux"] #* generator.mags_stds[1]
            
            predictions["mass"]     = mean_preds["mass"] * generator.mass_stds[1] + generator.mass_stds[0]            
            uncertainties["mass"]   = std_preds["mass"] * generator.mass_stds[1]

            predictions["age"]      = mean_preds["age"].squeeze(-1) * generator.age_stds[1] + generator.age_stds[0]
            uncertainties["age"]    = std_preds["age"].squeeze(-1) * generator.age_stds[1]
            
            predictions["dis"]      = mean_preds["dis"].squeeze(-1) * generator.dis_stds[1] + generator.dis_stds[0]
            uncertainties["dis"]    = std_preds["dis"].squeeze(-1) * generator.dis_stds[1]
            
            predictions["ell"]      = mean_preds["ell"].squeeze(-1) * generator.ell_stds[1] + generator.ell_stds[0]
            uncertainties["ell"]    = std_preds["ell"].squeeze(-1) * generator.ell_stds[1]
            
            #Position angles
            cos2_samples = samples['p_a_cos2'].squeeze(-1)  # (n_mc, batch_size)
            sin2_samples = samples['p_a_sin2'].squeeze(-1)  # (n_mc, batch_size)
            
            theta_samples = 0.5 * np.arctan2(sin2_samples, cos2_samples)  # (n_mc, batch_size)
            
            # Circular uncertainty
            x_theta = np.cos(theta_samples)
            y_theta = np.sin(theta_samples)            
            mean_x  = np.mean(x_theta, axis=0)
            mean_y  = np.mean(y_theta, axis=0)
            R       = np.sqrt(mean_x**2 + mean_y**2)            

            circular_std = np.sqrt(-2.0 * np.log(np.clip(R, 1e-8, 1.0)))

            # Mean angle from mean predictions
            p_a = np.mean(theta_samples, axis = 0)

            predictions["p_a"]      = p_a
            uncertainties["p_a"]    = circular_std
            
        #Save the specific input GC and background used for predictions
        img_ids  = generator.img_ids[generator.current_imgs_id]
        back_ids = generator.back_ids[generator.current_back_id]
        pred_ids = []

        for j,imgs in enumerate(img_ids): #save predictions individually into .hd5
                sim = imgs.split('/')[3]
                xxx = imgs.split('/')[5].replace('img', 'pred')
                fil = os.path.join(cfg.predict_path, sim)
                utils.create_dir(fil)
                pred_file = os.path.join(fil, xxx)
                pred_ids.append(pred_file)

            
        if save_predictions:

            #Calculate the magnitude of the GC
            GCtots = utils.mags2ergs(generator.clean_mags, generator.photzpt[-1, None, None, -1])
            GCtots = np.sum(GCtots, axis = (1,2))
            GCmags = utils.ergs2mags(GCtots, generator.photzpt)
            GCmass = np.log10(np.sum(10**generator.mass, axis=(1,2,3)))

            #Calculate the magnitude of the background                
            backs = generator.backs #N, W, H, C
            
            totback = np.nansum(backs, axis = (1,2)) #N, C
            
            back_mags = utils.cps2mags(
                totback, 
                generator.photf, 
                generator.photzpt)

            #Predictions
            pred_mags = predictions["flux"].copy()

            flux_img = utils.mags2ergs(pred_mags, generator.photzpt[-1, None, None, -1])
            del pred_mags
            flux_tot = np.sum(flux_img, axis = (1,2))
            mags_tot = utils.ergs2mags(flux_tot, generator.photzpt)

            if uncertainties is not None:
                flux_img_uncert     = (np.log(10) / 2.5) * flux_img * uncertainties["flux"]
                tot_flux_img_uncert = np.sqrt(np.sum(flux_img_uncert**2, axis=(1,2)))                
                total_mag_uncert = (2.5 / np.log(10)) * (tot_flux_img_uncert / flux_tot)                

            mass_tot = np.log10(np.sum(10**predictions["mass"], axis=(1,2,3)))

            if uncertainties is not None:
                mass_img_uncert         = np.log(10) * np.power(10,predictions["mass"]) * uncertainties["mass"]
                tot_mass_img_uncert     = np.sqrt(np.sum(mass_img_uncert**2, axis=(1,2,3)))
                tot_logmass_img_uncert  = 1/np.log(10) * tot_mass_img_uncert / np.power(10, mass_tot)

                image_scalar_sigma = {'flux':total_mag_uncert, 'mass':tot_logmass_img_uncert}

            if make_list:
                #For GC 
                Ntot = len(pred_ids)
                if uncertainties is not None:

                    if len(filters) == 3:
                        F336WT =    mags_tot[...,0].astype(str)
                        F336WS =    total_mag_uncert[:,0].astype(str)
                        F475WT =    mags_tot[...,1].astype(str)
                        F475WS =    total_mag_uncert[:,1].astype(str)
                        F814WT =    mags_tot[...,2].astype(str)
                        F814WS =    total_mag_uncert[:,2].astype(str)

                        GCF336W =   GCmags[...,0].astype(str)
                        GCF475W =   GCmags[...,1].astype(str)
                        GCF814W =   GCmags[...,2].astype(str)
                        
                        BkF336W =   back_mags[...,0].astype(str)
                        BkF475W =   back_mags[...,1].astype(str)
                        BkF814W =   back_mags[...,2].astype(str)

                    elif 'F336W' not in filters:
                        F336WT =    np.zeros(Ntot).astype(str)
                        F336WS =    np.zeros(Ntot).astype(str)
                        F475WT =    mags_tot[...,0].astype(str)
                        F475WS =    total_mag_uncert[:,0].astype(str)
                        F814WT =    mags_tot[...,1].astype(str)
                        F814WS =    total_mag_uncert[:,1].astype(str)

                        GCF336W =   np.zeros(Ntot).astype(str)
                        GCF475W =   GCmags[...,0].astype(str)
                        GCF814W =   GCmags[...,1].astype(str)
                        
                        BkF336W =   np.zeros(Ntot).astype(str)
                        BkF475W =   back_mags[...,0].astype(str)
                        BkF814W =   back_mags[...,1].astype(str)

                    elif 'F475W' not in filters:
                        F336WT =    mags_tot[...,0].astype(str)
                        F336WS =    total_mag_uncert[:,0].astype(str)
                        F475WT =    np.zeros(Ntot).astype(str)
                        F475WS =    np.zeros(Ntot).astype(str)
                        F814WT =    mags_tot[...,1].astype(str)
                        F814WS =    total_mag_uncert[:,1].astype(str)

                        GCF336W =   GCmags[...,0].astype(str)
                        GCF475W =   np.zeros(Ntot).astype(str)
                        GCF814W =   GCmags[...,1].astype(str)
                        
                        BkF336W =   back_mags[...,0].astype(str)
                        BkF475W =   np.zeros(Ntot).astype(str)
                        BkF814W =   back_mags[...,1].astype(str)

                    elif 'F814W' not in filters:
                        F336WT =    mags_tot[...,0].astype(str)
                        F336WS =    total_mag_uncert[:,0].astype(str)
                        F475WT =    mags_tot[...,1].astype(str)
                        F475WS =    total_mag_uncert[:,1].astype(str)
                        F814WT =    np.zeros(Ntot).astype(str)
                        F814WS =    np.zeros(Ntot).astype(str)

                        GCF336W =   GCmags[...,0].astype(str)
                        GCF475W =   GCmags[...,1].astype(str)
                        GCF814W =   np.zeros(Ntot).astype(str)
                        
                        BkF336W =   back_mags[...,0].astype(str)
                        BkF475W =   back_mags[...,1].astype(str)
                        BkF814W =   np.zeros(Ntot).astype(str)
                    
                    full_data = np.vstack((
                        pred_ids,
                        generator.age.astype(str),
                        generator.dis.astype(str),
                        generator.ell.astype(str),
                        generator.p_a.astype(str),
                        GCF336W,
                        GCF475W,
                        GCF814W,
                        GCmass.astype(str),         #index 8
                        #Backgrounds
                        BkF336W,
                        BkF475W,
                        BkF814W,
                        #Predictions + Uncertainties
                        predictions["age"].astype(str),
                        uncertainties["age"].astype(str),
                        predictions["dis"].astype(str),
                        uncertainties["dis"].astype(str),
                        predictions["ell"].astype(str),
                        uncertainties["ell"].astype(str),
                        predictions["p_a"].astype(str),
                        uncertainties["p_a"].astype(str),
                        F336WT,
                        F336WS,
                        F475WT,
                        F475WS,
                        F814WT,
                        F814WS,
                        mass_tot.astype(str),
                        tot_logmass_img_uncert.astype(str),
                        md.astype(str) if is_ood is not None else (np.zeros(len(BkF336W))-1.).astype(str)
                        )).T
                else:

                    if len(filters) == 3:
                        F336WT =    mags_tot[...,0].astype(str)
                        F475WT =    mags_tot[...,1].astype(str)
                        F814WT =    mags_tot[...,2].astype(str)

                        GCF336W =   GCmags[...,0].astype(str)
                        GCF475W =   GCmags[...,1].astype(str)
                        GCF814W =   GCmags[...,2].astype(str)
                        
                        BkF336W =   back_mags[...,0].astype(str)
                        BkF475W =   back_mags[...,1].astype(str)
                        BkF814W =   back_mags[...,2].astype(str)

                    elif 'F336W' not in filters:
                        F336WT =    np.zeros(Ntot).astype(str)
                        F475WT =    mags_tot[...,0].astype(str)
                        F814WT =    mags_tot[...,1].astype(str)

                        GCF336W =   np.zeros(Ntot).astype(str)
                        GCF475W =   GCmags[...,0].astype(str)
                        GCF814W =   GCmags[...,1].astype(str)
                        
                        BkF336W =   np.zeros(Ntot).astype(str)
                        BkF475W =   back_mags[...,0].astype(str)
                        BkF814W =   back_mags[...,1].astype(str)

                    elif 'F475W' not in filters:
                        F336WT =    mags_tot[...,0].astype(str)
                        F475WT =    np.zeros(Ntot).astype(str)
                        F814WT =    mags_tot[...,1].astype(str)

                        GCF336W =   GCmags[...,0].astype(str)
                        GCF475W =   np.zeros(Ntot).astype(str)
                        GCF814W =   GCmags[...,1].astype(str)
                        
                        BkF336W =   back_mags[...,0].astype(str)
                        BkF475W =   np.zeros(Ntot).astype(str)
                        BkF814W =   back_mags[...,1].astype(str)

                    elif 'F814W' not in filters:
                        F336WT =    mags_tot[...,0].astype(str)                        
                        F475WT =    mags_tot[...,1].astype(str)                        
                        F814WT =    np.zeros(Ntot).astype(str)                        

                        GCF336W =   GCmags[...,0].astype(str)
                        GCF475W =   GCmags[...,1].astype(str)
                        GCF814W =   np.zeros(Ntot).astype(str)
                        
                        BkF336W =   back_mags[...,0].astype(str)
                        BkF475W =   back_mags[...,1].astype(str)
                        BkF814W =   np.zeros(Ntot).astype(str)

                    full_data = np.vstack((
                        pred_ids,
                        generator.age.astype(str),
                        generator.dis.astype(str),
                        generator.ell.astype(str),
                        generator.p_a.astype(str),
                        GCF336W,
                        GCF475W,
                        GCF814W,
                        GCmass.astype(str),         #8
                        #Backgrounds
                        BkF336W,
                        BkF475W,
                        BkF814W,
                        #Predictions + Uncertainties
                        predictions["age"].astype(str),                        
                        predictions["dis"].astype(str),                        
                        predictions["ell"].astype(str),                        
                        predictions["p_a"].astype(str),                        
                        F336WT,                        
                        F475WT,                        
                        F814WT,                        
                        mass_tot.astype(str),
                        md.astype(str) if is_ood is not None else (np.zeros(len(BkF336W))-1.).astype(str)
                        )).T

                if not i:
                    np.savetxt(
                    os.path.join(outd, 'predictions.txt'),
                    full_data,
                    fmt='%s',
                    delimiter=' ',
                    newline='\n',
                    header=header)
                else:
                    with open(os.path.join(outd, 'predictions.txt'), "a") as plpp:
                        np.savetxt(plpp, full_data, fmt='%s', delimiter=' ')

            for j,imgs in enumerate(img_ids): #save predictions individually into .hd5

                pred_file = pred_ids[j]

                with h5py.File(pred_file, "w") as f:

                    f.attrs["mock_image"] = str(imgs)
                    f.attrs["background"] = str(back_ids[j])
                    
                    f.attrs["ood_flags"]  = int(is_ood[j]) if is_ood is not None else -1

                    for key in ['age', 'dis', 'ell', 'p_a']:
                        f.attrs[key] = predictions[key][j]
                        if uncertainties is not None:                            
                            f.attrs['sigma_'+key] = uncertainties[key][j]
                    
                    for key in ['flux', 'mass']:                
                        f.create_dataset(key, data=predictions[key][j], compression="gzip")
                        if uncertainties is not None:                                                        
                            f.create_dataset('sigma_'+key, data=uncertainties[key][j], compression="gzip")
                            f.attrs['sigma_'+key] = image_scalar_sigma[key]
                
        if make_figs:
            
            Nbins   = kwargs.get('Nbins', 20)
            
            #Flux (magnitude) 
            fmin    = kwargs.get('flux_min', 15)
            fmax    = kwargs.get('flux_max', 30)
            
            flux_truth = y["flux"] + generator.mags_stds[0] #* generator.mags_stds[1]  WARNING

            bins = np.linspace(fmin, fmax, Nbins)                                                        
            
            if 'F336W' in filters:
                
                F336W_hist, (f336wx_edge, f336wy_edge) = updating_2dhist(
                    flux_truth[...,0],
                    predictions['flux'][...,0],
                    bins = bins,
                    hist = F336W_hist
                )
            
            if 'F475W' in filters:
                F475Wid = 1 if 'F336W' in filters else 0

                F475W_hist, (f475wx_edge, f475wy_edge) = updating_2dhist(
                    flux_truth[...,F475Wid],
                    predictions['flux'][...,F475Wid],
                    bins = bins,
                    hist = F475W_hist
                )
            if 'F814W' in filters:

                F475Wid = 1 if 'F336W' in filters else 0
                F814Wid = F475Wid + 1 if 'F475W' in filters else 1

                F814W_hist, (f814wx_edge, f814wy_edge) = updating_2dhist(
                    flux_truth[...,F814Wid],
                    predictions['flux'][...,F814Wid],
                    bins = bins,
                    hist = F814W_hist
                )

            #Mass log10
            mmin    = kwargs.get('mass_min', -4)
            mmax    = kwargs.get('mass_max', 3)                

            mass_truth = y["mass"] * generator.mass_stds[1] + generator.mass_stds[0]

            bins = np.linspace(mmin, mmax, Nbins)                                                        
            mass_hist, (mx_edge, my_edge) = updating_2dhist(
                mass_truth,
                predictions['mass'],
                bins = bins,
                hist = mass_hist
            )

            #Age
            amin    = kwargs.get('age_min', 0)
            amax    = kwargs.get('age_max', 15)              

            age_truth = y["age"] * generator.age_stds[1] + generator.age_stds[0]

            bins = np.linspace(amin, amax, Nbins)                      
            age_hist, (ax_edge, ay_edge) = updating_2dhist(
                age_truth,
                predictions['age'],
                bins = bins,
                hist = age_hist
            )

            #Dis
            dmin    = kwargs.get('dis_min', 650)
            dmax    = kwargs.get('dis_max', 900)  

            dis_truth = y["dis"] * generator.dis_stds[1] + generator.dis_stds[0]

            bins = np.linspace(dmin, dmax, Nbins)                      
            dis_hist, (dx_edge, dy_edge) = updating_2dhist(
                dis_truth,
                predictions['dis'],
                bins = bins,
                hist = dis_hist
            )

            #Ell
            emin    = kwargs.get('ell_min', 0.0)
            emax    = kwargs.get('ell_max', 0.8)  

            ell_truth = y["ell"] * generator.ell_stds[1] + generator.ell_stds[0]

            bins = np.linspace(emin, emax, Nbins)                      
            ell_hist, (ex_edge, ey_edge) = updating_2dhist(
                ell_truth,
                predictions['ell'],
                bins = bins,
                hist = ell_hist
            )

            #P_a
            pmin    = kwargs.get('p_a_min', -90)
            pmax    = kwargs.get('p_a_max', 90.)  

            p_a_truth = y["p_a"] * generator.p_a_stds[1] + generator.p_a_stds[0]

            bins = np.linspace(pmin, pmax, Nbins)                      
            p_a_hist, (px_edge, py_edge) = updating_2dhist(
                np.degrees(p_a_truth),
                np.degrees(predictions['p_a']),
                bins = bins,
                hist = p_a_hist
            )

            #Luminosity total - log10
            Ltmin = kwargs.get('Ltot_min', 3)
            Ltmax = kwargs.get('Ltot_max', 7)

            if 'F336W' in filters:
                #F336W
                LF336W_truth = np.log10(
                    np.sum(
                        utils.m2L(
                            flux_truth[...,0],
                            dis_truth[:,None,None],
                            filters[0]), 
                            axis = (1,2)
                            )                        
                            )

                LF336W_preds = np.log10(
                    np.sum(
                        utils.m2L(
                            predictions['flux'][...,0],
                            predictions['dis'][:,None,None],
                            filters[0]),
                            axis = (1,2)
                            ))

                np.nan_to_num(LF336W_truth, False, nan = 0, posinf = 0, neginf = 0) #1 Lsun
                np.nan_to_num(LF336W_preds, False, nan = 0, posinf = 0, neginf = 0)                
        
                bins = np.linspace(Ltmin, Ltmax, Nbins)
                LF336W_hist, (LF336Wx_edge, LF336Wy_edge) = updating_2dhist(
                    LF336W_truth,
                    LF336W_preds,
                    bins = bins,
                    hist = LF336W_hist
                )            

            if 'F475W' in filters:
                F475Wid = 1 if 'F336W' in filters else 0      
                #F475W        
                LF475W_truth = np.log10(
                    np.sum(
                        utils.m2L(
                            flux_truth[...,F475Wid],
                            dis_truth[:,None,None],
                            filters[F475Wid]), 
                            axis = (1,2)
                            )                        
                            )

                LF475W_preds = np.log10(
                    np.sum(
                        utils.m2L(
                            predictions['flux'][...,F475Wid],
                            predictions['dis'][:,None,None],
                            filters[F475Wid]),
                            axis = (1,2)
                            ))

                np.nan_to_num(LF475W_truth, False, nan = 0, posinf = 0, neginf = 0) #1 Lsun
                np.nan_to_num(LF475W_preds, False, nan = 0, posinf = 0, neginf = 0)                
        
                bins = np.linspace(Ltmin, Ltmax, Nbins)
                LF475W_hist, (LF475Wx_edge, LF475Wy_edge) = updating_2dhist(
                    LF475W_truth,
                    LF475W_preds,
                    bins = bins,
                    hist = LF475W_hist
                )            
            if 'F814W' in filters:
                F475Wid = 1 if 'F336W' in filters else 0
                F814Wid = F475Wid + 1 if 'F475W' in filters else 1  
                #F814W
                LF814W_truth = np.log10(
                    np.sum(
                        utils.m2L(
                            flux_truth[...,F814Wid],
                            dis_truth[:,None,None],
                            filters[F814Wid]), 
                            axis = (1,2)
                            )                        
                            )

                LF814W_preds = np.log10(
                    np.sum(
                        utils.m2L(
                            predictions['flux'][...,F814Wid],
                            predictions['dis'][:,None,None],
                            filters[F814Wid]),
                            axis = (1,2)
                            ))

                np.nan_to_num(LF814W_truth, False, nan = 0, posinf = 0, neginf = 0) #1 Lsun
                np.nan_to_num(LF814W_preds, False, nan = 0, posinf = 0, neginf = 0)                
        
                bins = np.linspace(Ltmin, Ltmax, Nbins)
                LF814W_hist, (LF814Wx_edge, LF814Wy_edge) = updating_2dhist(
                    LF814W_truth,
                    LF814W_preds,
                    bins = bins,
                    hist = LF814W_hist
                )            


            #Mass
            Mtmin = kwargs.get('Mtot_min', 3)
            Mtmax = kwargs.get('Mtot_max', 6)

            if mass_truth.ndim == 4:
                Mtot_truth = np.nansum(np.power(10.0, mass_truth), axis = (1,2,3))            
                Mtot_preds = np.nansum(np.power(10.0, predictions['mass']), axis = (1,2,3))
            elif mass_truth.ndim == 3:
                Mtot_truth = np.nansum(np.power(10.0, mass_truth), axis = (1,2))
                Mtot_preds = np.nansum(np.power(10.0, predictions['mass']), axis = (1,2))

            bins = np.linspace(Mtmin, Mtmax, Nbins)
            Mtot_hist, (Mx_edge, My_edge) = updating_2dhist(
                np.log10(Mtot_truth),
                np.log10(Mtot_preds),
                bins = bins,
                hist = Mtot_hist
            )     
    
    if make_figs:

        if 'F336W' in filters:
            histograms['F336W'] = F336W_hist
            bin_edges["F336W"]  = (f336wx_edge, f336wy_edge)

        if 'F475W' in filters:
            histograms['F475W'] = F475W_hist
            bin_edges["F475W"]  = (f475wx_edge, f475wy_edge)

        if 'F814W' in filters:
            histograms['F814W'] = F814W_hist
            bin_edges["F814W"]  = (f814wx_edge, f814wy_edge)

        histograms['mass']  = mass_hist
        bin_edges["mass"]   = (mx_edge, my_edge)

        histograms['age']   = age_hist
        bin_edges["age"]    = (ax_edge, ay_edge)

        histograms['dis']   = dis_hist
        bin_edges["dis"]    = (dx_edge, dy_edge)

        histograms['ell']   = ell_hist
        bin_edges["ell"]    = (ex_edge, ey_edge)

        histograms['p_a']   = p_a_hist
        bin_edges["p_a"]    = (px_edge, py_edge)

        if 'F336W' in filters:
            histograms["LF336W"]    = LF336W_hist
            bin_edges["LF336W"]     = (LF336Wx_edge, LF336Wy_edge)
        if 'F475W' in filters:
            histograms["LF475W"]    = LF475W_hist
            bin_edges["LF475W"]     = (LF475Wx_edge, LF475Wy_edge)
        if 'F814W' in filters:
            histograms["LF814W"]    = LF814W_hist
            bin_edges["LF814W"]     = (LF814Wx_edge, LF814Wy_edge)

        histograms["Mtot"]      = Mtot_hist
        bin_edges["Mtot"]       = (Mx_edge, My_edge)

    else:
        histograms  = None
        bin_edges   = None

    print('Prediction computation time per map : {:.3f} s'.format((time.time()-start_prediction)/Nimgs)+'\n')

    print('***********  end pi-DOC predictions  ***************')
    print('****************************************************\n')
    if make_list:
        print('Info table saved to', os.path.join(outd, 'predictions.txt'))

    return histograms, bin_edges

def make_real_predictions(cfg, **kwargs):

    model, ngpus = load_model(cfg)

    cfg_dset = cfg.dset

    filters = [f.upper() for f in cfg_dset.filters]

    real_data = gen.RealData(
        cfg_dset.data_dir,        
        filters,
        cfg_dset.subresolution,
        cfg_dset.cmdresolution,
        cfg_dset.smoothing,
        cfg_dset.smooth_all,
        use_extinction = cfg_dset.use_extinction,
        cstd = cfg.std_col,
        GCpath = cfg_dset.GC_dir,
        xtra = cfg_dset.dataset
        )

    inputs = real_data.x_set
    Nimgs = real_data.Nimgs
    myGCs = Table.from_pandas(real_data.myGCs)


    savepath = os.path.join(cfg.out_dir, cfg.out_mod, cfg.ood.path)
    if os.path.exists(os.path.join(savepath, 'ood_ipca.joblib')):
        run_ood     = True
        OOD         = pidoc_eval.OODDetection(model=model, feature_layer=cfg.ood.feature_layer)
        ipca        = joblib.load(os.path.join(savepath, 'ood_ipca.joblib'))
        mean        = np.load(os.path.join(savepath, 'ood_mean.npy'))
        cov_inv     = np.load(os.path.join(savepath, 'ood_cov_inv.npy'))
        tau_ood     = np.load(os.path.join(savepath, 'ood_threshold.npy'))
    else:
        run_ood     = False

    print('\n****************************************************')
    print('*******  compute predictions with pi-DOC  ********\n')
    print('total number of maps used as input:', Nimgs)

    start_prediction = time.time()

    print('- - - - - - - - - - - - - - - - - - - - - - - - - ')
    print('                 start predictions                ')
    print('- - - - - - - - - - - - - - - - - - - - - - - - \n')

    if run_ood:
        feats   = OOD.extract(inputs)
        z       = ipca.transform(feats)
        md      = OOD.mahalanobis(z, mean, cov_inv)            
        is_ood  = md > tau_ood                      # True means it IS OOD
    else:
        is_ood  = None
    
    if cfg.dset.mc_dropouts < 2:
        predictions     = model.predict(inputs, verbose=1)
        uncertainties   = None

        # Mean angle from mean predictions
        p_a_cos2 = predictions['p_a_cos2']#.numpy()
        p_a_sin2 = predictions['p_a_sin2']#.numpy()
        p_a = 0.5 * np.arctan2(p_a_sin2, p_a_cos2)
        predictions["p_a"] = p_a
        
    else:

        for layer in model.layers:
            if isinstance(layer, tf.keras.layers.BatchNormalization):
                layer.trainable = False

        def batch_tuple(inputs, batch_size):
            N = inputs[0].shape[0]
            for i in range(0, N, batch_size):
                yield tuple(x[i:i + batch_size] for x in inputs)


        #Initiate Monte-Carlo dropout uncertainty calculations
        predictions   = {k: [] for k in ["flux", "mass", "age", "dis", "ell", "p_a"]}
        uncertainties = {k: [] for k in predictions}

        if cfg.dset.mc_dropouts > 1:
            mc_factor = cfg.dset.mc_factor
        else:
            mc_factor = 1

        if ngpus == 0:
            raise ValueError('It is zero')

        batch_size = int(cfg.dset.batch_size/mc_factor)
        
        batches = batch_tuple(inputs, batch_size) 
        for X in batches:
            
            mean_preds, std_preds, samples = pidoc_eval.mc_dropout_predict_stream2(
                model, 
                X, 
                n_samples=cfg.dset.mc_dropouts,
                angle_keys = ['p_a_cos2', 'p_a_sin2'])

            mean_preds = {
                k: (v.numpy() if tf.is_tensor(v) else np.asarray(v))
                for k, v in mean_preds.items()
            }
            std_preds = {
                k: (v.numpy() if tf.is_tensor(v) else np.asarray(v))
                for k, v in std_preds.items()
            }
            samples = {
                k: (v.numpy() if tf.is_tensor(v) else np.asarray(v))
                for k, v in samples.items()
            }

            # Append batch results
            predictions["flux"].append(mean_preds["flux"])
            uncertainties["flux"].append(std_preds["flux"])

            predictions["mass"].append(mean_preds["mass"])
            uncertainties["mass"].append(std_preds["mass"])

            predictions["age"].append(mean_preds["age"])
            uncertainties["age"].append(std_preds["age"])

            predictions["dis"].append(mean_preds["dis"])
            uncertainties["dis"].append(std_preds["dis"])

            predictions["ell"].append(mean_preds["ell"])
            uncertainties["ell"].append(std_preds["ell"])
            
            cos2_samples = samples['p_a_cos2'].squeeze(-1)  # (n_mc, batch_size)
            sin2_samples = samples['p_a_sin2'].squeeze(-1)  # (n_mc, batch_size)
            
            theta_samples = 0.5 * np.arctan2(sin2_samples, cos2_samples)  # (n_mc, batch_size)
            
            # Circular uncertainty
            x_theta = np.cos(theta_samples)
            y_theta = np.sin(theta_samples)
            
            mean_x = np.mean(x_theta, axis=0)
            mean_y = np.mean(y_theta, axis=0)
            R = np.sqrt(mean_x**2 + mean_y**2)
            
            circular_std = np.sqrt(-2.0 * np.log(np.clip(R, 1e-8, 1.0)))

            # Mean angle from mean predictions
            p_a = np.mean(theta_samples, axis = 0)

            predictions["p_a"].append(p_a)
            uncertainties["p_a"].append(circular_std)

        for k in predictions:
            predictions[k]   = np.concatenate(predictions[k], axis=0)
            uncertainties[k] = np.concatenate(uncertainties[k], axis=0)

            #print(k, predictions[k].shape, uncertainties[k].shape)

    print('Prediction computation time per map : {:.3f} s'.format((time.time()-start_prediction)/Nimgs)+'\n')
    print('***********  end pi-DOC predictions  ***************')
    print('****************************************************\n')

    #Un-standardise inputs
    #print('Flux shape', inputs[0].shape, real_data.mags_stds.shape)    

    Mags    = inputs[0] + real_data.mags_stds[0] #* real_data.mags_stds[1] WARNING
    
    if 'F336W' in filters:
        F336W   = Mags[...,0:1]
    if 'F475W' in filters:
        F475Wid = 1 if 'F336W' in filters else 0
        F475W   = Mags[...,F475Wid:F475Wid+1]
    if 'F814W' in filters:
        F475Wid = 1 if 'F336W' in filters else 0
        F814Wid = F475Wid + 1 if 'F475W' in filters else 1  
        F814W   = Mags[...,F814Wid:F814Wid+1]

    #Un-standardise predictions    
    if isinstance(predictions, list):
        pred_dict = {}
        for j, key in enumerate(['mass', 'age', 'dis', 'ell', 'p_a']):
            pred_dict[key] = predictions[j]

        predictions = pred_dict
    
    predictions['flux'] = predictions['flux'] + real_data.mags_stds[0] #* real_data.mags_stds[1] WARNING
    
    if 'F336W' in filters:
        F336W_mag = predictions['flux'][...,0:1]
    if 'F475W' in filters:
        F475Wid = 1 if 'F336W' in filters else 0
        F475W_mag = predictions['flux'][...,F475Wid:F475Wid+1]
    if 'F814W' in filters:
        F475Wid = 1 if 'F336W' in filters else 0
        F814Wid = F475Wid + 1 if 'F475W' in filters else 1  
        F814W_mag = predictions['flux'][...,F814Wid:F814Wid+1]

    predictions['mass'] = predictions['mass'] * real_data.mass_stds[1] + real_data.mass_stds[0]
    
    predictions['age'] = predictions['age'].squeeze(-1) * real_data.age_stds[1] + real_data.age_stds[0]
    predictions['dis'] = predictions['dis'].squeeze(-1) * real_data.dis_stds[1] + real_data.dis_stds[0]
    predictions['ell'] = predictions['ell'].squeeze(-1) * real_data.ell_stds[1] + real_data.ell_stds[0]
    if predictions['p_a'].shape[-1] == 1:
        predictions['p_a'] = predictions['p_a'].squeeze(-1) #* real_data.p_a_stds[1] + real_data.p_a_stds[0]

    #Total luminosities for images
    if 'F336W' in filters:
        LF336W_img  = utils.m2L(F336W_mag[...,0], predictions['dis'][:,None,None], 'F336W')
        LF336W      = np.log10(np.sum(LF336W_img, axis = (1,2)))
    if 'F475W' in filters:
        LF475W_img  = utils.m2L(F475W_mag[...,0], predictions['dis'][:,None,None], 'F475W')
        LF475W      = np.log10(np.sum(LF475W_img, axis = (1,2)))
    if 'F814W' in filters:        
        LF814W_img  = utils.m2L(F814W_mag[...,0], predictions['dis'][:,None,None], 'F814W')
        LF814W      = np.log10(np.sum(LF814W_img, axis = (1,2)))
    
    #Total mass for images
    Mass_t = np.log10(np.nansum(np.power(10.0, predictions['mass']), axis = (1,2,3)))


    if uncertainties is not None:
        
        #uncertainties['flux'] = uncertainties['flux'] * real_data.mags_stds[1] 

        #Images
        if 'F336W' in filters:
            sF336W_mag = uncertainties['flux'][...,0:1]
        if 'F475W' in filters:
            sF475W_mag = uncertainties['flux'][...,F475Wid:F475Wid+1]
        if 'F814W' in filters:
            sF814W_mag = uncertainties['flux'][...,F814Wid:F814Wid+1]
        
        uncertainties['mass'] = uncertainties['mass'] * real_data.mass_stds[1] 
        
        pred_mags = predictions["flux"].copy()
        flux_img = utils.mags2ergs(pred_mags, real_data.photzpts[-1, None, None, -1])
        del pred_mags
        flux_tot = np.sum(flux_img, axis = (1,2))
        mags_tot = utils.ergs2mags(flux_tot, real_data.photzpts)

        flux_img_uncert     = (np.log(10) / 2.5) * flux_img * uncertainties["flux"]
        tot_flux_img_uncert = np.sqrt(np.sum(flux_img_uncert**2, axis=(1,2)))                
        total_mag_uncert = (2.5 / np.log(10)) * (tot_flux_img_uncert / flux_tot)                
        
        mass_img_uncert         = np.log(10) * np.power(10,predictions["mass"]) * uncertainties["mass"]
        tot_mass_img_uncert     = np.sqrt(np.sum(mass_img_uncert**2, axis=(1,2,3)))
        tot_logmass_img_uncert  = 1/np.log(10) * tot_mass_img_uncert / np.power(10, Mass_t)

        uncertainties['age'] = uncertainties['age'].squeeze(-1) * real_data.age_stds[1]
        uncertainties['dis'] = uncertainties['dis'].squeeze(-1) * real_data.dis_stds[1]
        uncertainties['ell'] = uncertainties['ell'].squeeze(-1) * real_data.ell_stds[1]
        uncertainties['p_a'] = uncertainties['p_a'] * real_data.p_a_stds[1]

        if 'F336W' in filters:
            sigma_LF336W_pix = 0.4 * np.log(10) * LF336W_img * sF336W_mag[...,0]
            sigma_LF336W_mag = np.sqrt(np.sum(sigma_LF336W_pix**2, axis=(1,2)))
            sigma_LF336W_dis = (2.0 / predictions["dis"]) * np.power(10,LF336W) * uncertainties["dis"]
            sigma_LF336W_tot = np.sqrt(sigma_LF336W_mag**2 + sigma_LF336W_dis**2)
            sigma_logLF336W = (1.0 / np.log(10)) * (sigma_LF336W_tot / np.power(10,LF336W))

            m_F336W = mags_tot[:,0]
            s_F336W = total_mag_uncert[:,0]

        if 'F475W' in filters:
            sigma_LF475W_pix = 0.4 * np.log(10) * LF475W_img * sF475W_mag[...,0]
            sigma_LF475W_mag = np.sqrt(np.sum(sigma_LF475W_pix**2, axis=(1,2)))
            sigma_LF475W_dis = (2.0 / predictions["dis"]) * np.power(10,LF475W) * uncertainties["dis"]
            sigma_LF475W_tot = np.sqrt(sigma_LF475W_mag**2 + sigma_LF475W_dis**2)
            sigma_logLF475W = (1.0 / np.log(10)) * (sigma_LF475W_tot / np.power(10,LF475W))

            F475Wid = 1 if 'F336W' in filters else 0
            m_F475W = mags_tot[:,F475Wid]
            s_F475W = total_mag_uncert[:,F475Wid]
        
        if 'F814W' in filters:
            sigma_LF814W_pix = 0.4 * np.log(10) * LF814W_img * sF814W_mag[...,0]
            sigma_LF814W_mag = np.sqrt(np.sum(sigma_LF814W_pix**2, axis=(1,2)))
            sigma_LF814W_dis = (2.0 / predictions["dis"]) * np.power(10,LF814W) * uncertainties["dis"]
            sigma_LF814W_tot = np.sqrt(sigma_LF814W_mag**2 + sigma_LF814W_dis**2)
            sigma_logLF814W = (1.0 / np.log(10)) * (sigma_LF814W_tot / np.power(10,LF814W))
                
            F475Wid = 1 if 'F336W' in filters else 0
            F814Wid = F475Wid + 1 if 'F475W' in filters else 1
            m_F814W = mags_tot[:,F814Wid]
            s_F814W = total_mag_uncert[:,F814Wid]

    out = os.path.join(cfg.out_dir, cfg.out_mod, cfg_dset.GC_out_dir)
    os.makedirs(out, exist_ok = True)
    
    #GC_predictions
    GC_imgs = np.concatenate([
        F336W if 'F336W' in filters else np.zeros_like(predictions["mass"]),
        F475W if 'F475W' in filters else np.zeros_like(predictions["mass"]),
        F814W if 'F814W' in filters else np.zeros_like(predictions["mass"]),
        F336W_mag if 'F336W' in filters else np.zeros_like(predictions["mass"]),
        F475W_mag if 'F475W' in filters else np.zeros_like(predictions["mass"]),
        F814W_mag if 'F814W' in filters else np.zeros_like(predictions["mass"]),
        predictions['mass']
        ], axis = -1)
    
    if uncertainties is not None:

        sGC_imgs = np.concatenate([
            sF336W_mag if 'F336W' in filters else np.zeros_like(uncertainties["mass"]),
            sF475W_mag if 'F475W' in filters else np.zeros_like(uncertainties["mass"]),
            sF814W_mag if 'F814W' in filters else np.zeros_like(uncertainties["mass"]),                        
            uncertainties['mass']
            ], axis = -1)

        GC_pred = {
            'Name'      : myGCs['Name'].value,
            'Ra'        : myGCs['Ra'].value,
            'Dec'       : myGCs['Dec'].value,
            'L_F336W'       : LF336W if 'F336W' in filters else np.zeros(Nimgs),
            'L_F336W_sigma' : sigma_logLF336W if 'F336W' in filters else np.zeros(Nimgs),
            'L_F475W'       : LF475W if 'F475W' in filters else np.zeros(Nimgs),
            'L_F475W_sigma' : sigma_logLF475W if 'F475W' in filters else np.zeros(Nimgs),
            'L_F814W'       : LF814W if 'F814W' in filters else np.zeros(Nimgs),
            'L_F814W_sigma' : sigma_logLF814W if 'F814W' in filters else np.zeros(Nimgs),
            'm_F336W'       : m_F336W if 'F336W' in filters else np.zeros(Nimgs),
            'm_F336W_sigma' : s_F336W if 'F336W' in filters else np.zeros(Nimgs),
            'm_F475W'       : m_F475W if 'F475W' in filters else np.zeros(Nimgs),
            'm_F475W_sigma' : s_F475W if 'F475W' in filters else np.zeros(Nimgs),
            'm_F814W'       : m_F814W if 'F814W' in filters else np.zeros(Nimgs),
            'm_F814W_sigma' : s_F814W if 'F814W' in filters else np.zeros(Nimgs),
            'Mass'          : Mass_t,
            'Mass_sigma'    : tot_logmass_img_uncert,
            'Age'           : predictions['age'],
            'Age_sigma'     : uncertainties['age'],
            'Dis'           : predictions['dis'],
            'Dis_sigma'     : uncertainties['dis'],
            'Ell'           : predictions['ell'],
            'Ell_sigma'     : uncertainties['ell'],
            'P_a'           : predictions['p_a'],
            'P_a_sigma'     : uncertainties['p_a'],
            'OOD'           : np.int64(is_ood) if run_ood else np.full(Nimgs, -1),
            'Mahalanobis'   : md if run_ood else np.full(Nimgs, -1)
            }

    else:
        GC_pred = {
            'Name'      : myGCs['Name'].value,
            'Ra'        : myGCs['Ra'].value,
            'Dec'       : myGCs['Dec'].value,
            'L_F336W'   : LF336W if 'F336W' in filters else np.zeros(Nimgs),
            'L_F475W'   : LF475W if 'F475W' in filters else np.zeros(Nimgs),
            'L_F814W'   : LF814W if 'F814W' in filters else np.zeros(Nimgs),
            'Mass'      : Mass_t,
            'Age'       : predictions['age'],
            'Dis'       : predictions['dis'],
            'Ell'       : predictions['ell'],
            'P_a'       : predictions['p_a'],
            'OOD'       : np.int64(is_ood) if run_ood else np.full(Nimgs, -1),
            'Mahalanobis'   : md if run_ood else np.full(Nimgs, -1)
            }        

    df_pred = DataFrame(GC_pred)
    if cfg_dset.use_extinction:
        df_pred.to_csv(os.path.join(out, 'pidoc_predictions_extinction.csv'))
        np.save(os.path.join(out, 'pidoc_predictions_extinction.npy'), GC_imgs)
        if uncertainties is not None:
            np.save(os.path.join(out, 'pidoc_uncertainties_extinction.npy'), sGC_imgs)
    else:
        df_pred.to_csv(os.path.join(out, 'pidoc_predictions.csv'))
        np.save(os.path.join(out, 'pidoc_predictions.npy'), GC_imgs)
        if uncertainties is not None:
            np.save(os.path.join(out, 'pidoc_uncertainties.npy'), sGC_imgs)


### Mosaic 

def display_mosaic_prediction(
        pathimage,
        L_testset,
        M_testset,
        B_testset,
        age_testset,
        dis_testset,
        ell_testset,
        p_a_testset,        
        prediction_M,
        prediction_B,
        prediction_age, 
        prediction_dis, 
        prediction_ell,
        prediction_p_a,
        uncertainty_M   = None,
        uncertainty_B   = None,
        uncertainty_age = None, 
        uncertainty_dis = None, 
        uncertainty_ell = None,
        uncertainty_p_a = None,        
        seed            = 0,
        vminL           =-6,
        vmaxL           =-3,
        vminM           =-1.5,
        vmaxM           =0.75,
        filters         = 'F814W',
        plot_ellipse    = True,
        **kwargs):
    '''Displays a mosaic of 4 maps next to each other, the first row being the flux mass (part of input for pi-DOC), the second row is the true mass map and the third row the predicted mass map. True and predicted age/distance are plotted as labels.
    pathimage: location of the saved figure with the name of "mosaic_predictions_maps.png"
    L_testset: input flux maps
    M_testset: true mass maps of the input luminosity maps
    distanceage_testset: true distances and age of the input luminosity maps
    prediction_M: mass maps predicted by pi-DOC
    prediction_distance_age: ange and distances predicted by pi-DOC
    '''
    title_font      =  kwargs.get('title_font', {'size':'15','color':'white'})
    distance_font   = kwargs.get('distance_font',{'size':'12','color':'yellow'})
    age_font        = kwargs.get('age_font',{'size':'12','color':'red'})
    ell_font        = kwargs.get('ell_font',{'size':'12','color':'gold'})
    p_a_font        = kwargs.get('p_a_font',{'size':'12','color':'chartreuse'})
    mass_font       = kwargs.get('mass_font',{'size':'12','color':'white'})
    map_label_font  = kwargs.get('map_label_font',{'size':'15','color':'white'})
    
    label_font      = kwargs.get('label_font',{'size':'15', 'color':'black'})

    if seed:
        np.random.seed(seed)

    radius          = kwargs.get('radius', False)
    factor          = kwargs.get('factor', 1.0)
    OOD             = kwargs.get('OOD', None)    

    #select randomly 4 maps for which you will plot the predictions
    n = 4
    maps_tot=np.shape(M_testset)[0]
    
    if maps_tot == n:
        start_maps = np.arange(n)
    else:
        start_maps = np.random.choice(range(0, maps_tot), n)

    print('Mosaic indices:', start_maps)
    fig,ax  =  plt.subplots(nrows = 3, ncols = n,sharex = 'col', sharey = 'row', figsize = (4*n, 12))
        
    fig2,ax2  =  plt.subplots(nrows = 3, ncols = n,sharex = 'col', sharey = 'row', figsize = (4*n, 12))
    fig3,ax3  =  plt.subplots(nrows = 5, ncols = n,sharex = 'col', sharey = 'row', figsize = (4*n, 20))
    
    map_label = ['a','b','c','d']
    
    for j in range(n):

        L_test = L_testset[start_maps[j]]
        M_test = M_testset[start_maps[j]]
        B_test = B_testset[start_maps[j]]
        a_test = age_testset[start_maps[j]]
        d_test = dis_testset[start_maps[j]]
        e_test = ell_testset[start_maps[j]]
        p_test = p_a_testset[start_maps[j]]

        M_pred = prediction_M[start_maps[j]]
        B_pred = prediction_B[start_maps[j]]
        a_pred = prediction_age[start_maps[j]]
        d_pred = prediction_dis[start_maps[j]]
        e_pred = prediction_ell[start_maps[j]]
        p_pred = prediction_p_a[start_maps[j]]        

        M_sigma = uncertainty_M[start_maps[j]] if uncertainty_M is not None else None
        B_sigma = uncertainty_B[start_maps[j]] if uncertainty_B is not None else None
        a_sigma = uncertainty_age[start_maps[j]] if uncertainty_age is not None else None
        d_sigma = uncertainty_dis[start_maps[j]] if  uncertainty_dis is not None else None
        e_sigma = uncertainty_ell[start_maps[j]] if  uncertainty_ell is not None else None
        p_sigma = uncertainty_p_a[start_maps[j]] if  uncertainty_p_a is not None else None

        #plot the 4 selected luminosity maps
        im1a = ax[0,j].imshow(L_test, origin = 'lower', extent = [-6,6,-6,6],cmap = 'bone_r',vmin = vminL,vmax = vmaxL)
        im2a = ax2[0,j].imshow(L_test, origin = 'lower', extent = [-6,6,-6,6],cmap = 'bone_r',vmin = vminL,vmax = vmaxL)
        im3a = ax3[0,j].imshow(L_test, origin = 'lower', extent = [-6,6,-6,6],cmap = 'bone_r',vmin = vminL,vmax = vmaxL)
        
        ax[0,0].text(0,5,'Input mag',title_font, ha='center')
        ax2[0,0].text(0,5,'Input mag',title_font, ha='center')
        ax3[0,0].text(-5,5,'Input mag',title_font, ha='left')
        
        ax[0,j].text(-5,-5.5,'({})'.format(map_label[j]),map_label_font)
        ax2[0,j].text(-5,-5.5,'({})'.format(map_label[j]),map_label_font)
        ax3[0,j].text(-5,-5.5,'({})'.format(map_label[j]),map_label_font)

        if OOD is not None:
            if OOD[start_maps[j]]:
                ax[2,j].text(5,5,'OOD',title_font, ha='right')                                
                ax2[2,j].text(5,5,'OOD',title_font, ha='right')        
                ax3[0,j].text(5,5,'OOD',title_font, ha='right')        

        #plot the 4 corresponding true mass maps + labels of their true distance and age values
        im1b = ax[1,j].imshow(M_test, origin = 'lower', extent = [-6,6,-6,6],cmap = 'gist_heat',vmin = vminM,vmax = vmaxM)
        im3d = ax3[3,j].imshow(M_test, origin = 'lower', extent = [-6,6,-6,6],cmap = 'gist_heat',vmin = vminM,vmax = vmaxM)
        
        if dis_testset is not None:
            t = ax[1,j].text(-5.5,-5.5,'D = {:.1f} kpc'.format(d_test), distance_font)
            t.set_bbox(dict(facecolor = 'black', alpha = 0.5, edgecolor = 'none'))

            t = ax3[1,j].text(-5.5,-5.5,'D = {:.1f} kpc'.format(d_test), distance_font)
            t.set_bbox(dict(facecolor = 'black', alpha = 0.5, edgecolor = 'none'))
                
        if age_testset is not None:
            t = ax[1,j].text(5.5,-5.5,'A = {:.1f} Gyr'.format(a_test),age_font,ha='right')
            t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))             
        
            t = ax3[1,j].text(5.5,-5.5,'A = {:.1f} Gyr'.format(a_test),age_font,ha='right')
            t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))             
        
        t = ax[1,j].text(-5.5,-3.0,rf'$\mathrm{{log}}M/\mathrm{{M}}_\odot$ = {np.log10(np.power(10,M_test).sum()):.1f}', mass_font)
        t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))
        
        t = ax3[3,j].text(-5.5,-4.25,rf'$\mathrm{{log}}M/\mathrm{{M}}_\odot$ = {np.log10(np.power(10,M_test).sum()):.1f}', mass_font)
        t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))

        if ell_testset is not None and p_a_testset is not None:
            
            angle = (np.degrees(p_test)+180)%180

            if plot_ellipse:
                max_idx     = np.argmax(M_test)
                center_of_GC = np.unravel_index(max_idx, M_test.shape)[::-1]

                if radius:
                    r_half_test = 2 * get_half_mass_radius(np.power(10,M_test), center_of_GC)
                else:
                    r_half_test = None
                #e, xy0, xy1 = input_ellipse(e_test, p_test, center_of_GC, npix=M_test.shape[0], scale = 0.04, color = ell_font['color'])
                e, xy0, xy1 = input_ellipse(e_test, p_test, center_of_GC, npix=M_test.shape[0], scale = 0.04, radius = r_half_test, factor = factor)

                ax[1,j].add_patch(e)                

                ax[1,j].annotate(
                    "",                 # text
                    xy=xy1,                # arrow tip (end point)
                    xytext=xy0,            # text position (start point)
                    arrowprops=dict(
                        arrowstyle="-",
                        color=p_a_font['color'],                        
                    ),
                    ha='center',
                    va='center'
                )

                e, xy0, xy1 = input_ellipse(e_test, p_test, center_of_GC, npix=M_test.shape[0], scale = 0.04, radius = r_half_test, factor = factor)

                ax3[3,j].add_patch(e)                

                ax3[3,j].annotate(
                    "",                 # text
                    xy=xy1,                # arrow tip (end point)
                    xytext=xy0,            # text position (start point)
                    arrowprops=dict(
                        arrowstyle="-",
                        color=p_a_font['color'],                        
                    ),
                    ha='center',
                    va='center'
                )
                            
            t = ax[1,j].text(-5.5,-4.25,'e = {:.2f}'.format(e_test), ell_font)
            t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))   
            t = ax[1,j].text(5.5,-4.25,r'$P.A.$'+' = {:.1f} deg'.format(angle), p_a_font, ha='right')
            t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))   

            t = ax3[3,j].text(-5.5,-5.5,'e = {:.2f}'.format(e_test), ell_font)
            t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))   
            t = ax3[3,j].text(5.5,-5.5,r'$P.A.$'+' = {:.1f} deg'.format(angle), p_a_font, ha='right')
            t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))   


        if r_half_test is not None and dis_testset is not None: #TODO: Propagate error for half-light radius
            theta_rad = np.deg2rad((r_half_test/2*0.04) / 3600.)  # convert arcsec -> radians
            R_pc = d_test*1000 * theta_rad
            t = ax[1,j].text(5.5,-3,rf'$\mathrm{{r}}_{{50\%}}$ = {R_pc:.1f} pc', mass_font, ha='right')
            t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))                                    

            t = ax3[3,j].text(5.5,-4.25,rf'$\mathrm{{r}}_{{50\%}}$ = {R_pc:.1f} pc', mass_font, ha='right')
            t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))                                    

        ax[1,0].text(0,5,'True mass',title_font, ha='center')
        ax3[3,0].text(-5,5,'True mass',title_font, ha='left')
        
        #plot the 4 corresponding true cluster maps + labels of their true distance and age values
        
        im2b = ax2[1,j].imshow(B_test, origin = 'lower', extent = [-6,6,-6,6], cmap = 'bone_r', vmin = vminL,vmax = vmaxL)
        im3b = ax3[1,j].imshow(B_test, origin = 'lower', extent = [-6,6,-6,6], cmap = 'bone_r', vmin = vminL,vmax = vmaxL)
        if dis_testset is not None:
            t = ax2[1,j].text(-5.5,-5.5, 'D = {:.1f} kpc'.format(d_test), distance_font)
            t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))

            Ltot = utils.m2L(B_test, d_test, filters)
            if B_sigma is not None:
                lums_string = rf'$\mathrm{{log}}L/\mathrm{{L}}_\odot$ = {np.log10((Ltot).sum()):.1f} ± {B_sigma:.2f}'
            else:
                lums_string = rf'$\mathrm{{log}}L/\mathrm{{L}}_\odot$ = {np.log10((Ltot).sum()):.1f}'

            t = ax2[1,j].text(-5.5,-3.0,lums_string, mass_font)
            t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))        

            t = ax3[1,j].text(-5.5,-4.25,lums_string, mass_font)
            t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))        

        if age_testset is not None:
            t = ax2[1,j].text(5.5,-5.5,'A = {:.1f} Gyr'.format(a_test),age_font,ha='right')
            t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))

        if ell_testset is not None and p_a_testset is not None:
            
            if plot_ellipse:

                if radius:
                    r_Lhalf_test = 2 * get_half_mass_radius(Ltot, center_of_GC) #Luminosity!!
                else:
                    r_Lhalf_test = None

                e, xy0, xy1 = input_ellipse(e_test, p_test, center_of_GC, npix=M_test.shape[0], scale = 0.04, radius = r_Lhalf_test, factor = factor)
                #e, xy0, xy1 = input_ellipse(e_test, p_test, center_of_GC, npix=M_test.shape[0], scale = 0.04, color = ell_font['color'])

                ax2[1,j].add_patch(e)                

                ax2[1,j].annotate(
                    "",                 # text
                    xy=xy1,                # arrow tip (end point)
                    xytext=xy0,            # text position (start point)
                    arrowprops=dict(
                        arrowstyle="-",
                        color=p_a_font['color'],                        
                    ),
                    ha='center',
                    va='center'
                )

                e, xy0, xy1 = input_ellipse(e_test, p_test, center_of_GC, npix=M_test.shape[0], scale = 0.04, radius = r_Lhalf_test, factor = factor)
                #e, xy0, xy1 = input_ellipse(e_test, p_test, center_of_GC, npix=M_test.shape[0], scale = 0.04, color = ell_font['color'])

                ax3[1,j].add_patch(e)                

                ax3[1,j].annotate(
                    "",                 # text
                    xy=xy1,                # arrow tip (end point)
                    xytext=xy0,            # text position (start point)
                    arrowprops=dict(
                        arrowstyle="-",
                        color=p_a_font['color'],                        
                    ),
                    ha='center',
                    va='center'
                )

            t = ax2[1,j].text(-5.5,-4.25,'e = {:.2f}'.format(e_test), ell_font)
            t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))   
            t = ax2[1,j].text(5.5,-4.25,r'$P.A.$'+' = {:.1f} deg'.format(angle), p_a_font, ha='right')
            t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))   

        ax2[1,0].text(0,5,'True cluster',title_font, ha='center')    
        ax3[1,0].text(-5,5,'True cluster',title_font, ha='left')    

        if r_Lhalf_test is not None and dis_testset is not None: #TODO: Propagate error for half-light radius
            theta_rad = np.deg2rad((r_Lhalf_test/2*0.04) / 3600.)  # convert arcsec -> radians
            R_pc = d_test*1000 * theta_rad
            t = ax2[1,j].text(5.5,-3,rf'$\mathrm{{r}}_{{50\%}}$ = {R_pc:.1f} pc', mass_font, ha='right')
            t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))                                    
            t = ax3[1,j].text(5.5,-4.25,rf'$\mathrm{{r}}_{{50\%}}$ = {R_pc:.1f} pc', mass_font, ha='right')
            t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))                                    

        #plot the 4 corresponding predicted mass maps from pi-DOC + labels with their predicted distance and age values
        im1c = ax[2,j].imshow(M_pred, origin = 'lower', extent = [-6,6,-6,6],cmap = 'gist_heat',vmin = vminM,vmax = vmaxM)
        ax[2,0].text(0,5,'Predicted mass',title_font, ha='center')

        im3e = ax3[4,j].imshow(M_pred, origin = 'lower', extent = [-6,6,-6,6],cmap = 'gist_heat',vmin = vminM,vmax = vmaxM)
        ax3[4,0].text(-5,5,'Predicted mass',title_font, ha='left')
                
        if prediction_dis is not None:            
            if d_sigma is not None:
                dis_string = 'D = {:.1f} ± {:.1f} kpc'.format(d_pred, d_sigma)
            else:
                dis_string = 'D = {:.1f} kpc'.format(d_pred)

            t = ax[2,j].text(-5.5,-5.5,dis_string,distance_font)
            t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))

            t = ax3[2,j].text(-5.5,-5.5,dis_string,distance_font)
            t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))

            Ltot = utils.m2L(B_pred, d_pred, filters)
            if B_sigma is not None:
                lums_string = rf'$\mathrm{{log}}L/\mathrm{{L}}_\odot$ = {np.log10((Ltot).sum()):.1f} ± {B_sigma:.2f}'
            else:
                lums_string = rf'$\mathrm{{log}}L/\mathrm{{L}}_\odot$ = {np.log10((Ltot).sum()):.1f}'

            t = ax2[2,j].text(-5.5,-3.0,lums_string, mass_font)
            t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))   
        
            t = ax3[2,j].text(-5.5,-4.25,lums_string, mass_font)
            t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))   
        

        if prediction_age is not None:
            if a_sigma is not None:
                age_string = 'A = {:.1f} ± {:.1f} Gyr'.format(a_pred, a_sigma)
            else:
                age_string = 'A = {:.1f} Gyr'.format(a_pred)
            
            t = ax[2,j].text(5.5,-5.5,age_string,age_font,ha='right')
            t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))     
        
            t = ax3[2,j].text(5.5,-5.5,age_string,age_font,ha='right')
            t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))     
        
        if prediction_ell is not None and prediction_p_a is not None:            
            angle = (np.degrees(p_pred)+180)%180            
            angle_sigma = np.degrees(p_sigma) if p_sigma is not None else None
            
            e_pred = max(0, e_pred)

            if plot_ellipse:
                max_idx     = np.argmax(M_pred)
                center_of_GC = np.unravel_index(max_idx, M_pred.shape)[::-1]

                if radius:
                    r_half = 2 * get_half_mass_radius(np.power(10,M_pred), center_of_GC)
                else:
                    r_half = None
                
                e, xy0, xy1 = input_ellipse(e_pred, p_pred, center_of_GC, npix=M_pred.shape[0], scale = 0.04, radius = r_half, factor = factor)
                #e, xy0, xy1 = input_ellipse(e_pred, p_pred, center_of_GC, npix=M_pred.shape[0], scale = 0.04, color = ell_font['color'])

                ax[2,j].add_patch(e)                

                ax[2,j].annotate(
                    "",                 # text
                    xy=xy1,                # arrow tip (end point)
                    xytext=xy0,            # text position (start point)
                    arrowprops=dict(
                        arrowstyle="-",
                        color=p_a_font['color'],                        
                    ),
                    ha='center',
                    va='center'
                )

                e, xy0, xy1 = input_ellipse(e_pred, p_pred, center_of_GC, npix=M_pred.shape[0], scale = 0.04, radius = r_half, factor = factor)

                ax3[4,j].add_patch(e)                

                ax3[4,j].annotate(
                    "",                 # text
                    xy=xy1,                # arrow tip (end point)
                    xytext=xy0,            # text position (start point)
                    arrowprops=dict(
                        arrowstyle="-",
                        color=p_a_font['color'],                        
                    ),
                    ha='center',
                    va='center'
                )

            if e_sigma is not None:
                ell_string = 'e = {:.2f} ± {:.2f}'.format(e_pred, e_sigma)
            else:
                ell_string = 'e = {:.2f}'.format(e_pred)
            
            if p_sigma is not None:
                p_a_string = r'$P.A.$'+' = {:.1f} ± {:.1f} deg'.format(angle, angle_sigma)
            else:
                p_a_string = r'$P.A.$'+' = {:.1f} deg'.format(angle)
            
            t = ax[2,j].text(-5.5,-4.25, ell_string, ell_font)
            t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))   
            t = ax[2,j].text(5.5,-4.25, p_a_string, p_a_font,ha='right')
            t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))   
            
            t = ax3[4,j].text(-5.5,-5.5, ell_string, ell_font)
            t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))   
            t = ax3[4,j].text(5.5,-5.5, p_a_string, p_a_font,ha='right')
            t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))   


            if M_sigma is not None:
                mass_string = rf'$\mathrm{{log}}M/\mathrm{{M}}_\odot$ = {np.log10(np.power(10,M_pred).sum()):.1f} ± {M_sigma:.2f}'
            else:
                mass_string = rf'$\mathrm{{log}}M/\mathrm{{M}}_\odot$ = {np.log10(np.power(10,M_pred).sum()):.1f}'

        t = ax[2,j].text(-5.5,-3, mass_string, mass_font)
        t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))

        t = ax3[4,j].text(-5.5,-4.25, mass_string, mass_font)
        t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))


        if r_half is not None and prediction_dis is not None: #TODO: Propagate error for half-light radius
            theta_rad = np.deg2rad((r_half/2*0.04) / 3600.)  # convert arcsec -> radians
            R_pc = d_pred*1000 * theta_rad
            t = ax[2,j].text(5.5,-3,rf'$\mathrm{{r}}_{{50\%}}$ = {R_pc:.1f} pc', mass_font, ha='right')
            t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))                                    
            t = ax3[4,j].text(5.5,-4.25,rf'$\mathrm{{r}}_{{50\%}}$ = {R_pc:.1f} pc', mass_font, ha='right')
            t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))

        ax[2,0].set_xticks([-5,0,5])
        ax[2,0].set_xticklabels([-5,0,5])
        #ax3[4,0].set_xticks([-5,0,5])
        #ax3[4,0].set_xticklabels([-5,0,5])
        if j>0:
            ax[0,j].tick_params(axis = 'y',which = 'both',left = False)
            ax[1,j].tick_params(axis = 'y',which = 'both',left = False)
            ax[2,j].tick_params(axis = 'y',which = 'both',left = False)
            ax[2,j].set_xticks([-5,0,5])
            ax[2,j].set_xticklabels([-5,0,5])

        im2c = ax2[2,j].imshow(B_pred, origin = 'lower', extent = [-6,6,-6,6],cmap = 'bone_r',vmin = vminL,vmax = vmaxL)
        ax2[2,0].text(0,5,'Predicted GC',title_font, ha='center')
        
        im3c = ax3[2,j].imshow(B_pred, origin = 'lower', extent = [-6,6,-6,6],cmap = 'bone_r',vmin = vminL,vmax = vmaxL)
        ax3[2,0].text(-5,5,'Predicted GC',title_font, ha='left')
        
        if prediction_ell is not None and prediction_p_a is not None:              
            
            if plot_ellipse:

                if radius:
                    r_Lhalf = 2 * get_half_mass_radius(Ltot, center_of_GC)
                else:
                    r_Lhalf = None
                
                e, xy0, xy1 = input_ellipse(e_pred, p_pred, center_of_GC, npix=M_pred.shape[0], scale = 0.04, radius = r_Lhalf, factor = factor)

                #e, xy0, xy1 = input_ellipse(e_pred, p_pred, center_of_GC, npix=M_pred.shape[0], scale = 0.04, color = ell_font['color'])
                
                ax2[2,j].add_patch(e)                

                ax2[2,j].annotate(
                    "",                 # text
                    xy=xy1,                # arrow tip (end point)
                    xytext=xy0,            # text position (start point)
                    arrowprops=dict(
                        arrowstyle="-",
                        color=p_a_font['color'],                        
                    ),
                    ha='center',
                    va='center'
                )

                e, xy0, xy1 = input_ellipse(e_pred, p_pred, center_of_GC, npix=M_pred.shape[0], scale = 0.04, radius = r_Lhalf, factor = factor)

                #e, xy0, xy1 = input_ellipse(e_pred, p_pred, center_of_GC, npix=M_pred.shape[0], scale = 0.04, color = ell_font['color'])
                
                ax3[2,j].add_patch(e)                

                ax3[2,j].annotate(
                    "",                 # text
                    xy=xy1,                # arrow tip (end point)
                    xytext=xy0,            # text position (start point)
                    arrowprops=dict(
                        arrowstyle="-",
                        color=p_a_font['color'],                        
                    ),
                    ha='center',
                    va='center'
                )

            t = ax2[2,j].text(-5.5,-4.25, ell_string, ell_font)
            t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))   
            t = ax2[2,j].text(5.5,-4.25, p_a_string, p_a_font,ha='right')
            t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))   

        if r_Lhalf is not None and prediction_dis is not None: #TODO: Propagate error for half-light radius
            theta_rad = np.deg2rad((r_Lhalf/2*0.04) / 3600.)  # convert arcsec -> radians
            R_pc = d_pred*1000 * theta_rad
            t = ax2[2,j].text(5.5,-3,rf'$\mathrm{{r}}_{{50\%}}$ = {R_pc:.1f} pc', mass_font, ha='right')
            t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))
            t = ax3[2,j].text(5.5,-4.25,rf'$\mathrm{{r}}_{{50\%}}$ = {R_pc:.1f} pc', mass_font, ha='right')
            t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))


        if prediction_dis is not None:            
            t = ax2[2,j].text(-5.5,-5.5,dis_string,distance_font,ha='left')
            t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))

        if prediction_age is not None:
            t = ax2[2,j].text(5.5,-5.5,age_string,age_font,ha='right')
            t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))
        
        for a in ax.ravel():
            a.set_xticks([])
            a.set_yticks([])
        for a in ax2.ravel():
            a.set_xticks([])
            a.set_yticks([])
        for a in ax3.ravel():
            a.set_xticks([])
            a.set_yticks([])

        
        xl, xr = 1,5
        ymid = -5
        xmid = 0.5 * (xl + xr)      

        ax[0,0].annotate(
            "",                      # no text here
            xy=(xr, ymid),              # end point
            xytext=(xl, ymid),          # start point
            arrowprops=dict(
                arrowstyle="-",
                color='white',
            )
        )        
        ax2[0,0].annotate(
            "",                      # no text here
            xy=(xr, ymid),              # end point
            xytext=(xl, ymid),          # start point
            arrowprops=dict(
                arrowstyle="-",
                color='white',
            )
        )        
        ax3[0,0].annotate(
            "",                      # no text here
            xy=(xr, ymid),              # end point
            xytext=(xl, ymid),          # start point
            arrowprops=dict(
                arrowstyle="-",
                color='white',
            )
        )        

        # Add centered label slightly above the line
        ax[0,0].text(
            xmid,
            ymid + 0.1,              # small vertical offset
            '4"',
            ha='center',
            va='bottom',
            color='white'
        )
        ax2[0,0].text(
            xmid,
            ymid + 0.1,              # small vertical offset
            '4"',
            ha='center',
            va='bottom',
            color='white'
        )
        ax3[0,0].text(
            xmid,
            ymid + 0.1,              # small vertical offset
            '4"',
            ha='center',
            va='bottom',
            color='white'
        )
    
    cbar = colorbar(im1a,f'mag {filters}',fontsize=label_font['size'])
    cbar = cbar.ax.invert_yaxis()
    colorbar(im1b,r'$log_{10}(\mathrm{M}/\mathrm{M}_{\odot})$',fontsize=label_font['size'])
    colorbar(im1c,r'$log_{10}(\mathrm{M}/\mathrm{M}_{\odot})$',fontsize=label_font['size'])
    fig.subplots_adjust(wspace = 0, hspace = 0)
    #fig.suptitle(f'Top: {filters} flux maps \n Middle: true mass maps, distance and age \n Bottom: predicted mass maps, distance and age',size = label_font['size'])
    
    savedpath = os.path.join(pathimage,'Mosaics','mosaic_predictions_maps_{}-{}-{}-{}-{}.png'.format(start_maps[0],start_maps[1],start_maps[2],start_maps[3],filters))
    os.makedirs(os.path.join(pathimage,'Mosaics'), exist_ok=True)
    fig.savefig(savedpath,dpi=800, bbox_inches = 'tight')
    
    print('--> Figure of 4 mass maps, with distance and age predictions saved: ', savedpath)
    
    #cluster
    cbar = colorbar(im2a,f'mag {filters}', fontsize=label_font['size'])
    cbar.ax.invert_yaxis()
    cbar = colorbar(im2b,f'mag {filters}', fontsize=label_font['size'])
    cbar.ax.invert_yaxis()
    cbar = colorbar(im2c,f'mag {filters}', fontsize=label_font['size'])
    cbar.ax.invert_yaxis()
    fig2.subplots_adjust(wspace = 0, hspace = 0)
    #fig2.suptitle(f'Top: {filters} magnitude maps \n Middle: true cluster, distance and age \n Bottom: predicted cluster, distance and age',size = label_font['size'])
    savedpath2 = os.path.join(pathimage,'Mosaics','mosaic_predictions_maps_cluster_{}-{}-{}-{}-{}.png'.format(start_maps[0],start_maps[1],start_maps[2],start_maps[3],filters))
    fig2.savefig(savedpath2, dpi=800, bbox_inches = 'tight')
    
    print('--> Figure of 4 flux maps, with distance and age predictions saved: ', savedpath2)
    
    #everything
    cbar = shared_colorbar(fig3, im3b, ax3[:3,-1], label = f'mag {filters}', fontsize=label_font['size'], width = 0.02, pad = 0.01)
    cbar.ax.invert_yaxis()
    shared_colorbar(fig3, im3e, ax3[3:,-1], label = r'$log_{10}(\mathrm{M}/\mathrm{M}_{\odot})$',fontsize=label_font['size'], width = 0.02, pad = 0.01)
    
    fig3.subplots_adjust(wspace = 0, hspace = 0)
    #fig2.suptitle(f'Top: {filters} magnitude maps \n Middle: true cluster, distance and age \n Bottom: predicted cluster, distance and age',size = label_font['size'])
    savedpath3 = os.path.join(pathimage,'Mosaics','mosaic_predictions_maps_mass_cluster_{}-{}-{}-{}-{}.png'.format(start_maps[0],start_maps[1],start_maps[2],start_maps[3],filters))
    fig3.savefig(savedpath3, dpi=800, bbox_inches = 'tight')
    
    print('--> Figure of 4 flux maps, mass maps, with distance, age, ellipticity, and position angle predictions saved: ', savedpath3)
    
    return

def display_mosaic_prediction_rgb(
        pathimage,
        L_testset,  #input
        M_testset,
        B_testset,
        age_testset,
        dis_testset,
        ell_testset,
        p_a_testset,                        
        prediction_M,
        prediction_B,
        prediction_age, 
        prediction_dis, 
        prediction_ell,
        prediction_p_a,
        uncertainty_M   = None,
        uncertainty_B   = None,
        uncertainty_age = None, 
        uncertainty_dis = None, 
        uncertainty_ell = None,
        uncertainty_p_a = None,
        seed            = 0,
        vminM           = -0.1,
        vmaxM           = 2.0,        
        plot_ellipse    = True,
        start_maps      = [120,  87,  50, 174],
        **kwargs):
    '''Displays a mosaic of 4 maps next to each other, the first row being the flux mass (part of input for pi-DOC), the second row is the true mass map and the third row the predicted mass map. True and predicted age/distance are plotted as labels.
    pathimage: location of the saved figure with the name of "mosaic_predictions_maps.png"
    L_testset: input flux maps
    M_testset: true mass maps of the input luminosity maps
    distanceage_testset: true distances and age of the input luminosity maps
    prediction_M: mass maps predicted by pi-DOC
    prediction_distance_age: ange and distances predicted by pi-DOC
    '''
    title_font      = kwargs.get('title_font', {'size':'15','color':'white'})
    distance_font   = kwargs.get('distance_font',{'size':'12','color':'yellow'})
    age_font        = kwargs.get('age_font',{'size':'12','color':'red'})
    ell_font        = kwargs.get('ell_font',{'size':'12','color':'gold'})
    p_a_font        = kwargs.get('p_a_font',{'size':'12','color':'chartreuse'})
    mass_font       = kwargs.get('mass_font',{'size':'12','color':'white'})
    map_label_font  = kwargs.get('map_label_font',{'size':'15','color':'white'})
    
    label_font      = kwargs.get('label_font',{'size':'15', 'color':'black'})

    if seed:
        np.random.seed(seed)

    radius          = kwargs.get('radius', False)        
    factor          = kwargs.get('factor', 1.0)
    OOD             = kwargs.get('OOD', None)  
    extent          = kwargs.get('extent', [-6,6,-6,6])
    filters         = kwargs.get('filters', ('F336W', 'F475W', 'F814W'))

    norm_type       = kwargs.get('norm', 'asinh')  
    power           = kwargs.get('power', 1.0)
    vmin            = kwargs.get('vmin', None)
    vmax            = kwargs.get('vmax', None)

    #select randomly 4 maps for which you will plot the predictions
    n = 4
    maps_tot=np.shape(M_testset)[0]
    #print(M_testset.shape, maps_tot)
    if maps_tot == n:
        start_maps = np.arange(n)
    else:
        start_maps = np.random.choice(range(0, maps_tot), n)
    
    assert L_testset.shape[-1] == 3

    #print('Shape', L_testset.shape, B_testset.shape)


    RGB_inpt = 10**(-0.4*L_testset.copy())
    RGB_test = 10**(-0.4*B_testset[start_maps].copy())
    RGB_pred = 10**(-0.4*prediction_B[start_maps].copy())


    print('RGB Mosaic indices:', start_maps)
    fig,ax  =  plt.subplots(nrows = 5, ncols = n,sharex = 'col', sharey = 'row', figsize = (4*n, 20))

    map_label = ['a','b','c','d']
    
    for j in range(n):

        M_test = M_testset[start_maps[j]]

        L_test = RGB_inpt[j]
        L_test = apply_rgb_scaler(L_test, scaler1)
        #print(f'Predicted: {np.min(L_test):.3e}, {np.mean(L_test):.3e}, {np.max(L_test):.3e}')
        
        B_test_rgb = RGB_test[j]
        B_test_rgb = apply_rgb_scaler(B_test_rgb, scaler2)
        B_test = B_testset[start_maps[j]]
        #print(f'Predicted: {np.min(B_test_rgb):.3e}, {np.mean(B_test_rgb):.3e}, {np.max(B_test_rgb):.3e}')

        B_pred = RGB_pred[j]
        B_pred = apply_rgb_scaler(B_pred, scaler2)
        #print(f'Predicted: {np.min(B_pred):.3e}, {np.mean(B_pred):.3e}, {np.max(B_pred):.3e}')

        a_test = age_testset[start_maps[j]]
        d_test = dis_testset[start_maps[j]]
        e_test = ell_testset[start_maps[j]]
        p_test = p_a_testset[start_maps[j]]
        
        M_pred = prediction_M[start_maps[j]]
        L_pred = prediction_B[start_maps[j]]

        a_pred = prediction_age[start_maps[j]]
        d_pred = prediction_dis[start_maps[j]]
        e_pred = prediction_ell[start_maps[j]]
        p_pred = prediction_p_a[start_maps[j]]

        M_sigma = uncertainty_M[start_maps[j]] if uncertainty_M is not None else None
        B_sigma = uncertainty_B[start_maps[j]] if uncertainty_B is not None else None
        a_sigma = uncertainty_age[start_maps[j]] if uncertainty_age is not None else None
        d_sigma = uncertainty_dis[start_maps[j]] if  uncertainty_dis is not None else None
        e_sigma = uncertainty_ell[start_maps[j]] if  uncertainty_ell is not None else None
        p_sigma = uncertainty_p_a[start_maps[j]] if  uncertainty_p_a is not None else None


        #plot the 4 selected luminosity maps        
        im1 = ax[0,j].imshow(L_test,extent = [-6,6,-6,6], origin = 'lower', rasterized = True)
        t = ax[0,0].text(-5,5,'Input observation',title_font, ha='left')
        t.set_bbox(dict(facecolor = 'black', alpha = 0.25,edgecolor = 'none'))

        im2 = ax[1,j].imshow(B_test_rgb, extent = extent, origin = 'lower', rasterized = True)
        t = ax[1,0].text(-5,5,'True GC',title_font, ha='left')
        t.set_bbox(dict(facecolor = 'black', alpha = 0.25,edgecolor = 'none'))

        im3 = ax[2,j].imshow(B_pred, extent = extent, origin = 'lower', rasterized = True)
        t = ax[2,0].text(-5,5,'Predicted GC',title_font, ha='left')
        t.set_bbox(dict(facecolor = 'black', alpha = 0.25,edgecolor = 'none'))

        im4 = ax[3,j].imshow(M_test, extent=extent,cmap = 'gist_heat', vmin = vminM, vmax = vmaxM, origin = 'lower', rasterized = True)
        t = ax[3,0].text(-5,5,'True mass map',title_font, ha='left')
        #t.set_bbox(dict(facecolor = 'black', alpha = 0.25,edgecolor = 'none'))

        #plot the 4 corresponding predicted mass maps from pi-DOC + labels with their predicted distance and age values
        im5 = ax[4,j].imshow(M_pred,extent=extent,cmap = 'gist_heat',vmin = vminM,vmax = vmaxM, origin = 'lower', rasterized = True)
        t = ax[4,0].text(-5,5,'Predicted mass map',title_font, ha='left')
        #t.set_bbox(dict(facecolor = 'black', alpha = 0.25,edgecolor = 'none'))


        if OOD is not None:
            if isinstance(OOD, list):
                ooder = OOD[j]
            else:
                ooder = OOD[start_maps[j]]
            if ooder:
                if isinstance(ooder, bool):
                    ax[1,j].text(5,5,'OOD',title_font, ha='right')
                    ax[2,j].text(5,5,'OOD',title_font, ha='right')                                                
                else:
                    #percentile = 100 * np.mean(myGCs['Mahalanobis'] <= OOD[start_maps[j]])
                    ax[1,j].text(5,5,f'{ooder:.0f}th',title_font, ha='right')
                    #ax[2,j].text(5,5,f'{percentile:.0f}th percentile',title_font, ha='right')                                                
                                 
        t = ax[0,j].text(-5.5,-5.5,'({})'.format(map_label[j]),map_label_font)
        #t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))                
        
        if dis_testset is not None:
                                            
            dis_string = 'D = {:.1f} kpc'.format(d_test)

            t = ax[1,j].text(-5.5,-5.5,dis_string,distance_font)
            t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))

        if prediction_dis is not None:
            
            if d_sigma is not None:
                dis_string = 'D = {:.1f} ± {:.1f} kpc'.format(d_pred, d_sigma)
            else:
                dis_string = 'D = {:.1f} kpc'.format(d_pred)

            t = ax[2,j].text(-5.5,-5.5,dis_string,distance_font)
            t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))                        
        
        if age_testset is not None:
                        
            age_string = 'A = {:.1f} Gyr'.format(a_test)
            
            t = ax[1,j].text(5.5,-5.5,age_string,age_font,ha='right')
            t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))

        if prediction_age is not None:
            
            if a_sigma is not None:
                age_string = 'A = {:.1f} ± {:.1f} Gyr'.format(a_pred, a_sigma)
            else:
                age_string = 'A = {:.1f} Gyr'.format(a_pred)
            
            t = ax[2,j].text(5.5,-5.5,age_string,age_font,ha='right')
            t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))            

        if ell_testset is not None and p_a_testset is not None: #Testset half-mass radius
            
            angle = (np.degrees(p_test)+180)%180
                        
            if plot_ellipse:
                max_idx     = np.argmax(M_test)
                center_of_GC = np.unravel_index(max_idx, M_test.shape)[::-1]
                                
                if radius:
                    r_half = 2*get_half_mass_radius(np.power(10,M_test), center_of_GC) #diameter
                else:
                    r_half = None
                
                e, xy0, xy1 = input_ellipse(e_test, p_test, center_of_GC, npix=M_test.shape[0], scale = 0.04, radius = r_half, factor = factor)

                ax[3,j].add_patch(e)

                ax[3,j].annotate(
                    "",                     # text
                    xy=xy1,                 # arrow tip (end point)
                    xytext=xy0,             # text position (start point)
                    arrowprops=dict(
                        arrowstyle="-",
                        color=p_a_font['color'],                        
                    ),
                    ha='center',
                    va='center'
                )

            ell_string = 'e = {:.2f}'.format(e_test)
            p_a_string = r'$P.A.$'+' = {:.1f} deg'.format(angle)
            
            t = ax[3,j].text(-5.5,-5.5, ell_string, ell_font)
            t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))   
            #if e_test != 0:
            t = ax[3,j].text(5.5,-5.5, p_a_string, p_a_font,ha='right')
            t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))   

            mass_string = rf'$\log M/\mathrm{{M}}_\odot$ = {np.log10(np.power(10,M_test).sum()):.1f}'
        
        t = ax[3,j].text(-5.5,-4.25, mass_string, mass_font)
        t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))
        
        if r_half is not None and dis_testset is not None: #TODO: Propagate error for half-light radius
            theta_rad = np.deg2rad((r_half/2*0.04) / 3600.)  # convert arcsec -> radians
            R_pc = d_test*1000 * theta_rad
            
            t = ax[3,j].text(5.5,-4.25,rf'$\mathrm{{r}}_{{50\%}}$ = {R_pc:.1f} pc', mass_font, ha='right')
            t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))


        if prediction_ell is not None and prediction_p_a is not None: #Predicted half-mass radius    
            
            angle = (np.degrees(p_pred)+180)%180
            angle_sigma = np.degrees(p_sigma) if p_sigma is not None else None
            
            if plot_ellipse:
                max_idx     = np.argmax(M_test) #M_pred
                center_of_GC = np.unravel_index(max_idx, M_pred.shape)[::-1]
                                
                if radius:
                    r_half = 2*get_half_mass_radius(np.power(10,M_pred), center_of_GC) #diameter
                else:
                    r_half = None
                
                e, xy0, xy1 = input_ellipse(e_pred, p_pred, center_of_GC, npix=M_pred.shape[0], scale = 0.04, radius = r_half, factor = factor)

                ax[4,j].add_patch(e)

                ax[4,j].annotate(
                    "",                     # text
                    xy=xy1,                 # arrow tip (end point)
                    xytext=xy0,             # text position (start point)
                    arrowprops=dict(
                        arrowstyle="-",
                        color=p_a_font['color'],                        
                    ),
                    ha='center',
                    va='center'
                )

                
            if e_sigma is not None:
                ell_string = 'e = {:.2f} ± {:.2f}'.format(e_pred, e_sigma)
            else:
                ell_string = 'e = {:.2f}'.format(e_pred)
            
            if p_sigma is not None:
                p_a_string = r'$P.A.$'+' = {:.1f} ± {:.1f} deg'.format(angle, angle_sigma)
            else:
                p_a_string = r'$P.A.$'+' = {:.1f} deg'.format(angle)
            
            t = ax[4,j].text(-5.5,-5.5, ell_string, ell_font)
            t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))   

            t = ax[4,j].text(5.5,-5.5, p_a_string, p_a_font,ha='right')
            t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))   

            if M_sigma is not None:
                mass_string = rf'$\log M/\mathrm{{M}}_\odot$ = {np.log10(np.power(10,M_pred).sum()):.1f} ± {M_sigma:.2f}'
            else:
                mass_string = rf'$\log M/\mathrm{{M}}_\odot$ = {np.log10(np.power(10,M_pred).sum()):.1f}'
        
        t = ax[4,j].text(-5.5,-4.25, mass_string, mass_font)
        t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))
        
        if r_half is not None and prediction_dis is not None: #TODO: Propagate error for half-light radius
            theta_rad = np.deg2rad((r_half/2*0.04) / 3600.)  # convert arcsec -> radians
            R_pc = d_pred*1000 * theta_rad
            
            t = ax[4,j].text(5.5,-4.25,rf'$\mathrm{{r}}_{{50\%}}$ = {R_pc:.1f} pc', mass_font, ha='right')
            t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))


        if dis_testset is not None:
            Ltot = 0.0
            #for i,f in enumerate(filters):
            #    Ltot += utils.m2L(L_test[...,i], d_test, f) #TODO: Uncertainty!
            #Ltot /= (i+1)
            Ltot += utils.m2L(B_test[...,1], d_test, 'F475W')
            
            lums_string = rf'$\log L/\mathrm{{L}}_\odot$ = {np.log10(Ltot.sum()):.1f}'

            t = ax[1,j].text(-5.5,-4.25,lums_string, mass_font)
            t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))

        if ell_testset is not None and p_a_testset is not None: #True half-light radius

            angle = (np.degrees(p_test)+180)%180
            if plot_ellipse:
                max_idx     = np.argmax(M_test)
                center_of_GC = np.unravel_index(max_idx, M_test.shape)[::-1]
                

                if radius and prediction_dis is not None:
                    r_Lhalf = 2*get_half_mass_radius(Ltot, center_of_GC) #diameter
                else:
                    r_Lhalf = None


                e, xy0, xy1 = input_ellipse(e_test, p_test, center_of_GC, npix=M_test.shape[0], scale = 0.04, radius = r_Lhalf, factor = factor)
                ax[1,j].add_patch(e)                

                ax[1,j].annotate(
                    "",                     # text
                    xy=xy1,                 # arrow tip (end point)
                    xytext=xy0,             # text position (start point)
                    arrowprops=dict(
                        arrowstyle="-",
                        color=p_a_font['color'],                        
                    ),
                    ha='center',
                    va='center'
                )


        if r_Lhalf is not None and dis_testset is not None: 
            theta_rad = np.deg2rad((r_Lhalf/2*0.04) / 3600.)  
            R_pc = d_test*1000 * theta_rad

            t = ax[1,j].text(5.5,-4.25,rf'$\mathrm{{r}}_{{l,50\%}}$ = {R_pc:.1f} pc', mass_font, ha='right')
            t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))
        

        if prediction_dis is not None:          
            Ltot = 0.0
            #for i,f in enumerate(filters):
            #    Ltot += utils.m2L(L_pred[...,i], d_pred, f) #TODO: Uncertainty!
            #Ltot /= (i+1)
            Ltot += utils.m2L(L_pred[...,1], d_pred, 'F475W')
            if B_sigma is not None:
                lums_string = rf'$\log L/\mathrm{{L}}_\odot$ = {np.log10(Ltot.sum()):.1f} ± {B_sigma:.2f}'
            else:
                lums_string = rf'$\log L/\mathrm{{L}}_\odot$ = {np.log10(Ltot.sum()):.1f}'

            t = ax[2,j].text(-5.5,-4.25,lums_string, mass_font)
            t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))

        if prediction_ell is not None and prediction_p_a is not None: #Predicted half-light radius

            angle = (np.degrees(p_pred)+180)%180
            if plot_ellipse:
                max_idx     = np.argmax(M_test) #M_pred
                center_of_GC = np.unravel_index(max_idx, M_pred.shape)[::-1]
                

                if radius and prediction_dis is not None:
                    r_Lhalf = 2*get_half_mass_radius(Ltot, center_of_GC) #diameter
                else:
                    r_Lhalf = None


                e, xy0, xy1 = input_ellipse(e_pred, p_pred, center_of_GC, npix=M_pred.shape[0], scale = 0.04, radius = r_Lhalf, factor = factor)
                ax[2,j].add_patch(e)                

                ax[2,j].annotate(
                    "",                     # text
                    xy=xy1,                 # arrow tip (end point)
                    xytext=xy0,             # text position (start point)
                    arrowprops=dict(
                        arrowstyle="-",
                        color=p_a_font['color'],                        
                    ),
                    ha='center',
                    va='center'
                )


        if r_Lhalf is not None and prediction_dis is not None: #TODO: Propagate error for half-light radius
            theta_rad = np.deg2rad((r_Lhalf/2*0.04) / 3600.)  
            R_pc = d_pred*1000 * theta_rad

            t = ax[2,j].text(5.5,-4.25,rf'$\mathrm{{r}}_{{l,50\%}}$ = {R_pc:.1f} pc', mass_font, ha='right')
            t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))


        for a in ax.ravel():
            a.set_xticks([])
            a.set_yticks([])


        xl, xr = 1,5
        ymid = -5
        xmid = 0.5 * (xl + xr)      

        ax[0,0].annotate(
            "",                      # no text here
            xy=(xr, ymid),              # end point
            xytext=(xl, ymid),          # start point
            arrowprops=dict(
                arrowstyle="-",
                color='white',
            )
        )        

        # Add centered label slightly above the line
        ax[0,0].text(
            xmid,
            ymid + 0.1,              # small vertical offset
            '4"',
            ha='center',
            va='bottom',
            color='white'
        )
        
    shared_colorbar(fig, im4, ax[3:,-1], label = r'$\log_{10}(\mathrm{M}/\mathrm{M}_{\odot})$',fontsize=label_font['size'], width = 0.015, pad = 0.01)    
    fig.subplots_adjust(wspace = 0, hspace = 0)
    #fig2.suptitle(f'Top: {filters} magnitude maps \n Middle: true cluster, distance and age \n Bottom: predicted cluster, distance and age',size = label_font['size'])
    savedpath = os.path.join(pathimage,'Mosaics','mosaic_predictions_maps_mass_cluster_{}-{}-{}-{}-rgb.pdf'.format(start_maps[0],start_maps[1],start_maps[2],start_maps[3]))
    os.makedirs(os.path.join(pathimage,'Mosaics'), exist_ok=True)
    fig.savefig(savedpath, dpi=600, bbox_inches = 'tight')
    
    return fig

def display_real_mosaic_prediction(
        pathimage,
        L_testset,
        Names,
        prediction_M,
        prediction_B,
        prediction_age, 
        prediction_dis, 
        prediction_ell,
        prediction_p_a,
        uncertainty_M   = None,
        uncertainty_B   = None,
        uncertainty_age = None, 
        uncertainty_dis = None, 
        uncertainty_ell = None,
        uncertainty_p_a = None,
        seed            = 0,
        vminL           =-6,
        vmaxL           =-3,
        vminM           =-1.5,
        vmaxM           =0.75,
        filters         = 'F814W',
        plot_ellipse    = True,
        start_maps      = [120,  87,  50, 174],
        **kwargs):
    '''Displays a mosaic of 4 maps next to each other, the first row being the flux mass (part of input for pi-DOC), the second row is the true mass map and the third row the predicted mass map. True and predicted age/distance are plotted as labels.
    pathimage: location of the saved figure with the name of "mosaic_predictions_maps.png"
    L_testset: input flux maps
    M_testset: true mass maps of the input luminosity maps
    distanceage_testset: true distances and age of the input luminosity maps
    prediction_M: mass maps predicted by pi-DOC
    prediction_distance_age: ange and distances predicted by pi-DOC
    '''
    title_font      = kwargs.get('title_font', {'size':'15','color':'white'})
    distance_font   = kwargs.get('distance_font',{'size':'12','color':'yellow'})
    age_font        = kwargs.get('age_font',{'size':'12','color':'red'})
    ell_font        = kwargs.get('ell_font',{'size':'12','color':'gold'})
    p_a_font        = kwargs.get('p_a_font',{'size':'12','color':'chartreuse'})
    mass_font       = kwargs.get('mass_font',{'size':'12','color':'white'})
    map_label_font  = kwargs.get('map_label_font',{'size':'15','color':'white'})
    
    label_font      = kwargs.get('label_font',{'size':'15', 'color':'black'})

    if seed:
        np.random.seed(seed)

    radius          = kwargs.get('radius', False)
    mass_profile    = kwargs.get('mass_profile', False)
    do_cum_mass     = kwargs.get('do_cum_mass', True)
    factor          = kwargs.get('factor', 1.0)
    OOD             = kwargs.get('OOD', None)    


    #select randomly 4 maps for which you will plot the predictions
    n = 4
    maps_tot=np.shape(L_testset)[0]
    if start_maps is None:
        start_maps = np.random.choice(range(0, maps_tot), n)
        
    print('Mosaic indices:', start_maps)
    fig, ax     =  plt.subplots(nrows = 2, ncols = n,sharex = 'col', sharey = 'row', figsize = (4*n, 8))
    fig1,ax1    =  plt.subplots(nrows = 3, ncols = n,sharex = 'col', sharey = 'row', figsize = (4*n, 12))
    fig2,ax2    =  plt.subplots(nrows = 2, ncols = n,sharex = 'col', sharey = 'row', figsize = (4*n, 8))

    if mass_profile:
        fig3,ax3 = plt.subplots(nrows = 3, ncols = 1, sharex = True, figsize = (4,10))
        ax3[-1].set_xlabel('r [arcsec]')
        if do_cum_mass:
            ax3[0].set_ylabel('log cumulative mass')
            ax3[1].set_ylabel('log cumulative luminosity')
            ax3[2].set_ylabel('M/L')
        else:
            ax3[0].set_ylabel(r'Mass [$\mathrm{M}_\odot$]')
            ax3[1].set_ylabel(r'Luminosity [$\mathrm{L}_\odot$]')
            ax3[2].set_ylabel('M/L')

    map_label = ['a','b','c','d']
    
    for j in range(n):

        L_test = L_testset[start_maps[j]]
        N_test = Names[start_maps[j]] 
        M_pred = prediction_M[start_maps[j]]
        B_pred = prediction_B[start_maps[j]]
        a_pred = prediction_age[start_maps[j]]
        d_pred = prediction_dis[start_maps[j]]
        e_pred = prediction_ell[start_maps[j]]
        p_pred = prediction_p_a[start_maps[j]]

        M_sigma = uncertainty_M[start_maps[j]] if uncertainty_M is not None else None
        B_sigma = uncertainty_B[start_maps[j]] if uncertainty_B is not None else None
        a_sigma = uncertainty_age[start_maps[j]] if uncertainty_age is not None else None
        d_sigma = uncertainty_dis[start_maps[j]] if  uncertainty_dis is not None else None
        e_sigma = uncertainty_ell[start_maps[j]] if  uncertainty_ell is not None else None
        p_sigma = uncertainty_p_a[start_maps[j]] if  uncertainty_p_a is not None else None

        #plot the 4 selected luminosity maps
        im1a = ax[0,j].imshow(L_test,extent = [-6,6,-6,6],cmap = 'bone_r',vmin = vminL,vmax = vmaxL, origin = 'lower')
        im1b = ax1[0,j].imshow(L_test,extent = [-6,6,-6,6],cmap = 'bone_r',vmin = vminL,vmax = vmaxL, origin = 'lower')
        im1c = ax2[0,j].imshow(L_test,extent = [-6,6,-6,6],cmap = 'bone_r',vmin = vminL,vmax = vmaxL, origin = 'lower')

        ax[0,0].text(-5,5,'Input mag',title_font, ha='left')
        ax1[0,0].text(-5,5,'Input mag',title_font, ha='left')
        ax2[0,0].text(-5,5,'Input mag',title_font, ha='left')
        
        ax[0,j].text(5,5,N_test,title_font, ha='right')
        ax1[0,j].text(5,5,N_test,title_font, ha='right')
        ax2[0,j].text(5,5,N_test,title_font, ha='right')

        if OOD is not None:
            if isinstance(OOD, list):
                ooder = OOD[j]
            else:
                ooder = OOD[start_maps[j]]
            if ooder:
                if isinstance(ooder, bool):
                    ax[1,j].text(5,5,'OOD',title_font, ha='right')
                    ax1[1,j].text(5,5,'OOD',title_font, ha='right')                
                    ax1[2,j].text(5,5,'OOD',title_font, ha='right')                
                    ax2[1,j].text(5,5,'OOD',title_font, ha='right')                                               
                else:                    
                    ax[1,j].text(5,5,r'$D_M=$'+f'{ooder:.2f}',title_font, ha='right')
                    ax1[1,j].text(5,5,r'$D_M=$'+f'{ooder:.2f}',title_font, ha='right')
                    ax2[1,j].text(5,5,r'$D_M=$'+f'{ooder:.2f}',title_font, ha='right')
                            
        ax[0,j].text(-5,-5.5,'({})'.format(map_label[j]),map_label_font)
        ax1[0,j].text(-5,-5.5,'({})'.format(map_label[j]),map_label_font)               
        ax2[0,j].text(-5,-5.5,'({})'.format(map_label[j]),map_label_font)               
    
        #plot the 4 corresponding predicted mass maps from pi-DOC + labels with their predicted distance and age values
        im3a = ax[1,j].imshow(M_pred,extent = [-6,6,-6,6],cmap = 'gist_heat',vmin = vminM,vmax = vmaxM, origin = 'lower')
        ax[1,0].text(-5,5,'Predicted mass',title_font, ha='left')
        
        im3b = ax1[2,j].imshow(M_pred,extent = [-6,6,-6,6],cmap = 'gist_heat',vmin = vminM,vmax = vmaxM, origin = 'lower')
        ax1[2,0].text(-5,5,'Predicted mass',title_font, ha='left')
        
        if prediction_dis is not None:
            
            if d_sigma is not None:
                dis_string = 'D = {:.1f} ± {:.1f} kpc'.format(d_pred, d_sigma)
            else:
                dis_string = 'D = {:.1f} kpc'.format(d_pred)

            t = ax[1,j].text(-5.5,-5.5,dis_string,distance_font)
            t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))

            t = ax1[1,j].text(-5.5,-5.5,dis_string,distance_font)
            t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))
        
        if prediction_age is not None:
            
            if a_sigma is not None:
                age_string = 'A = {:.1f} ± {:.1f} Gyr'.format(a_pred, a_sigma)
            else:
                age_string = 'A = {:.1f} Gyr'.format(a_pred)
            
            t = ax[1,j].text(5.5,-5.5,age_string,age_font,ha='right')
            t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))        

            t = ax1[1,j].text(5.5,-5.5,age_string,age_font,ha='right')
            t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))        

        if prediction_ell is not None and prediction_p_a is not None:            
            
            angle = np.degrees(p_pred)
            angle_sigma = np.degrees(p_sigma) if p_sigma is not None else None
            
            if plot_ellipse:
                max_idx     = np.argmax(M_pred)
                center_of_GC = np.unravel_index(max_idx, M_pred.shape)[::-1]
                                
                if mass_profile:
                    r_half, r_flat, M_flat, M_cums = utils.get_mass_profile(np.power(10,M_pred), center_of_GC)
                    if do_cum_mass:
                        mass_r = np.log10(M_cums)
                        M_half = np.log10(M_cums[-1]*0.5)                        
                    else:
                        mass_r = M_flat
                        M_half = M_flat.sum()*0.5

                    line, = ax3[0].plot(r_flat*0.04, mass_r, label = N_test)
                    ax3[0].axvline(r_half*0.04, 0, 1, alpha = 0.6, linestyle = ':', c = line.get_color())
                    if do_cum_mass:
                        ax3[0].axhline(M_half, 0, 1, alpha = 0.6, linestyle = ':', c = line.get_color())
                    r_half *= 2
                    #ax[j].annotate(N_test, xy = (0.05, 0.95), xycoords = 'axes fraction', ha='left')
                elif radius:
                    r_half = 2 * get_half_mass_radius(np.power(10,M_pred), center_of_GC)
                    
                else:
                    r_half = None
                
                e, xy0, xy1 = input_ellipse(e_pred, p_pred, center_of_GC, npix=M_pred.shape[0], scale = 0.04, radius = r_half, factor = factor)

                ax[1,j].add_patch(e)

                ax[1,j].annotate(
                    "",                 # text
                    xy=xy1,                # arrow tip (end point)
                    xytext=xy0,            # text position (start point)
                    arrowprops=dict(
                        arrowstyle="-",
                        color=p_a_font['color'],                        
                    ),
                    ha='center',
                    va='center'
                )

                e, xy0, xy1 = input_ellipse(e_pred, p_pred, center_of_GC, npix=M_pred.shape[0], scale = 0.04, radius = r_half, factor = factor)
                ax1[2,j].add_patch(e)

                ax1[2,j].annotate(
                    "",                 # text
                    xy=xy1,                # arrow tip (end point)
                    xytext=xy0,            # text position (start point)
                    arrowprops=dict(
                        arrowstyle="-",
                        color=p_a_font['color'],                        
                    ),
                    ha='center',
                    va='center'
                )


            if e_sigma is not None:
                ell_string = 'e = {:.2f} ± {:.2f}'.format(e_pred, e_sigma)
            else:
                ell_string = 'e = {:.2f}'.format(e_pred)
            
            if p_sigma is not None:
                p_a_string = r'$\theta$'+' = {:.1f} ± {:.1f} deg'.format(angle+90, angle_sigma)
            else:
                p_a_string = r'$\theta$'+' = {:.1f} deg'.format(angle+90)
            
            t = ax[1,j].text(-5.5,-4.25, ell_string, ell_font)
            t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))   
            t = ax[1,j].text(5.5,-4.25, p_a_string, p_a_font,ha='right')
            t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))   
            
            t = ax1[2,j].text(-5.5,-5.5, ell_string, ell_font)
            t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))   
            t = ax1[2,j].text(5.5,-5.5, p_a_string, p_a_font,ha='right')
            t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))   


            if M_sigma is not None:
                mass_string = rf'$\mathrm{{log}}M/\mathrm{{M}}_\odot$ = {np.log10(np.power(10,M_pred).sum()):.1f} ± {M_sigma:.2f}'
            else:
                mass_string = rf'$\mathrm{{log}}M/\mathrm{{M}}_\odot$ = {np.log10(np.power(10,M_pred).sum()):.1f}'

        t = ax[1,j].text(-5.5,-3, mass_string, mass_font)
        t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))
        
        t = ax1[2,j].text(-5.5,-4.25, mass_string, mass_font)
        t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))
        
        if r_half is not None and prediction_dis is not None: #TODO: Propagate error for half-light radius
            theta_rad = np.deg2rad((r_half/2*0.04) / 3600.)  # convert arcsec -> radians
            R_pc = d_pred*1000 * theta_rad
            t = ax[1,j].text(5.5,-3,rf'$\mathrm{{r}}_{{50\%}}$ = {R_pc:.1f} pc', mass_font, ha='right')
            t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))
            
            t = ax1[2,j].text(5.5,-4.25,rf'$\mathrm{{r}}_{{50\%}}$ = {R_pc:.1f} pc', mass_font, ha='right')
            t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))


        im2b = ax1[1,j].imshow(B_pred,extent = [-6,6,-6,6],cmap = 'bone_r',vmin = vminL,vmax = vmaxL, origin = 'lower')
        im3c = ax2[1,j].imshow(B_pred,extent = [-6,6,-6,6],cmap = 'bone_r',vmin = vminL,vmax = vmaxL, origin = 'lower')
        ax2[1,0].text(-5,5,'Predicted Cluster',title_font, ha='left')
        ax1[1,0].text(-5,5,'Predicted Cluster',title_font, ha='left')

        if prediction_dis is not None:
            t = ax2[1,j].text(-5.5,-5.5,'D = {:.1f} kpc'.format(d_pred),distance_font)
            t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))
        if prediction_age is not None:
            t = ax2[1,j].text(5.5,-5.5,'A = {:.1f} Gyr'.format(a_pred),age_font, ha='right')
            t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))
        
        if prediction_dis is not None:            
            Ltot = utils.m2L(B_pred, d_pred, filters) #TODO: Uncertainty!
            if B_sigma is not None:
                lums_string = rf'$\mathrm{{log}}L/\mathrm{{L}}_\odot$ = {np.log10(Ltot.sum()):.1f} ± {B_sigma:.2f}'
            else:
                lums_string = rf'$\mathrm{{log}}L/\mathrm{{L}}_\odot$ = {np.log10(Ltot.sum()):.1f}'

            t = ax2[1,j].text(-5.5,-3.,lums_string, mass_font)
            t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))

            t = ax1[1,j].text(-5.5,-4.25,lums_string, mass_font)
            t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))

        if prediction_ell is not None and prediction_p_a is not None:              

            angle = np.degrees(p_pred)
            if plot_ellipse:
                max_idx     = np.argmax(M_pred)
                center_of_GC = np.unravel_index(max_idx, M_pred.shape)[::-1]
                

                if mass_profile and prediction_dis is not None:
                    r_Lhalf, r_Lflat, L_flat, L_cums = utils.get_mass_profile(Ltot, center_of_GC)
                    if do_cum_mass:
                        mass_L = np.log10(L_cums)
                        L_half = np.log10(L_cums[-1]*0.5)                        
                    else:
                        mass_L = L_flat
                        L_half = L_flat.sum()*0.5

                    ax3[1].plot(r_Lflat*0.04, mass_L, c = line.get_color())
                    ax3[1].axvline(r_Lhalf*0.04, 0, 1, alpha = 0.6, linestyle = ':', c = line.get_color())
                    if do_cum_mass:
                        ax3[1].axhline(L_half, 0, 1, alpha = 0.6, linestyle = ':', c = line.get_color())
                    r_Lhalf *= 2
                    

                    ax3[2].plot(r_flat*0.04, M_cums/L_cums, c = line.get_color())

                e, xy0, xy1 = input_ellipse(e_pred, p_pred, center_of_GC, npix=M_pred.shape[0], scale = 0.04, radius = r_Lhalf, factor = factor)

                ax2[1,j].add_patch(e)                

                ax2[1,j].annotate(
                    "",                 # text
                    xy=xy1,                # arrow tip (end point)
                    xytext=xy0,            # text position (start point)
                    arrowprops=dict(
                        arrowstyle="-",
                        color=p_a_font['color'],                        
                    ),
                    ha='center',
                    va='center'
                )

                e, xy0, xy1 = input_ellipse(e_pred, p_pred, center_of_GC, npix=M_pred.shape[0], scale = 0.04, radius = r_Lhalf, factor = factor)
                ax1[1,j].add_patch(e)                

                ax1[1,j].annotate(
                    "",                 # text
                    xy=xy1,                # arrow tip (end point)
                    xytext=xy0,            # text position (start point)
                    arrowprops=dict(
                        arrowstyle="-",
                        color=p_a_font['color'],                        
                    ),
                    ha='center',
                    va='center'
                )

            t = ax2[1,j].text(-5.5,-4.25,'e = {:.2f}'.format(e_pred), ell_font)
            t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))   
            t = ax2[1,j].text(5.5,-4.25,r'$\theta$'+' = {:.1f} deg'.format(angle+90), p_a_font,ha='right', )
            t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))   

        if r_Lhalf is not None and prediction_dis is not None: #TODO: Propagate error for half-light radius
            theta_rad = np.deg2rad((r_Lhalf/2*0.04) / 3600.)  # convert arcsec -> radians
            R_pc = d_pred*1000 * theta_rad
            t = ax2[1,j].text(5.5,-3,rf'$\mathrm{{r}}_{{50\%}}$ = {R_pc:.1f} pc', mass_font, ha='right')
            t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))

            t = ax1[1,j].text(5.5,-4.25,rf'$\mathrm{{r}}_{{50\%}}$ = {R_pc:.1f} pc', mass_font, ha='right')
            t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))


        for a in ax.ravel():
            a.set_xticks([])
            a.set_yticks([])
        for a in ax1.ravel():
            a.set_xticks([])
            a.set_yticks([])
        for a in ax2.ravel():
            a.set_xticks([])
            a.set_yticks([])

        
        xl, xr = 1,5
        ymid = -5
        xmid = 0.5 * (xl + xr)      

        ax[0,0].annotate(
            "",                      # no text here
            xy=(xr, ymid),              # end point
            xytext=(xl, ymid),          # start point
            arrowprops=dict(
                arrowstyle="-",
                color='white',
            )
        )        
        ax1[0,0].annotate(
            "",                      # no text here
            xy=(xr, ymid),              # end point
            xytext=(xl, ymid),          # start point
            arrowprops=dict(
                arrowstyle="-",
                color='white',
            )
        )        
        ax2[0,0].annotate(
            "",                      # no text here
            xy=(xr, ymid),              # end point
            xytext=(xl, ymid),          # start point
            arrowprops=dict(
                arrowstyle="-",
                color='white',
            )
        )        

        # Add centered label slightly above the line
        ax[0,0].text(
            xmid,
            ymid + 0.1,              # small vertical offset
            '4"',
            ha='center',
            va='bottom',
            color='white'
        )
        ax1[0,0].text(
            xmid,
            ymid + 0.1,              # small vertical offset
            '4"',
            ha='center',
            va='bottom',
            color='white'
        )
        ax2[0,0].text(
            xmid,
            ymid + 0.1,              # small vertical offset
            '4"',
            ha='center',
            va='bottom',
            color='white'
        )

    if mass_profile:        
        ax3[0].grid(zorder=0, alpha = 0.1)
        ax3[1].grid(zorder=0, alpha = 0.1)
        ax3[2].grid(zorder=0, alpha = 0.1)
        ax3[0].legend()
        fig3.subplots_adjust(hspace = 0.0)

    cbar = colorbar(im1a,f'mag {filters}',fontsize=label_font['size'])
    cbar.ax.invert_yaxis()
    colorbar(im3a,r'$log_{10}(\mathrm{M}/\mathrm{M}_{\odot})$',fontsize=label_font['size'])    
    fig.subplots_adjust(wspace = 0, hspace = 0)
    #fig.suptitle(f'Top: {filters} flux maps \n Middle: true mass maps, distance and age \n Bottom: predicted mass maps, distance and age',size = label_font['size'])
    
    cbar = colorbar(im1b,f'mag {filters}', fontsize=label_font['size'])    
    cbar.ax.invert_yaxis()
    cbar = colorbar(im2b,f'mag {filters}', fontsize=label_font['size'])        
    cbar.ax.invert_yaxis()
    colorbar(im3b,r'$log_{10}(\mathrm{M}/\mathrm{M}_{\odot})$',fontsize=label_font['size'])    
    
    fig1.subplots_adjust(wspace = 0, hspace = 0)
    
    cbar = colorbar(im1c,f'mag {filters}', fontsize=label_font['size'])    
    cbar = colorbar(im3c,f'mag {filters}', fontsize=label_font['size'])
    cbar.ax.invert_yaxis()
    fig2.subplots_adjust(wspace = 0, hspace = 0)
    #fig2.suptitle(f'Top: {filters} magnitude maps \n Middle: true cluster, distance and age \n Bottom: predicted cluster, distance and age',size = label_font['size'])

    #North East

    North = 5,-3.5        
    ax[0,-1].annotate(
        "",                                     # no text here
        xy=North,                               # end point
        xytext=(North[0], North[1]-1.5),        # start point
        arrowprops=dict(
            arrowstyle="-",
            color='white',
        )
    )        

    # Add centered label slightly above the line
    ax[0,-1].text(
        North[0],
        North[-1] + 0.2,              # small vertical offset
        'N',
        ha='center',
        va='center',
        color='white'
    )
    
    East = North[0]-1.5,North[1]-1.5
    ax[0,-1].annotate(
        "",                      # no text here
        xy=East,              # end point
        xytext=(North[0], North[1]-1.5),          # start point
        arrowprops=dict(
            arrowstyle="-",
            color='white',
        )
    )        

    # Add centered label slightly above the line
    ax[0,-1].text(
        East[0]-0.2,
        East[1],              # small vertical offset
        'E',
        ha='center',
        va='center',
        color='white'
    )
    

    
    return fig, fig1, fig2, fig3 if mass_profile else None


def display_real_mosaic_prediction_rgb(
        pathimage,
        L_testset,
        Names,
        prediction_M,
        prediction_B,
        prediction_age, 
        prediction_dis, 
        prediction_ell,
        prediction_p_a,
        uncertainty_M   = None,
        uncertainty_B   = None,
        uncertainty_age = None, 
        uncertainty_dis = None, 
        uncertainty_ell = None,
        uncertainty_p_a = None,
        seed            = 0,
        vminM           =-1.5,
        vmaxM           =0.75,        
        plot_ellipse    = True,
        start_maps      = [120,  87,  50, 174],
        **kwargs):
    '''Displays a mosaic of 4 maps next to each other, the first row being the flux mass (part of input for pi-DOC), the second row is the true mass map and the third row the predicted mass map. True and predicted age/distance are plotted as labels.
    pathimage: location of the saved figure with the name of "mosaic_predictions_maps.png"
    L_testset: input flux maps
    M_testset: true mass maps of the input luminosity maps
    distanceage_testset: true distances and age of the input luminosity maps
    prediction_M: mass maps predicted by pi-DOC
    prediction_distance_age: ange and distances predicted by pi-DOC
    '''
    title_font      = kwargs.get('title_font', {'size':'15','color':'white'})
    distance_font   = kwargs.get('distance_font',{'size':'12','color':'yellow'})
    age_font        = kwargs.get('age_font',{'size':'12','color':'red'})
    ell_font        = kwargs.get('ell_font',{'size':'12','color':'gold'})
    p_a_font        = kwargs.get('p_a_font',{'size':'12','color':'chartreuse'})
    mass_font       = kwargs.get('mass_font',{'size':'12','color':'white'})
    map_label_font  = kwargs.get('map_label_font',{'size':'15','color':'white'})
    
    label_font      = kwargs.get('label_font',{'size':'15', 'color':'black'})

    if seed:
        np.random.seed(seed)

    radius          = kwargs.get('radius', False)        
    factor          = kwargs.get('factor', 1.0)
    OOD             = kwargs.get('OOD', None)  
    extent          = kwargs.get('extent', [-6,6,-6,6])
    filters         = kwargs.get('filters', ('F336W', 'F475W', 'F814W'))

    rgb_scaler       = kwargs.get('rgb_scaler', None)  
    rgb_scaler2      = kwargs.get('rgb_scaler2', None)  

    #select randomly 4 maps for which you will plot the predictions
    n = 4
    maps_tot=np.shape(L_testset)[0]
    if start_maps is None:
        start_maps = np.random.choice(range(0, maps_tot), n)
    
    assert L_testset.shape[-1] == 3

    scaler  = fit_rgb_scaler(-L_testset[start_maps], 30, 99, 2, 1.1) if rgb_scaler is None else rgb_scaler
    scaler2 = fit_rgb_scaler(-prediction_B[start_maps], 50, 99.9, 2, 1.1) if rgb_scaler2 is None else rgb_scaler2

    print('Mosaic indices:', start_maps)
    fig,ax    =  plt.subplots(nrows = 3, ncols = n,sharex = 'col', sharey = 'row', figsize = (4*n, 12))    

    map_label = ['a','b','c','d']
    
    for j in range(n):

        L_test = L_testset[start_maps[j]]
        L_test = apply_rgb_scaler(-L_test, scaler) if rgb_scaler is None else apply_rgb_scaler(L_test, scaler)

        N_test = Names[start_maps[j]] 
        M_pred = prediction_M[start_maps[j]]

        L_pred = prediction_B[start_maps[j]] if rgb_scaler2 is None else -2.5*np.log10(prediction_B[start_maps[j]])
        B_pred = prediction_B[start_maps[j]]
        B_pred = apply_rgb_scaler(-B_pred, scaler2) if rgb_scaler2 is None else apply_rgb_scaler(B_pred, scaler2)
        
        a_pred = prediction_age[start_maps[j]]
        d_pred = prediction_dis[start_maps[j]]
        e_pred = prediction_ell[start_maps[j]]
        p_pred = prediction_p_a[start_maps[j]]

        M_sigma = uncertainty_M[start_maps[j]] if uncertainty_M is not None else None
        B_sigma = uncertainty_B[start_maps[j]] if uncertainty_B is not None else None
        a_sigma = uncertainty_age[start_maps[j]] if uncertainty_age is not None else None
        d_sigma = uncertainty_dis[start_maps[j]] if  uncertainty_dis is not None else None
        e_sigma = uncertainty_ell[start_maps[j]] if  uncertainty_ell is not None else None
        p_sigma = uncertainty_p_a[start_maps[j]] if  uncertainty_p_a is not None else None


        #plot the 4 selected luminosity maps        
        im1a = ax[0,j].imshow(L_test,extent = [-6,6,-6,6], origin = 'lower',rasterized = True)

        ax[0,0].text(-5,5,'Input observation',title_font, ha='left')
                        
        ax[0,j].text(5,5,N_test,title_font, ha='right')                
        
        if OOD is not None:
            if isinstance(OOD, list):
                ooder = OOD[j]
            else:
                ooder = OOD[start_maps[j]]
            if ooder:
                if isinstance(ooder, bool):
                    ax[1,j].text(5,5,'OOD',title_font, ha='right')
                    ax[2,j].text(5,5,'OOD',title_font, ha='right')                                                
                else:
                    #percentile = 100 * np.mean(myGCs['Mahalanobis'] <= OOD[start_maps[j]])
                    ax[1,j].text(5,5,r'$D_M=$'+f'{ooder:.2f}',title_font, ha='right')
                    #ax[2,j].text(5,5,f'{percentile:.0f}th percentile',title_font, ha='right')                                                
                
        ax[0,j].text(-5,-5.5,'({})'.format(map_label[j]),map_label_font)
                            
        #plot the 4 corresponding predicted mass maps from pi-DOC + labels with their predicted distance and age values
        im3a = ax[2,j].imshow(M_pred,extent=extent,cmap = 'gist_heat',vmin = vminM,vmax = vmaxM, origin = 'lower',rasterized = True)
        ax[2,0].text(-5,5,'Predicted mass map',title_font, ha='left')
        
        if prediction_dis is not None:
            
            if d_sigma is not None:
                dis_string = 'D = {:.1f} ± {:.1f} kpc'.format(d_pred, d_sigma)
            else:
                dis_string = 'D = {:.1f} kpc'.format(d_pred)

            t = ax[1,j].text(-5.5,-5.5,dis_string,distance_font)
            t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))                        
        
        if prediction_age is not None:
            
            if a_sigma is not None:
                age_string = 'A = {:.1f} ± {:.1f} Gyr'.format(a_pred, a_sigma)
            else:
                age_string = 'A = {:.1f} Gyr'.format(a_pred)
            
            t = ax[1,j].text(5.5,-5.5,age_string,age_font,ha='right')
            t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))            

        if prediction_ell is not None and prediction_p_a is not None:            
                                                                        
            if plot_ellipse:
                max_idx     = np.argmax(M_pred)
                center_of_GC = (150, 150) #np.unravel_index(max_idx, M_pred.shape)[::-1]
                                
                if radius:
                    r_half = 2*get_half_mass_radius(np.power(10,M_pred), center_of_GC) #diameter
                else:
                    r_half = None
                
                e, xy0, xy1 = input_ellipse(e_pred, np.deg2rad(p_pred), center_of_GC, npix=M_pred.shape[0], scale = 0.04, radius = r_half, factor = factor)

                ax[2,j].add_patch(e)

                ax[2,j].annotate(
                    "",                     # text
                    xy=xy1,                 # arrow tip (end point)
                    xytext=xy0,             # text position (start point)
                    arrowprops=dict(
                        arrowstyle="-",
                        color=p_a_font['color'],                        
                    ),
                    ha='center',
                    va='center',
                    zorder = 1
                )

                
            if e_sigma is not None:
                ell_string = 'e = {:.2f} ± {:.2f}'.format(e_pred, e_sigma)
            else:
                ell_string = 'e = {:.2f}'.format(e_pred)
            
            if p_sigma is not None:
                p_a_string = r'$\theta$'+' = {:.1f} ± {:.1f} deg'.format(p_pred, p_sigma)
            else:
                p_a_string = r'$\theta$'+' = {:.1f} deg'.format(p_pred)
            
            t = ax[2,j].text(-5.5,-5.5, ell_string, ell_font)
            t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))   
            t = ax[2,j].text(5.5,-5.5, p_a_string, p_a_font,ha='right')
            t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))   

            if M_sigma is not None:
                mass_string = rf'$\mathrm{{log}}M/\mathrm{{M}}_\odot$ = {np.log10(np.power(10,M_pred).sum()):.1f} ± {M_sigma:.2f}'
            else:
                mass_string = rf'$\mathrm{{log}}M/\mathrm{{M}}_\odot$ = {np.log10(np.power(10,M_pred).sum()):.1f}'
        
        t = ax[2,j].text(-5.5,-4.25, mass_string, mass_font)
        t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))
        
        if r_half is not None and prediction_dis is not None: #TODO: Propagate error for half-light radius
            theta_rad = np.deg2rad((r_half/2*0.04) / 3600.)  # convert arcsec -> radians
            R_pc = d_pred*1000 * theta_rad
            
            t = ax[2,j].text(5.5,-4.25,rf'$\mathrm{{r}}_{{50\%}}$ = {R_pc:.1f} pc', mass_font, ha='right')
            t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))


        im2a = ax[1,j].imshow(B_pred, extent = extent, origin = 'lower',rasterized = True)
                
        ax[1,0].text(-5,5,'Predicted GC',title_font, ha='left')
        
        if prediction_dis is not None:          
            Ltot = 0.0
            for i,f in enumerate(filters):
                Ltot += utils.m2L(L_pred[...,i], d_pred, f) #TODO: Uncertainty!
            Ltot /= (i+1)
            if B_sigma is not None:
                lums_string = rf'$\mathrm{{log}}L/\mathrm{{L}}_\odot$ = {np.log10(Ltot.sum()):.1f} ± {B_sigma:.2f}'
            else:
                lums_string = rf'$\mathrm{{log}}L/\mathrm{{L}}_\odot$ = {np.log10(Ltot.sum()):.1f}'

            t = ax[1,j].text(-5.5,-4.25,lums_string, mass_font)
            t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))

        if prediction_ell is not None and prediction_p_a is not None:              
            
            if plot_ellipse:
                max_idx     = np.argmax(M_pred)
                center_of_GC = (150, 150) #np.unravel_index(max_idx, M_pred.shape)[::-1]
                

                if radius and prediction_dis is not None:
                    r_Lhalf = 2*get_half_mass_radius(Ltot, center_of_GC) #diameter
                else:
                    r_Lhalf = None

                e, xy0, xy1 = input_ellipse(e_pred, np.deg2rad(p_pred), center_of_GC, npix=M_pred.shape[0], scale = 0.04, radius = r_Lhalf, factor = factor)
                ax[1,j].add_patch(e)                

                ax[1,j].annotate(
                    "",                     # text
                    xy=xy1,                 # arrow tip (end point)
                    xytext=xy0,             # text position (start point)
                    arrowprops=dict(
                        arrowstyle="-",
                        color=p_a_font['color'],                        
                    ),
                    ha='center',
                    va='center', zorder = 1
                )


        if r_Lhalf is not None and prediction_dis is not None: #TODO: Propagate error for half-light radius
            theta_rad = np.deg2rad((r_Lhalf/2*0.04) / 3600.)  
            R_pc = d_pred*1000 * theta_rad

            t = ax[1,j].text(5.5,-4.25,rf'$\mathrm{{r}}_{{l,50\%}}$ = {R_pc:.1f} pc', mass_font, ha='right')
            t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))


        for a in ax.ravel():
            a.set_xticks([])
            a.set_yticks([])


        xl, xr = 1,5
        ymid = -5
        xmid = 0.5 * (xl + xr)      

        ax[0,0].annotate(
            "",                      # no text here
            xy=(xr, ymid),              # end point
            xytext=(xl, ymid),          # start point
            arrowprops=dict(
                arrowstyle="-",
                color='white',
            )
        )        

        # Add centered label slightly above the line
        ax[0,0].text(
            xmid,
            ymid + 0.1,              # small vertical offset
            '4"',
            ha='center',
            va='bottom',
            color='white'
        )
        
        #North East

        North = 5,-3.5        
        ax[0,-1].annotate(
            "",                                     # no text here
            xy=North,                               # end point
            xytext=(North[0], North[1]-1.5),        # start point
            arrowprops=dict(
                arrowstyle="-",
                color='white',
            )
        )        

        # Add centered label slightly above the line
        ax[0,-1].text(
            North[0],
            North[-1] + 0.2,              # small vertical offset
            'N',
            ha='center',
            va='center',
            color='white'
        )
        
        East = North[0]-1.5,North[1]-1.5
        ax[0,-1].annotate(
            "",                      # no text here
            xy=East,              # end point
            xytext=(North[0], North[1]-1.5),          # start point
            arrowprops=dict(
                arrowstyle="-",
                color='white',
            )
        )        

        # Add centered label slightly above the line
        ax[0,-1].text(
            East[0]-0.2,
            East[1],              # small vertical offset
            'E',
            ha='center',
            va='center',
            color='white'
        )
        
    colorbar(im3a,r'$\log_{10}(\mathrm{M}/\mathrm{M}_{\odot})$',fontsize=label_font['size'])    
    fig.subplots_adjust(wspace = 0, hspace = 0)
    
    return fig

def analyse_histogram(pathimage, H, xedges, yedges, cmap='viridis', prop = ''):
    """
    Analyze a precomputed 2D histogram and plot predicted vs true values.
    
    Parameters
    ----------
    H : np.ndarray
        2D histogram (shape: n_xbins x n_ybins)
    xedges : np.ndarray
        Bin edges along x-axis (truth)
    yedges : np.ndarray
        Bin edges along y-axis (prediction)
    cmap : str
        Colormap for 2D histogram
    """


    if 'mass' in prop.lower():
        unit = 'Msun'        
        fn  = lambda x: 10**x
    elif prop.lower() == 'flux' or prop.upper() in ['F336W', 'F475W', 'F814W']:
        unit = 'mags'
        fn  = lambda x: x
    elif 'lum' in prop.lower() or prop.upper() in ['LF336W', 'LF475W', 'LF814W']:
        unit = 'Lsun'        
        fn  = lambda x: 10**x
    elif 'col' in prop.lower():
        unit = 'mags'        
        fn  = lambda x: x
    elif prop.lower() == 'age':
        unit = 'Gyr'     
        fn  = lambda x: x   
    elif prop.lower() == 'dis':
        unit = 'kpc'     
        fn  = lambda x: x   
    elif prop.lower() == 'ell':
        unit = ''     
        fn  = lambda x: x   
    elif prop.lower() == 'p_a':
        unit = 'deg'
        fn  = lambda x: x
    else:
        print('Unkown prop: ', prop.lower(), ' assuming linear scale')
        unit = 'N/A'
        fn  = lambda x: x

    # Bin centers
    xcenter = 0.5 * (xedges[:-1] + xedges[1:])
    ycenter = 0.5 * (yedges[:-1] + yedges[1:])
    
    # Compute weighted statistics along x-bins (rows) and y-bins (columns)
    meanrx, stdrx, percenterrorx = np.zeros(len(xcenter)), np.zeros(len(xcenter)), np.zeros(len(xcenter))
    meanry, stdry, percenterrory = np.zeros(len(ycenter)), np.zeros(len(ycenter)), np.zeros(len(ycenter))
    
    # X-bins: mean prediction for each truth bin
    for i, xc in enumerate(xcenter):
        counts = H[i, :]
        if counts.sum() == 0:
            meanrx[i] = stdrx[i] = percenterrorx[i] = np.nan
            continue
        meanrx[i] = np.average(ycenter - xc, weights=counts)
        stdrx[i] = np.sqrt(np.average((ycenter - xc - meanrx[i])**2, weights=counts))
        abserr = np.abs(fn(ycenter) - fn(xc))/fn(ycenter)
        percenterrorx[i] = np.average(100*abserr, weights=counts)
    
    # Y-bins: mean truth for each prediction bin
    for j, yc in enumerate(ycenter):
        counts = H[:, j]
        if counts.sum() == 0:
            meanry[j] = stdry[j] = percenterrory[j] = np.nan
            continue
        meanry[j] = np.average(xcenter - yc, weights=counts)
        stdry[j] = np.sqrt(np.average((xcenter - yc - meanry[j])**2, weights=counts))
        abserr = np.abs(fn(xcenter) - fn(yc))/fn(xcenter)        
        percenterrory[j] = np.average(100*abserr, weights=counts)
    
    # Overall statistics
    meanerrory_all = float("{:.2f}".format(np.nanmean(percenterrory)))
    minerrory_all  = float("{:.2f}".format(np.nanmin(percenterrory)))
    maxerrory_all  = float("{:.2f}".format(np.nanmax(percenterrory)))
    
    minmin_all = float("{:.2f}".format(np.nanmin(percenterrorx)))
    minmax_all = float("{:.2f}".format(np.nanmax(percenterrorx)))
    maxmin_all = minmin_all   # optional: adjust if you want different metrics
    maxmax_all = minmax_all   # optional: adjust if you want different metrics
            
    # Save statistics table
    print(f'Mean absolute error : {meanerrory_all} %')        
    unit = '%'
    table = [[f'Mean absolute error ({unit})',f'Minimum absolute error ({unit})',f'Maximum absolute error ({unit})',
            f'Min min error ({unit})', f'Min max error ({unit})', f'Max min error ({unit})', f'Max max error ({unit})'],
            [meanerrory_all,minerrory_all,maxerrory_all, minmin_all, minmax_all, maxmin_all, maxmax_all]]        
    
    with open(os.path.join(pathimage,f'predicted_vs_true_{prop.lower()}.txt'), 'w') as f:
        f.write(tabulate(table, headers='firstrow'))
    
    # --- Plotting ---
    fig = plt.figure(figsize=(8,6))
    
    X, Y = np.meshgrid(xedges, yedges)
    gs  = gridspec.GridSpec(2, 3, width_ratios=[1,3,0.25], height_ratios=[3,1])
    ax1  = plt.subplot(gs[0,1])
    ax2  = plt.subplot(gs[0,0])
    ax3  = plt.subplot(gs[1,1])
    axecolbar  = plt.subplot(gs[0,2])
    
    
    im = ax1.pcolormesh(X, Y, H, norm=LogNorm(vmin=max(1, np.min(H)), vmax=np.max(np.nan_to_num(H, nan=0, posinf=0))), cmap=cmap)
    cbar = fig.colorbar(im, cax=axecolbar)
    cbar.set_label('Counts', rotation=90)
    axecolbar.tick_params(axis='y', which='minor', right=False)
    
    start, lim = xcenter[0], xcenter[-1]
    ax1.plot([start, lim], [start, lim], '-r')  # one-to-one line
    ax1.set_xlim([start, lim])
    ax1.set_ylim([start, lim])
    ax1.get_yaxis().set_visible(False)
    ax1.get_xaxis().set_visible(False)


    # Vertical errorbar (truth vs predicted)
    ax2.errorbar(meanry, ycenter, xerr=stdry, color='k')
    ax2.plot([0,0],[start, lim],'r')    
    ax2.set_ylim([start, lim])

    # Horizontal errorbar (predicted vs truth)
    ax3.errorbar(xcenter, meanrx, stdrx, color='k')
    ax3.plot([start, lim],[0,0],'r')
    ax3.set_xlim([start, lim])

    return fig, (ax1, ax2, ax3), (im, axecolbar)


def display_predicted_vs_true_flux(pathimage, hist, edges, cmap = 'viridis', save=None, filters = 'F814W'):

    fig, (ax1, ax2, ax3), (im, axecolbar) = analyse_histogram(pathimage, hist, *edges, cmap, filters)

    ax2.set_xlim([-1,1])        
    ax2.set_xlabel(r"$\mathrm{\mu}$")
    ax2.set_ylabel('Predicted magnitude')

    ax3.set_ylim([-1,1])
    ax3.set_xlabel('True magnitude')
    ax3.set_ylabel(r"$\mathrm{\xi}$")

    plt.suptitle(f'Predicted vs true magnitude ({filters})')
    plt.tight_layout()
    plt.subplots_adjust(top=0.88, wspace=0.1, hspace=0.1)
    
    if save is not None:
        fpath = os.path.join(pathimage, save+f'Flux_{filters}_true_vs_predicted.png')
        fig.savefig(fpath, dpi=300)
        print(f'--> Figure predicted flux vs true flux ({filters}) saved at {fpath}')

def display_predicted_vs_true_cols(pathimage, hist, edges, cmap = 'viridis', save=None, filters = 'F475W-F814W', prop = 'cols'):

    fig, (ax1, ax2, ax3), (im, axecolbar) = analyse_histogram(pathimage, hist, *edges, cmap, prop)

    ax2.set_xlim([-1,1])        
    ax2.set_xlabel(r"$\mathrm{\mu}$")
    ax2.set_ylabel('Predicted colour')

    ax3.set_ylim([-1,1])
    ax3.set_xlabel('True colour')
    ax3.set_ylabel(r"$\mathrm{\xi}$")

    plt.suptitle(f'Predicted vs true colour ({filters})')
    plt.tight_layout()
    plt.subplots_adjust(top=0.88, wspace=0.1, hspace=0.1)
    
    if save is not None:
        fpath = os.path.join(pathimage, save+f'Colour_{filters}_true_vs_predicted.png')
        fig.savefig(fpath, dpi=300)
        print(f'--> Figure predicted colour vs true colour saved at {fpath}')

def display_predicted_vs_true_lums(pathimage, hist, edges, cmap = 'viridis', save=None, filters = 'F814W', prop = 'lum'):

    fig, (ax1, ax2, ax3), (im, axecolbar) = analyse_histogram(pathimage, hist, *edges, cmap, prop)

    ax2.set_xlim([-1,1])        
    ax2.set_xlabel(r"$\mathrm{\mu}$")
    ax2.set_ylabel(r'Predicted luminosity [$\mathrm{log}_{10}(L/\mathrm{L}_\odot$)]')

    ax3.set_ylim([-1,1])
    ax3.set_xlabel(r'True luminosity [$\mathrm{log}_{10}(L/\mathrm{L}_\odot$)]')
    ax3.set_ylabel(r"$\mathrm{\xi}$")

    plt.suptitle(f'Predicted vs true luminosity {filters}')
    plt.tight_layout()
    plt.subplots_adjust(top=0.88, wspace=0.1, hspace=0.1)
    
    if save is not None:
        fpath = os.path.join(pathimage, save+F'Lums_{filters}_true_vs_predicted.png')
        fig.savefig(fpath, dpi=300)
        print(f'--> Figure predicted lums vs true lums saved at {fpath}')

def display_predicted_vs_true_mass(pathimage, hist, edges, cmap = 'viridis', save=None, prop = 'mass'):

    fig, (ax1, ax2, ax3), (im, axecolbar) = analyse_histogram(pathimage, hist, *edges, cmap, prop)

    ax2.set_xlim([-1,1])        
    ax2.set_xlabel(r"$\mathrm{\mu}$")
    ax2.set_ylabel(r'Predicted mass [$\mathrm{log}_{10}(M/\mathrm{M}_\odot$)]')

    ax3.set_ylim([-1,1])
    ax3.set_xlabel(r'True mass [$\mathrm{log}_{10}(M/\mathrm{M}_\odot$)]')
    ax3.set_ylabel(r"$\mathrm{\xi}$")

    if 'total' in save:
        plt.suptitle('Predicted vs true total mass')
    else:
        plt.suptitle('Predicted vs true mass per pixel')

    plt.tight_layout()
    plt.subplots_adjust(top=0.88, wspace=0.1, hspace=0.1)
    
    if save is not None:
        fpath = os.path.join(pathimage, save+'Mass_true_vs_predicted.png')
        fig.savefig(fpath, dpi=300)
        print(f'--> Figure predicted mass vs true mass saved at {fpath}')


def display_predicted_vs_true_age(pathimage, hist, edges, cmap = 'viridis', save=None):

    fig, (ax1, ax2, ax3), (im, axecolbar) = analyse_histogram(pathimage, hist, *edges, cmap, 'age')

    ax2.set_xlim([-5,5])        
    ax2.set_xlabel(r"$\mathrm{\mu}$")
    ax2.set_ylabel('Predicted age (Gyr)')

    ax3.set_ylim([-5,5])
    ax3.set_xlabel('True age (Gyr)')
    ax3.set_ylabel(r"$\mathrm{\xi}$")

    plt.suptitle('Predicted vs true age')
    plt.tight_layout()
    plt.subplots_adjust(top=0.88, wspace=0.1, hspace=0.1)
    
    if save is not None:
        fpath = os.path.join(pathimage, save+'Age_true_vs_predicted.png')
        fig.savefig(fpath, dpi=300)
        print(f'--> Figure predicted age vs true age saved at {fpath}')


def display_predicted_vs_true_dis(pathimage, hist, edges, cmap = 'viridis', save=None):

    fig, (ax1, ax2, ax3), (im, axecolbar) = analyse_histogram(pathimage, hist, *edges, cmap, 'dis')

    ax2.set_xlim([-50,50])        
    ax2.set_xlabel(r"$\mathrm{\mu}$")
    ax2.set_ylabel('Predicted dis (kpc)')

    ax3.set_ylim([-50,50])
    ax3.set_xlabel('True dis (kpc)')
    ax3.set_ylabel(r"$\mathrm{\xi}$")

    plt.suptitle('Predicted vs true dis')
    plt.tight_layout()
    plt.subplots_adjust(top=0.88, wspace=0.1, hspace=0.1)
    
    if save is not None:
        fpath = os.path.join(pathimage, save+'Dis_true_vs_predicted.png')
        fig.savefig(fpath, dpi=300)            
        print(f'--> Figure predicted dis vs true dis saved at {fpath}')

def display_predicted_vs_true_ell(pathimage, hist, edges, cmap = 'viridis', save=None):

    fig, (ax1, ax2, ax3), (im, axecolbar) = analyse_histogram(pathimage, hist, *edges, cmap, 'ell')

    ax2.set_xlim([-0.2,0.2])        
    ax2.set_xlabel(r"$\mathrm{\mu}$")
    ax2.set_ylabel('Predicted ellipticity')

    ax3.set_ylim([-0.2,0.2])
    ax3.set_xlabel('True ellipticity')
    ax3.set_ylabel(r"$\mathrm{\xi}$")

    plt.suptitle('Predicted vs true ellipticity')
    plt.tight_layout()
    plt.subplots_adjust(top=0.88, wspace=0.1, hspace=0.1)
    
    if save is not None:
        fpath = os.path.join(pathimage, save+'Ell_true_vs_predicted.png')
        fig.savefig(fpath, dpi=300)            
        print(f'--> Figure predicted ellipticity vs true ellipticity saved at {fpath}')


def display_predicted_vs_true_p_a(pathimage, hist, edges, cmap = 'viridis', save=None):

    fig, (ax1, ax2, ax3), (im, axecolbar) = analyse_histogram(pathimage, hist, *edges, cmap, 'p_a')

    ax2.set_xlim([-45,45])        
    ax2.set_xlabel(r"$\mathrm{\mu}$")
    ax2.set_ylabel('Predicted position angle')

    ax3.set_ylim([-45,45])
    ax3.set_xlabel('True position angle')
    ax3.set_ylabel(r"$\mathrm{\xi}$")

    plt.suptitle('Predicted vs true position angle')
    plt.tight_layout()
    plt.subplots_adjust(top=0.88, wspace=0.1, hspace=0.1)
    
    if save is not None:
        fpath = os.path.join(pathimage, save+'p_a_true_vs_predicted.png')
        fig.savefig(fpath, dpi=300)            
        print(f'--> Figure predicted position angle vs true position angle saved at {fpath}')



def display_grid_predictions(pathimage, hists, edges, labels = None, nrows = None, ncols = None):


    if nrows is None and ncols is None:
        nrows = len(np.ceil(np.sqrt(len(hists))))
        ncols = len(np.ceil(len(hists)/nrows))
    else:
        if nrows is None:
            nrows = len(np.ceil(len(hists)/ncols))
        elif ncols is None:
            ncols = len(np.ceil(len(hists)/nrows))

    fig, ax = plt.subplots()

### Additional Helpers

def input_ellipse(e_pred, p_a, maxpoint, npix=300, scale=0.04, color = 'gold', radius = None, factor = 1.0):
    center_of_im = npix // 2

    # Largest radius allowed before hitting the CCD boundary
    if radius is None:
        closest_edge = center_of_im - np.max(np.abs([c - center_of_im for c in maxpoint]))
    else:
        closest_edge = radius

    # Semi-major and semi-minor axes
    a = closest_edge * scale
    b = a * (1. - e_pred)

    # Convert pixel center to scaled coordinate system
    xc, yc = [(c-center_of_im) * scale for c in maxpoint]
    
    # Convert your angle convention to standard ellipse angle
    
    # Create ellipse patch
    ellipse = Ellipse((xc, yc),
                      width=a, height=b,
                      angle=np.degrees(p_a),
                      edgecolor=color,
                      facecolor='none')

    # Minor axis unit vector
    ux = -np.sin(p_a)
    uy =  np.cos(p_a)

    # Half-length of the line
    L = 0.5 * b * factor   # factor = 1 → touches ellipse, >1 extends beyond

    # Line endpoints
    x0 = xc - L * ux
    y0 = yc - L * uy
    x1 = xc + L * ux
    y1 = yc + L * uy

    xy0 = (x0, y0)
    xy1 = (x1, y1)        

    return ellipse, xy0, xy1

def get_half_mass_radius(M, center):
    total_mass = np.sum(M)
    half_mass = total_mass / 2    
    
    N = M.shape[0]  # assuming square
    y, x = np.indices((N, N))
    r = np.sqrt((x - center[0])**2 + (y - center[1])**2)

    r_flat = r.ravel()
    M_flat = M.ravel()

    # sort pixels by distance from center
    sort_idx = np.argsort(r_flat)
    r_sorted = r_flat[sort_idx]
    M_sorted = M_flat[sort_idx]    
    cumulative_mass = np.cumsum(M_sorted)
    
    get_half_mass_radius.r_flat = r_sorted
    get_half_mass_radius.M_flat = M_sorted
    get_half_mass_radius.M_cums = cumulative_mass

    # first radius where cumulative mass >= half_mass
    r_half_idx = np.searchsorted(cumulative_mass, half_mass)
    r_half = r_sorted[r_half_idx]
    
    return r_half

def colorbar(mappable, label=None, width="3%", height="90%", loc='right', pad=0.05, fontsize = 10):
    """
    Create a colorbar that does NOT shrink the original axes.

    Parameters:
        mappable : the object to attach the colorbar to (e.g., the result of imshow)
        label : optional label for the colorbar
        width : width of the colorbar as a fraction or physical units (e.g., "3%", 0.05)
        height : height of the colorbar; "100%" means full height of the axes
        loc : position of the colorbar, typically 'right'
        pad : padding between the main axes and the colorbar
    """
    ax = mappable.axes
    fig = ax.figure
    # Create inset colorbar axis without affecting main axis size
    cax = inset_axes(ax, width=width, height=height, loc=loc,
                     bbox_to_anchor=(pad, 0, 1, 1),  # full vertical span
                     bbox_transform=ax.transAxes,
                     borderpad=pad)
    cbar = fig.colorbar(mappable, cax=cax)
    if label:
        cbar.set_label(label, rotation=90, fontsize = fontsize)
    return cbar

def shared_colorbar(fig, mappable, ax_list, width=0.03, pad=0.01, label=None, fontsize=10):
    """
    Create a custom vertical colorbar centered between multiple axes.
    
    Parameters:
        fig      : matplotlib Figure
        mappable : the result of imshow/pcolormesh/etc.
        ax_list  : list of axes the colorbar spans (e.g. [ax_top, ax_bottom])
        width    : width of colorbar in figure fraction (default 0.02)
        pad      : horizontal offset to the right of the rightmost axis
        label    : label for the colorbar
    """
    # Get positions of all axes
    bboxes = [ax.get_position() for ax in ax_list]
    x1 = max(b.x1 for b in bboxes)  # rightmost edge
    y0 = min(b.y0 for b in bboxes)  # bottom of lowest axis
    y1 = max(b.y1 for b in bboxes)  # top of highest axis

    # Create new axes for colorbar, placed to the right with some padding
    cax = fig.add_axes([x1 + pad, y0, width, y1 - y0])  # [left, bottom, width, height]

    # Add colorbar
    cbar = fig.colorbar(mappable, cax=cax)
    if label:
        cbar.set_label(label, fontsize=fontsize)
    return cbar


def closest_in_list(myList, myNumber):
    """
    Takes a sorted list and a number as input and returns the closest value to this number in the list.If two numbers are equally close, return the smallest number. In this version, also returns the index.
    """
    myList = np.asarray(myList)
    idx = (np.abs(myList - myNumber)).argmin()
    return(myList[idx],idx)

def moving_average(a,n):
    '''Takes an array and a window width (total width, not half width) and returns the smoothed array, using the unchanged values of the input array for extreme values. If n = 0 then the function returns the original array.
    '''
    if(n == 0):
        return(a)
    ret  =  np.cumsum(a,dtype = float)
    ret[n:] = ret[n:]-ret[:-n]
    smtl = ret[n-1:]/n
    smtlf = np.append([],a[0:n//2])
    smtlf = np.append(smtlf,smtl)
    smtlf = np.append(smtlf,a[-n//2+1:])
    return(smtlf)

def updating_2dhist(truth, preds, bins : np.ndarray, hist = None):

    if isinstance(bins, (tuple, list)):
        binx, biny = bins
    else:
        binx = biny = bins

    # make the histogram
    histo = np.histogram2d(truth.ravel(), preds.ravel(), bins = (binx, biny))
    
    H = histo[0].T
    xedges = histo[1]
    yedges = histo[2]

    if hist is not None:
        H += hist
    
    return H, (xedges, yedges)



#### 


def load_predictions(
        predictions, 
        subresolution, 
        sigma = 0, 
        smooth_all = False, 
        filters = ['F336W', 'F475W', 'F814W'], 
        use_extinction = True,
        retries = 3, 
        delay = 1):

    N       = len(predictions)
    preds   = np.zeros((N, subresolution, subresolution, len(filters)+1))
    maps    = np.zeros((N, subresolution, subresolution, len(filters)+1))
    inputs  = np.zeros((N, subresolution, subresolution, len(filters)))
    info    = np.zeros((N, 4, 2)) #age, distance, ellipticity, pos angle
    sigmas  = np.full((N, 5+len(filters)), None)
    OOD     = np.full(N, None)

    for j,f1 in enumerate(predictions):

        for attempt in range(retries):
            try:

                #Predictions
                with h5py.File(f1, 'r') as p:
                
                    info[j,0,0]           = p.attrs['age']
                    info[j,1,0]           = p.attrs['dis']
                    info[j,2,0]           = p.attrs['ell']
                    info[j,3,0]           = p.attrs['p_a']
                    
                    preds[j, ..., :len(filters)]                = p["flux"][:]
                    preds[j, ..., len(filters):len(filters)+1]  = p['mass'][:]

                    if 'sigma_age' in p.attrs.keys():       #If one exists all exists
                        sigmas[j,0] = p.attrs['sigma_age']
                        sigmas[j,1] = p.attrs['sigma_dis']
                        sigmas[j,2] = p.attrs['sigma_ell']
                        sigmas[j,3] = p.attrs['sigma_p_a']
                        
                        
                        calculated_filters = len(p.attrs['sigma_flux'])
                        if calculated_filters == len(filters) == 3:
                            sigmas[j,4] = p.attrs['sigma_flux'][0]
                            sigmas[j,5] = p.attrs['sigma_flux'][1]
                            sigmas[j,6] = p.attrs['sigma_flux'][2]
                        elif calculated_filters == len(filters) == 2:
                                sigmas[j,4] = p.attrs['sigma_flux'][0]
                                sigmas[j,5] = p.attrs['sigma_flux'][1]                            
                        elif 'F336W' not in filters:                            
                                sigmas[j,4] = p.attrs['sigma_flux'][1]
                                sigmas[j,5] = p.attrs['sigma_flux'][2]
                        elif 'F475W' not in filters:
                            sigmas[j,4] = p.attrs['sigma_flux'][0]
                            sigmas[j,5] = p.attrs['sigma_flux'][2]
                        elif 'F814W' not in filters:
                            sigmas[j,4] = p.attrs['sigma_flux'][0]
                            sigmas[j,5] = p.attrs['sigma_flux'][1]
                            
                        sigmas[j,-1] = p.attrs['sigma_mass']
                        
                    OOD[j] = p.attrs['ood_flags']


                    f2 = p.attrs["mock_image"]
                    bg = p.attrs["background"]

                (Tmaps, backs, Tinfo, 
                 photf, photzpt, photbw, extinction) = utils.load_data([f2], [bg], subresolution)

                info[j,0,1] = Tinfo[0,0]    #age
                info[j,1,1] = Tinfo[0,1]    #dis
                info[j,2,1] = Tinfo[0,2]    #ell
                info[j,3,1] = Tinfo[0,3]    #p_a

                #Get the inputs and ground truths
                lums       = Tmaps[..., [INDS[f] for f in filters]]
                backs      = backs[..., [INDS[f] for f in filters]]
                
                if smooth_all:
                    lums   = gaussian_filter(lums, sigma = (0,sigma,sigma,0))        
                    backs  = gaussian_filter(backs, sigma = (0,sigma,sigma,0))        
                
                photf      = photf[0,[INDS[f] for f in filters]]
                photzpt    = photzpt[0,[INDS[f] for f in filters]]                
                extinction = extinction[0,[INDS[f] for f in filters]]

                clean_mags = lums.copy()
                for i,f in enumerate(filters):
                    clean_mags[...,i] = np.nan_to_num(utils.L2m(clean_mags[...,i], Tinfo[0,1], f), nan = 40, posinf=40, neginf=40)
                
                #mass
                mass   = Tmaps[..., 3:4]
                mass   = np.log10(gaussian_filter(mass, sigma = (0,sigma,sigma,0)))   #Smooth the mass maps
                np.nan_to_num(mass, False, nan = -6, posinf= -6, neginf=-6)

                #Ground truths
                maps[j,...,:len(filters)]                   = clean_mags
                maps[j,...,len(filters):len(filters)+1]     = mass

                # Re-create the inputs!
                if use_extinction:

                    backmag = utils.cps2mags(backs, photf, photzpt)
                    backmag -= extinction
                    
                    backs = utils.mags2cps(backmag, photf, photzpt)
                    del backmag


                mags = utils.add_noise(
                    lums,
                    Tinfo[0,1],
                    backs, 
                    photf,             
                    filters,
                    mask        = None,
                    photzpt     = photzpt,
                    rotate      = False)
                np.nan_to_num(mags, False, nan = 40, posinf=40, neginf=40) #nans or infs do not 

                inputs[j,...,:] = mags


            except OSError as e:
                print(f'Failed attempt {attempt+1}/{retries} to read mock image {f1}, with error {e}')

                if attempt + 1 != retries:
                    time.sleep(delay)
                elif j == 0:
                    print('First entry of batch failed, keeping zeros...')                    
                else:
                    print('Replacing it with the previous file')
                    info[j,0] = info[j-1,0]
                    info[j,1] = info[j-1,1]
                    info[j,2] = info[j-1,2]
                    info[j,3] = info[j-1,3]            
                    maps[j]   = maps[j-1]
                    inputs[j] = inputs[j-1]

    return preds, maps, inputs, info, sigmas, OOD


def fit_rgb_scaler(images, q_bg=30, q_hi=99.8, stretch=8.0, gamma=1.2, weights=(1.0, 0.9, 1.05)):
    stack = np.concatenate([np.asarray(im).reshape(-1, 3) for im in images], axis=0)

    bg = np.percentile(stack, q_bg, axis=0)
    x = np.clip(stack - bg[None, :], 0, None)

    hi = np.percentile(x, q_hi, axis=0) + 1e-12
    w = np.asarray(weights, dtype=float)

    x = (x / hi[None, :]) * w[None, :]
    g = np.percentile(x, q_hi) + 1e-12

    return {"bg": bg, "hi": hi, "w": w, "g": g, "stretch": stretch, "gamma": gamma}

def apply_rgb_scaler(image, s):
    x = np.asarray(image, dtype=float).copy()

    x = np.clip(x - s["bg"][None, None, :], 0, None)
    x = (x / s["hi"][None, None, :]) * s["w"][None, None, :]
    x = x / s["g"]

    x = np.clip(x, 0, 1)
    x = np.arcsinh(s["stretch"] * x) / np.arcsinh(s["stretch"])
    x = x ** s["gamma"]

    return x[..., ::-1]  # RGB: [R=F814W, G=F475W, B=F336W]