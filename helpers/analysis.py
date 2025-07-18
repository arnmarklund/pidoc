#Functions for the analysis of pi-DOC

import os
os.environ["KERAS_BACKEND"] = "tensorflow"

import numpy as np

import tensorflow as tf
from keras.models import load_model, model_from_json

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import matplotlib.gridspec as gridspec

from functools import partial
from inspect import signature, isclass
from functools import update_wrapper

from tabulate import tabulate

import time

from . import utils
from . import eval as pidoc_eval
from .generator import DataGenerator

mags = {'F336W' : 5.49,
        'F475W' : 5.19,
        'F814W' : 4.12}

inds = {'F336W' : 0,
        'F475W' : 1,
        'F814W' : 2,
        'MASS'  : 3}


def make_predictions(cfg, model_path):


    #TODO: make model_path find the best/last on its own?

    filters = [f.upper() for f in cfg.dset.filters]

    custom_objects = {}

        # Optimizer and model compilation with losses / val metrics
    
    for l in cfg.optim.loss_fn:
        loss_fn = getattr(pidoc_eval, l)
        
        if isclass(loss_fn):
            
            if "weight" in signature(loss_fn.__init__).parameters: 
                print('weight:', cfg.optim.loss_weight)
                loss_fn = loss_fn(weight=cfg.optim.loss_weight)
            else:
                loss_fn = loss_fn()
                        
        custom_objects[l] = loss_fn

    for m in cfg.optim.metrics:
        
        metric_fn = getattr(pidoc_eval, m)

        if isclass(metric_fn):
            metric_fn = metric_fn()

        custom_objects[m] = metric_fn

    # Initialize the paralell GPU strategy
    strategy = tf.distribute.MirroredStrategy()
    ngpus = strategy.num_replicas_in_sync
    print("Number of devices: {}".format(ngpus))
    
    with strategy.scope():

        json_file       = open(os.path.join(model_path, 'model.json'), 'r')
        loaded_model    = json_file.read()
        json_file.close()
        model           = model_from_json(loaded_model, custom_objects=custom_objects)
        model.load_weights(os.path.join(model_path, f'{cfg.model_version}.weights.h5'))


        _, _, Ntest = np.loadtxt(cfg.dset.data_dir + 'dataset/data_lengths.txt').astype(np.int64)

        if isinstance(ngpus, int) and ngpus > 1:
            batch_size_tot = ngpus * cfg.dset.batch_size
            chunk_size_tot = ngpus * cfg.dset.chunk_size
        else:
            batch_size_tot = Ntest
            chunk_size_tot = Ntest


        test_generator = DataGenerator(
            cfg.dset.data_dir,
            Ntest,              #Copy the generator.py thing?
            batch_size_tot,
            chunk_size_tot,
            "test",
            filters,
            cfg.dset.subresolution,
            cfg.dset.cmdresolution,
            cfg.dset.version
            )

        print('\n****************************************************')
        print('*******  compute predictions with pi-DOC  ********\n')
        print('total number of maps used as input:', Ntest)

        start_prediction = time.time()

        print('- - - - - - - - - - - - - - - - - - - - - - - - - ')
        print('                 start predictions                ')
        print('- - - - - - - - - - - - - - - - - - - - - - - - \n')

        predictions = model.predict(test_generator, verbose=1)

        print('Prediction computation time per map : {:.3f} s'.format((time.time()-start_prediction)/Ntest)+'\n')

        print('***********  end pi-DOC predictions  ***************')
        print('****************************************************\n')

    if 'CNN' in cfg.dset.version.upper():

        age_std = test_generator.age_stds
        dis_std = test_generator.dis_stds

        #Age and distance
        predictions[:,0] = predictions[:,0]*age_std[1]+age_std[0]
        predictions[:,1] = predictions[:,1]*dis_std[1]+dis_std[0]

    elif 'CED' in cfg.dset.version.upper():

        mass_std = test_generator.mass_stds
        if cfg.dset.cmdresolution:
            lums_std = test_generator.lum_stds2 #Change the DataGenerator to clean magnitudes?
        else:
            lums_std = test_generator.lum_stds2

        #Mass and clean GC
        predictions[...,0] = predictions[...,0]*mass_std[1]+mass_std[0]
        predictions[...,1] = predictions[...,1]*lums_std[1]+lums_std[0]


    #Save the predictions
    outd = os.path.join(cfg.out_dir, cfg.out_mod, 'predictions')
    utils.create_dir(outd)

    outf = os.path.join(outd, cfg.dset.version.lower())
    np.save(outf, predictions)
    print(f'Predictions have been saved to :', outf)
    return outd, predictions

### Mosaic 

def display_mosaic_prediction(pathimage,L_testset,M_testset,B_testset,distanceage_testset,
                              prediction_M,prediction_B,prediction_distance_age, seed = 0,
                              vminL=-6,vmaxL=-3,vminM=-1.5,vmaxM=0.75):
    '''Displays a mosaic of 4 maps next to each other, the first row being the flux mass (used as input of pi-DOC), the second row is the true mass map and the third row the predicted mass map. True and predicted age/distance are plotted as labels.
    pathimage: location of the saved figure with the name of "mosaic_predictions_maps.png"
    L_testset: input flux maps
    M_testset: true mass maps of the input luminosity maps
    distanceage_testset: true distances and age of the input luminosity maps
    prediction_M: mass maps predicted by pi-DOC
    prediction_distance_age: ange and distances predicted by pi-DOC
    '''
    title_font  =  {'size':'7','color':'white'}
    distance_font = {'size':'5.5','color':'yellow'}
    age_font = {'size':'5.5','color':'red'}
    map_label_font = {'size':'7','color':'white'}
    
    if seed:
        np.random.seed(seed)
    
    utils.create_dir(pathimage)
    
    #select randomly 4 maps for which you will plot the predictions
    n = 4
    maps_tot=np.shape(M_testset)[0]
    start_maps = np.random.choice(range(0, maps_tot), n)

    fig,ax  =  plt.subplots(nrows = 3, ncols = n,sharex = 'col', sharey = 'row')
        
    fig2,ax2  =  plt.subplots(nrows = 3, ncols = n,sharex = 'col', sharey = 'row')
    
    map_label = ['a','b','c','d']
    
    for j in range(n):
        #plot the 4 selected luminosity maps
        im1a = ax[0,j].imshow(L_testset[start_maps[j]],extent = [-12,12,-12,12],cmap = 'bone',vmin = vminL,vmax = vmaxL)
        im1b = ax2[0,j].imshow(L_testset[start_maps[j]],extent = [-12,12,-12,12],cmap = 'bone',vmin = vminL,vmax = vmaxL)
        ax[0,0].text(-5,10,'Input flux',title_font)
        ax2[0,0].text(-5,10,'Input flux',title_font)
        
        
        ax[0,j].text(-10,-11,'({})'.format(map_label[j]),map_label_font)
        ax2[0,j].text(-10,-11,'({})'.format(map_label[j]),map_label_font)
       
        #plot the 4 corresponding true mass maps + labels of their true distance and age values
        im2a = ax[1,j].imshow(M_testset[start_maps[j]],extent = [-12,12,-12,12],cmap = 'gist_heat',vmin = vminM,vmax = vmaxM)
        t = ax[1,j].text(-10,-11,'D = {:.1f} kpc'.format(distanceage_testset[start_maps[j]][1]),distance_font)
        t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))
        t = ax[1,j].text(3,-11,'A = {:.1f} Gyr'.format(distanceage_testset[start_maps[j]][0]),age_font)
        t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))
        ax[1,0].text(-5,10,'Real mass',title_font)
        
        
        print('B:', np.min(B_testset[start_maps[j]]), np.mean(B_testset[start_maps[j]]), np.max(B_testset[start_maps[j]]))
        im2b = ax2[1,j].imshow(B_testset[start_maps[j]],extent = [-12,12,-12,12],cmap = 'bone',vmin = vminL,vmax = vmaxL)
        t = ax2[1,j].text(-10,-11,'D = {:.1f} kpc'.format(distanceage_testset[start_maps[j]][1]),distance_font)
        t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))
        t = ax2[1,j].text(3,-11,'A = {:.1f} Gyr'.format(distanceage_testset[start_maps[j]][0]),age_font)
        t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))
        ax2[1,0].text(-5,10,'Real Cluster',title_font)    
    
        
       
        #plot the 4 corresponding predicted mass maps from pi-DOC + labels with their predicted distance and age values
        im3a = ax[2,j].imshow(prediction_M[start_maps[j]],extent = [-12,12,-12,12],cmap = 'gist_heat',vmin = vminM,vmax = vmaxM)
        ax[2,0].text(-13,17,'Predicted mass',title_font)
        
        ax[2,j].set_xlabel('x (arcsec)')
        t = ax[2,j].text(-10,-11,'D = {:.1f} kpc'.format(prediction_distance_age[start_maps[j]][1]),distance_font)
        t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))
        t = ax[2,j].text(3,-11,'A = {:.1f} Gyr'.format(prediction_distance_age[start_maps[j]][0]),age_font)
        t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))
        
        ax[2,0].set_xticks([-10,0,10])
        ax[2,0].set_xticklabels([-10,0,10])
        if(j>0):
            ax[0,j].tick_params(axis = 'y',which = 'both',left = False)
            ax[1,j].tick_params(axis = 'y',which = 'both',left = False)
            ax[2,j].tick_params(axis = 'y',which = 'both',left = False)
            ax[2,j].set_xticks([-10,0,10])
            ax[2,j].set_xticklabels([-10,0,10])

        im3b = ax2[2,j].imshow(prediction_B[start_maps[j]],extent = [-12,12,-12,12],cmap = 'bone',vmin = vminL,vmax = vmaxL)
        ax2[2,0].text(-13,17,'Predicted Cluster',title_font)
        
        ax2[2,j].set_xlabel('x (arcsec)')
        t = ax2[2,j].text(-10,-11,'D = {:.1f} kpc'.format(prediction_distance_age[start_maps[j]][1]),distance_font)
        t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))
        t = ax2[2,j].text(3,-11,'A = {:.1f} Gyr'.format(prediction_distance_age[start_maps[j]][0]),age_font)
        t.set_bbox(dict(facecolor = 'black', alpha = 0.5,edgecolor = 'none'))
        
        ax2[2,0].set_xticks([-10,0,10,])
        ax2[2,0].set_xticklabels([-10,0,10])
        if(j>0):
            ax2[0,j].tick_params(axis = 'y',which = 'both',left = False)
            ax2[1,j].tick_params(axis = 'y',which = 'both',left = False)
            ax2[2,j].tick_params(axis = 'y',which = 'both',left = False)
            ax2[2,j].set_xticks([-10,0,10])
            ax2[2,j].set_xticklabels([-10,0,10])
    
    for j in range(3):
        ax[j,0].set_ylabel('y (arcsec)')
        ax2[j,0].set_ylabel('y (arcsec)')

    colorbar(im1a,r'$log_{10}(F/L_{\odot} kpc^{2})$')
    colorbar(im2a,r'$log_{10}(\Sigma/\mathrm{M}_{\odot} \mathrm{kpc}^{2})$')
    colorbar(im3a,r'$log_{10}(\Sigma/\mathrm{M}_{\odot} \mathrm{kpc}^{2})$')
    fig.subplots_adjust(wspace = 0,hspace = 0)
    fig.suptitle('Top: V-band flux maps \n Middle: true mass maps, distance and age \n Bottom: predicted mass maps, distance and age',fontsize=10)
    fig.savefig(pathimage+'mosaic_predictions_maps_{}-{}-{}-{}.png'.format(start_maps[0],start_maps[1],start_maps[2],start_maps[3]),dpi=300)
    
    print('--> Figure of 4 mass maps, with distance and age predictions saved: '+pathimage+'mosaic_predictions_maps_{}-{}-{}-{}.png'.format(start_maps[0],start_maps[1],start_maps[2],start_maps[3]))
    
    #cluster
    colorbar(im1b,r'$log_{10}(F/L_{\odot} kpc^{2})$')
    colorbar(im2b,r'$log_{10}(F/L_{\odot} kpc^{2})$')
    colorbar(im3b,r'$log_{10}(F/L_{\odot} kpc^{2})$')
    fig2.subplots_adjust(wspace = 0,hspace = 0)
    fig2.suptitle('Top: V-band flux maps \n Middle: true cluster, distance and age \n Bottom: predicted cluster, distance and age',fontsize=10)
    fig2.savefig(pathimage+'mosaic_predictions_maps_cluster_{}-{}-{}-{}.png'.format(start_maps[0],start_maps[1],start_maps[2],start_maps[3]),dpi=300)
    
    print('--> Figure of 4 mass maps, with distance and age predictions saved: '+pathimage+'mosaic_predictions_maps_cluster_{}-{}-{}-{}.png'.format(start_maps[0],start_maps[1],start_maps[2],start_maps[3]))
    
    return



### CNN based figures


def display_predicted_vs_true_age(pathimage,age_testset,age_prediction, cmap = 'viridis', save = ''):
    '''Displays the predicted vs true graph (2D histogram) of the age using all maps of the test set and corresponding predictions.
    pathimage: the location of the resulting figure saved under the name of 'Age_true_vs_predicted.png'
    distanceage_testset: the true distance and ages of the test set sample
    distanceage_prediction: the predicted distances and ages from pi-DOC
    This also computes statistics of the performances and saves them in tables as .txt files
    '''
    plt.clf()
    
    #define the bins and the limits of the 2D histogram
    nbrbin = 20
    start=0 #Gyr
    lim=14 #Gyr
    binx = biny = np.linspace(start,lim,nbrbin)

    fig = plt.figure(0)

    # make the histogram
    histo = np.histogram2d(age_testset,age_prediction, bins = (binx, biny))
    H = histo[0].T
    xedges = histo[1]
    yedges = histo[2]

    xcenter = (xedges[1:]+xedges[:-1])/2

    #calculate the statistics
    meanrx,stdrx,abserrorx = np.zeros(len(H)),np.zeros(len(H)),np.zeros(len(H))
    for i in range(len(H)):
        test = np.logical_and(age_testset < xedges[i+1],age_testset >=  xedges[i])
        tmp = age_prediction[test]
        meanrx[i] = np.mean(tmp-xcenter[i])
        stdrx[i] = np.std(tmp-xcenter[i])
        abserr = np.abs(tmp-xcenter[i])
        abserrorx[i] = np.sum(abserr)/len(tmp)

    ycenter = (yedges[1:]+yedges[:-1])/2
    dy = yedges[1]-yedges[0]
    meanry,stdry,abserrory,maxerrory,minerrory = np.zeros(len(H)),np.zeros(len(H)),np.zeros(len(H)),np.zeros(len(H)),np.zeros(len(H))
    for i in range(len(H)):
        test = np.logical_and(age_prediction < yedges[i+1],age_prediction >=  yedges[i])
        tmp = age_testset[test]
        meanry[i] = np.mean(tmp-ycenter[i])
        stdry[i] = np.std(tmp-ycenter[i])
        abserr = np.abs(tmp-ycenter[i])
        if abserr.size > 0:
            abserrory[i] = np.sum(abserr)/len(tmp)
            minerrory[i] = np.nanmin(abserr)
            maxerrory[i] = np.nanmax(abserr)
        else:
            abserrory[i] = np.nan
            minerrory[i] = np.nan  # or another placeholder like 0
            maxerrory[i] = np.nan
            print(f"Warning: abserr is empty for index {i}")

    # Statistics
    meanerrory_all = np.nanmean(abserrory)
    minerrory_all = np.nanmin(abserrory)
    maxerrory_all = np.nanmax(abserrory)

    # Statistics format __._ %
    minmin_all = np.nanmin(minerrory)
    minmax_all = np.nanmax(minerrory)
    maxmin_all = np.nanmin(maxerrory)
    maxmax_all = np.nanmax(maxerrory)


    # Statistics format __._ %
    meanerrory_all = float("{:.2f}".format(meanerrory_all))
    minerrory_all = float("{:.2f}".format(minerrory_all))
    maxerrory_all = float("{:.2f}".format(maxerrory_all))
    
    minmin_all = float("{:.2f}".format(minmin_all))
    minmax_all = float("{:.2f}".format(minmax_all))
    maxmin_all = float("{:.2f}".format(maxmin_all))
    maxmax_all = float("{:.2f}".format(maxmax_all))

    print('Mean age absolute error : {} Gyr'.format(meanerrory_all))

    # Saving stastics tables in a .txt file
    table = [['Mean absolute error (Gyr)','Minimum absolute error (Gyr)','Maximum absolute error (Gyr)',
              'Min min error (Gyr)', 'Min max error (Gyr)', 'Max min error (Gyr)', 'Max max error (Gyr)'],
             [meanerrory_all,minerrory_all,maxerrory_all, minmin_all, minmax_all, maxmin_all, maxmax_all]]
    with open(pathimage+'predicted_vs_true_age.txt', 'w') as f:
        f.write(tabulate(table,headers = 'firstrow'))

    # Display the figure
    X,Y = np.meshgrid(xedges,yedges)
    gs  =  gridspec.GridSpec(2, 3, width_ratios = [1,3,0.25], height_ratios = [3,1])
    ax1  =  plt.subplot(gs[0,1])
    ax2  =  plt.subplot(gs[0,0])
    ax3  =  plt.subplot(gs[1,1])
    axecolbar  =  plt.subplot(gs[0,2])
    im = ax1.pcolormesh(X,Y,H,norm = LogNorm(vmin=max(1,np.min(H)), vmax = np.max(np.nan_to_num(H, nan=0, posinf=0))), cmap=cmap)
    cbar = fig.colorbar(im,cax = axecolbar)
    cbar.set_label('Counts',rotation = 90)
    axecolbar.tick_params(axis = 'y',which = 'minor',right = False)
    ax1.plot([start,lim],[start,lim],'-r')  # one-to-one relation
    ax1.set_xlim([start,lim])
    ax1.set_ylim([start,lim])
    ax1.get_yaxis().set_visible(False)
    ax1.get_xaxis().set_visible(False)

    ax2.errorbar(meanry,ycenter,xerr = stdry,color='k') #vertical graph
    ax2.plot([0,0],[start,lim],'r')
    ax2.set_xlim([-5,5])
    ax2.set_ylim([start,lim])
    ax2.set_xlabel(r"$\mathrm{\mu}$")
    ax2.set_ylabel('Predicted age (Gyr)')
    
    ax3.errorbar(xcenter,meanrx,stdrx,color='k') #horizontal graph
    ax3.plot([start,lim],[0,0],'r')
    ax3.set_xlim([start,lim])
    ax3.set_ylim([-5,5])
    ax3.set_xlabel('True age (Gyr)')
    ax3.set_ylabel(r"$\mathrm{\xi}$")

    plt.suptitle('Predicted vs true age')
    plt.tight_layout()
    plt.subplots_adjust(top = 0.88,wspace = 0.4, hspace = 0.2)
    
    if save:
        fig.savefig(pathimage+save+'Age_true_vs_predicted.png')

        print('--> Figure predicted age vs true age saved')
    return

def display_predicted_vs_true_dis(pathimage,dis_testset,dis_prediction, cmap = 'viridis', save = ''):
    '''Displays the predicted vs true graph (2D histogram) of the age using all maps of the test set and corresponding predictions.
    pathimage: the location of the resulting figure saved under the name of 'Age_true_vs_predicted.png'
    distanceage_testset: the true distance and ages of the test set sample
    distanceage_prediction: the predicted distances and ages from pi-DOC
    This also computes statistics of the performances and saves them in tables as .txt files
    '''
    plt.clf()
    
    #define the bins and the limits of the 2D histogram
    nbrbin  = 20
    start   = 675  #kpc
    lim     = 875  #kpc
    binx = biny = np.linspace(start,lim,nbrbin)

    fig = plt.figure(0)

    # make the histogram
    histo = np.histogram2d(dis_testset,dis_prediction, bins = (binx, biny))
    H = histo[0].T
    xedges = histo[1]
    yedges = histo[2]

    xcenter = (xedges[1:]+xedges[:-1])/2

    #calculate the statistics
    meanrx,stdrx,abserrorx = np.zeros(len(H)),np.zeros(len(H)),np.zeros(len(H))
    for i in range(len(H)):
        test = np.logical_and(dis_testset < xedges[i+1],dis_testset >=  xedges[i])
        tmp = dis_prediction[test]
        meanrx[i] = np.mean(tmp-xcenter[i])
        stdrx[i] = np.std(tmp-xcenter[i])
        abserr = np.abs(tmp-xcenter[i])
        abserrorx[i] = np.sum(abserr)/len(tmp)

    ycenter = (yedges[1:]+yedges[:-1])/2
    dy = yedges[1]-yedges[0]
    meanry,stdry,abserrory,maxerrory,minerrory = np.zeros(len(H)),np.zeros(len(H)),np.zeros(len(H)),np.zeros(len(H)),np.zeros(len(H))
    for i in range(len(H)):
        test = np.logical_and(dis_prediction < yedges[i+1],dis_prediction >=  yedges[i])
        tmp = dis_testset[test]
        meanry[i] = np.mean(tmp-ycenter[i])
        stdry[i] = np.std(tmp-ycenter[i])
        abserr = np.abs(tmp-ycenter[i])

        if abserr.size > 0:
            abserrory[i] = np.sum(abserr)/len(tmp)
            minerrory[i] = np.nanmin(abserr)
            maxerrory[i] = np.nanmax(abserr)
        else:
            abserrory[i] = np.nan
            minerrory[i] = np.nan  # or another placeholder like 0
            maxerrory[i] = np.nan
            print(f"Warning: abserr is empty for index {i}")


    # Statistics
    meanerrory_all = np.nanmean(abserrory)
    minerrory_all = np.nanmin(abserrory)
    maxerrory_all = np.nanmax(abserrory)

    minmin_all = np.nanmin(minerrory)
    minmax_all = np.nanmax(minerrory)
    maxmin_all = np.nanmin(maxerrory)
    maxmax_all = np.nanmax(maxerrory)


    # Statistics format __._ %
    meanerrory_all = float("{:.2f}".format(meanerrory_all))
    minerrory_all = float("{:.2f}".format(minerrory_all))
    maxerrory_all = float("{:.2f}".format(maxerrory_all))
    
    minmin_all = float("{:.2f}".format(minmin_all))
    minmax_all = float("{:.2f}".format(minmax_all))
    maxmin_all = float("{:.2f}".format(maxmin_all))
    maxmax_all = float("{:.2f}".format(maxmax_all))

    print('Mean distance absolute error : {} kpc'.format(meanerrory_all))

    # Saving stastics tables in a .txt file
    table = [['Mean absolute error (kpc)','Minimum absolute error (kpc)','Maximum absolute error (kpc)',
              'Min min error (kpc)', 'Min max error (kpc)', 'Max min error (kpc)', 'Max max error (kpc)'],
             [meanerrory_all,minerrory_all,maxerrory_all, minmin_all, minmax_all, maxmin_all, maxmax_all]]
    with open(pathimage+'predicted_vs_true_dis.txt', 'w') as f:
        f.write(tabulate(table,headers = 'firstrow'))

    # Display the figure
    X,Y = np.meshgrid(xedges,yedges)
    gs  =  gridspec.GridSpec(2, 3, width_ratios = [1,3,0.25], height_ratios = [3,1])
    ax1  =  plt.subplot(gs[0,1])
    ax2  =  plt.subplot(gs[0,0])
    ax3  =  plt.subplot(gs[1,1])
    axecolbar  =  plt.subplot(gs[0,2])
    im = ax1.pcolormesh(X,Y,H,norm = LogNorm(vmin=max(1,np.min(H)), vmax = np.max(np.nan_to_num(H, nan=0, posinf=0))), cmap=cmap)
    cbar = fig.colorbar(im,cax = axecolbar)
    cbar.set_label('Counts',rotation = 90)
    axecolbar.tick_params(axis = 'y',which = 'minor',right = False)
    ax1.plot([start,lim],[start,lim],'-r')  # one-to-one relation
    ax1.set_xlim([start,lim])
    ax1.set_ylim([start,lim])
    ax1.get_yaxis().set_visible(False)
    ax1.get_xaxis().set_visible(False)

    ax2.errorbar(meanry,ycenter,xerr = stdry,color='k') #vertical graph
    ax2.plot([0,0],[start,lim],'r')
    ax2.set_xlim([-10,10])
    ax2.set_ylim([start,lim])
    ax2.set_xlabel(r"$\mathrm{\mu}$")
    ax2.set_ylabel('Predicted distance (kpc)')
    
    ax3.errorbar(xcenter,meanrx,stdrx,color='k') #horizontal graph
    ax3.plot([start,lim],[0,0],'r')
    ax3.set_xlim([start,lim])
    ax3.set_ylim([-10,10])
    ax3.set_xlabel('True distance (kpc)')
    ax3.set_ylabel(r"$\mathrm{\xi}$")

    plt.suptitle('Predicted vs true distance')
    plt.tight_layout()
    plt.subplots_adjust(top = 0.88,wspace = 0.4, hspace = 0.2)
    
    if save:
        fig.savefig(pathimage+save+'Distance_true_vs_predicted.png')

        print('--> Figure predicted age vs true distance saved')
    return

### CED based figures


def display_predicted_vs_true_mass(pathimage,M_testset,prediction_M,vminM=-2.0,vmaxM=1.0,cmap ='viridis',save = ''):
    '''Displays the predicted vs true graph (2D histogram) of the pixel-by-pixel mass using the all the maps of the test set
    pathimage: location of the resulting figure saved under the name of 'Mass_map_true_vs_predicted.png'
    M_testset: the true mass maps of the test set sample
    prediction_M: the predicted mass maps from pi-DOC
    This routine also computes statistics of the performances and saves them in tables as .txt files
    '''
    plt.clf()

    #define the bins and the limits of the 2D histogram
    nbrbin  = 50
    lim1    = vminM
    lim2    = vmaxM
    binx    = biny  = np.linspace(lim1,lim2,nbrbin)
        
    listM   = np.reshape(M_testset,(np.shape(M_testset)[0]*np.shape(M_testset)[1]**2))
    listprediction  = np.reshape(prediction_M,(np.shape(prediction_M)[0]*np.shape(prediction_M)[1]**2))

    fig = plt.figure(0)

    # make the histogram
    histo = np.histogram2d(listM,listprediction, bins = (binx, biny))
    H = histo[0].T
    xedges = histo[1]
    yedges = histo[2]

    xcenter = (xedges[1:]+xedges[:-1])/2
    
    #calculate the statistics
    meanrx,stdrx,percenterrorx = np.zeros(len(H)),np.zeros(len(H)),np.zeros(len(H))
    for i in range(len(H)):
        test = np.logical_and(listM < xedges[i+1],listM >=  xedges[i])
        tmp = listprediction[test]
        meanrx[i] = np.mean(tmp-xcenter[i])
        stdrx[i] = np.std(tmp-xcenter[i])
        abserr = np.abs(np.power(10,tmp)-np.power(10,xcenter[i]))/np.power(10,tmp)
        percenterrorx[i] = np.sum(100*abserr)/len(tmp)

    ycenter = (yedges[1:]+yedges[:-1])/2

    meanry,stdry,percenterrory = np.zeros(len(H)),np.zeros(len(H)),np.zeros(len(H))
    for i in range(len(H)):
        test = np.logical_and(listprediction < yedges[i+1],listprediction >=  yedges[i])
        tmp = listM[test]
        meanry[i] = np.mean(tmp-ycenter[i])
        stdry[i] = np.std(tmp-ycenter[i])
        abserr = np.abs(np.power(10,tmp)-np.power(10,ycenter[i]))/np.power(10,tmp)
        percenterrory[i] = np.sum(100*abserr)/len(tmp)

    # Statistics
    meanerrory_all = np.nanmean(percenterrory)
    minerrory_all = np.nanmin(percenterrory)
    maxerrory_all = np.nanmax(percenterrory)

    # Statistics format __._ %
    meanerrory_all = float("{:.1f}".format(meanerrory_all))
    minerrory_all = float("{:.1f}".format(minerrory_all))
    maxerrory_all = float("{:.1f}".format(maxerrory_all))

    print('Mass mean percentage error : {} %'.format(meanerrory_all))

    # Saving stastics tables in a .txt file
    table = [['Avg % error','Min % error','Max % error'],[meanerrory_all,minerrory_all,maxerrory_all]]
    with open(pathimage+'predicted_vs_true_mass.txt', 'w') as f:
        f.write(tabulate(table,headers = 'firstrow'))

    # Display the figure
    X,Y = np.meshgrid(xedges,yedges)
    gs  =  gridspec.GridSpec(2, 3, width_ratios = [1,3,0.25], height_ratios = [3,1])
    ax1  =  plt.subplot(gs[0,1])
    ax2  =  plt.subplot(gs[0,0])
    ax3  =  plt.subplot(gs[1,1])
    axecolbar  =  plt.subplot(gs[0,2])
    im = ax1.pcolormesh(X,Y,H,norm = LogNorm(vmin=max(1,np.min(H)), vmax = np.max(np.nan_to_num(H, nan=0, posinf=0))),cmap=cmap)
    cbar = fig.colorbar(im,cax = axecolbar)
    cbar.set_label('Counts', rotation = 90)
    axecolbar.tick_params(axis = 'y',which = 'minor',right = False)
    ax1.plot([lim1,lim2],[lim1,lim2],'-r')  # one-to-one relation
    ax1.set_xlim([lim1,lim2])
    ax1.set_ylim([lim1,lim2])
    ax1.get_yaxis().set_visible(False)
    ax1.get_xaxis().set_visible(False)

    ax2.errorbar(meanry,ycenter,xerr = stdry,color='k') #vertical graph
    ax2.plot([0,0],[lim1,lim2],'r')
    ax2.set_xlim([-0.5,0.5])
    ax2.set_ylim([lim1,lim2])
    ax2.set_xlabel(r"$\mathrm{\mu}$")
    ax2.set_ylabel(r'Predicted $log_{10}(M/M_{\odot})$')

    ax3.errorbar(xcenter,meanrx,stdrx,color='k') #horizontal graph
    ax3.plot([lim1,lim2],[0,0],'r')
    ax3.set_xlim([lim1,lim2])
    ax3.set_ylim([-0.5,0.5])
    ax3.set_xlabel(r'True $log_{10}(M/M_{\odot})$')
    ax3.set_ylabel(r"$\mathrm{\xi}$")

    plt.suptitle('Predicted vs true mass distribution')
    plt.tight_layout()
    plt.subplots_adjust(top = 0.88,wspace = 0.4, hspace = 0.2)
    
    if save:
        fig.savefig(pathimage+save+'Mass_map_true_vs_predicted.png', bbox_inches  =  "tight")

        print('--> Figure pixel-by-pixel predicted mass vs. true mass saved')
    return


def display_predicted_vs_true_cluster(pathimage,B_testset,prediction_B,vminB=-8.0,vmaxB=-3.0,cmap ='viridis',save=''):
    '''Displays the predicted vs true graph (2D histogram) of the pixel-by-pixel cluster using the all the maps of the test set
    pathimage: location of the resulting figure saved under the name of 'cluster_true_vs_predicted.png'
    M_testset: the true cluster of the test set sample
    prediction_M: the predicted cluster from pi-DOC
    This routine also computes statistics of the performances and saves them in tables as .txt files
    '''
    plt.clf()

    #define the bins and the limits of the 2D histogram
    nbrbin = 50
    lim1 = vminB
    lim2 = vmaxB
    binx = biny = np.linspace(lim1,lim2,nbrbin)
        
    listM = np.reshape(B_testset,(np.shape(B_testset)[0]*np.shape(B_testset)[1]**2))
    listprediction = np.reshape(prediction_B,(np.shape(prediction_B)[0]*np.shape(prediction_B)[1]**2))

    fig = plt.figure(1)

    # make the histogram
    histo = np.histogram2d(listM,listprediction, bins = (binx, biny))
    H = histo[0].T
    xedges = histo[1]
    yedges = histo[2]

    xcenter = (xedges[1:]+xedges[:-1])/2
    
    #calculate the statistics
    meanrx,stdrx,percenterrorx = np.zeros(len(H)),np.zeros(len(H)),np.zeros(len(H))
    for i in range(len(H)):
        test = np.logical_and(listM < xedges[i+1],listM >=  xedges[i])
        tmp = listprediction[test]
        meanrx[i] = np.mean(tmp-xcenter[i])
        stdrx[i] = np.std(tmp-xcenter[i])
        abserr = np.abs(np.power(10,tmp)-np.power(10,xcenter[i]))/np.power(10,tmp)
        percenterrorx[i] = np.sum(100*abserr)/len(tmp)

    ycenter = (yedges[1:]+yedges[:-1])/2

    meanry,stdry,percenterrory = np.zeros(len(H)),np.zeros(len(H)),np.zeros(len(H))
    for i in range(len(H)):
        test = np.logical_and(listprediction < yedges[i+1],listprediction >=  yedges[i])
        tmp = listM[test]
        meanry[i] = np.mean(tmp-ycenter[i])
        stdry[i] = np.std(tmp-ycenter[i])
        abserr = np.abs(np.power(10,tmp)-np.power(10,ycenter[i]))/np.power(10,tmp)
        percenterrory[i] = np.sum(100*abserr)/len(tmp)

    # Statistics
    meanerrory_all = np.nanmean(percenterrory)
    minerrory_all = np.nanmin(percenterrory)
    maxerrory_all = np.nanmax(percenterrory)
    #closest = closest_in_list(biny,-1)[0]
    #lowlim = np.where(biny == closest)[0][0]
    #meanerrory_withoutlowbins = np.nanmean(percenterrory[lowlim:]) #low mass (log10(M) < -1) excluded
    #minerrory_withoutlowbins = np.nanmin(percenterrory[lowlim:])
    #maxerrory_withoutlowbins = np.nanmax(percenterrory[lowlim:])

    # Statistics format __._ %
    meanerrory_all = float("{:.1f}".format(meanerrory_all))
    minerrory_all = float("{:.1f}".format(minerrory_all))
    maxerrory_all = float("{:.1f}".format(maxerrory_all))

    print('cluster mean percentage error : {} %'.format(meanerrory_all))

    # Saving stastics tables in a .txt file
    table = [['Avg % error','Min % error','Max % error'],[meanerrory_all,minerrory_all,maxerrory_all]]
    with open(pathimage+'predicted_vs_true_cluster.txt', 'w') as f:
        f.write(tabulate(table,headers = 'firstrow'))

    # Display the figure
    X,Y = np.meshgrid(xedges,yedges)
    gs2  =  gridspec.GridSpec(2, 3, width_ratios = [1,3,0.25], height_ratios = [3,1])
    axs1  =  plt.subplot(gs2[0,1])
    axs2  =  plt.subplot(gs2[0,0])
    axs3  =  plt.subplot(gs2[1,1])
    axecolbar  =  plt.subplot(gs2[0,2])
    im = axs1.pcolormesh(X,Y,H,norm = LogNorm(vmin=max(1,np.min(H)), vmax = np.max(np.nan_to_num(H, nan=0, posinf=0))),cmap=cmap)
    cbar = fig.colorbar(im,cax = axecolbar)
    cbar.set_label('Counts',rotation = 90)
    axecolbar.tick_params(axis = 'y',which = 'minor',right = False)
    axs1.plot([lim1,lim2],[lim1,lim2],'-r')  # one-to-one relation
    axs1.set_xlim([lim1,lim2])
    axs1.set_ylim([lim1,lim2])
    axs1.get_yaxis().set_visible(False)
    axs1.get_xaxis().set_visible(False)

    axs2.errorbar(meanry,ycenter,xerr = stdry,color='k') #vertical graph
    axs2.plot([0,0],[lim1,lim2],'r')
    axs2.set_xlim([-0.5,0.5])
    axs2.set_ylim([lim1,lim2])
    axs2.set_xlabel(r"$\mathrm{\mu}$")
    axs2.set_ylabel(r'Predicted $log_{10}(F/L_{\odot}.kpc^{2})$')

    axs3.errorbar(xcenter,meanrx,stdrx,color='k') #horizontal graph
    axs3.plot([lim1,lim2],[0,0],'r')
    axs3.set_xlim([lim1,lim2])
    axs3.set_ylim([-0.5,0.5])
    axs3.set_xlabel(r'True $log_{10}(F/L_{\odot}.kpc^{2})$')
    axs3.set_ylabel(r"$\mathrm{\xi}$")

    plt.suptitle('Predicted vs true cluster distribution')
    plt.tight_layout()
    plt.subplots_adjust(top = 0.88,wspace = 0.4, hspace = 0.2)
    
    if save:
        fig.savefig(pathimage+save+'cluster_true_vs_predicted.png', bbox_inches  =  "tight")

        print('--> Figure pixel-by-pixel predicted cluster vs. true cluster saved')
    return

def display_predicted_vs_true_total_mass(pathimage,M_testset,prediction_M,vminM=-2,vmaxM=4,cmap ='viridis',save=''):
    '''Displays the predicted vs true graph (2D histogram) of the total mass using the all the maps of the test set and predictions
    pathimage: the location of the resulting figure saved under the name of 'Total_mass_map_true_vs_predicted.png'
    M_testset: the true mass maps of the test set sample
    prediction_M: the predicted mass maps from pi-DOC
    This also computes statistics of the performances and saves them in tables as .txt files.
    '''
    #transform mass values in linear scale
    M_testset = np.power(10,M_testset)
    prediction_M = np.power(10,prediction_M)
    
    #calculate total mass of a given map of the test set
    M_testset = np.reshape(M_testset,(np.shape(M_testset)[0],np.shape(M_testset)[1]**2))
    list_tm_true = np.sum(M_testset,axis = 1)
    
    #calculate total mass of a given predicted mass map
    prediction_M = np.reshape(prediction_M,(np.shape(prediction_M)[0],np.shape(prediction_M)[1]**2))
    list_tm_predicted = np.sum(prediction_M,axis = 1)
    print(list_tm_predicted.shape)
    #take the logarithm of the total mass
    list_tm_true = np.log10(list_tm_true)
    list_tm_predicted = np.log10(list_tm_predicted)

    #define the histogram
    lim1 = vminM
    lim2 = vmaxM
    fig = plt.figure(2)
    nbrbin = 20
    binx = biny = np.linspace(lim1,lim2,nbrbin)
    histo = np.histogram2d(list_tm_true,list_tm_predicted,bins = (binx, biny))
    H = histo[0].T
    xedges = histo[1]
    yedges = histo[2]

    xcenter = (xedges[1:]+xedges[:-1])/2

    meanrx,stdrx,percenterrorx = np.zeros(len(H)),np.zeros(len(H)),np.zeros(len(H))
    for i in range(len(H)):
        test = np.logical_and(list_tm_true < xedges[i+1],list_tm_true >=  xedges[i])
        tmp = list_tm_predicted[test]
        meanrx[i] = np.mean(tmp-xcenter[i])
        stdrx[i] = np.std(tmp-xcenter[i])
        abserr = np.abs(np.power(10,tmp)-np.power(10,xcenter[i]))/np.power(10,tmp)
        percenterrorx[i] = np.sum(100*abserr)/len(tmp)

    ycenter = (yedges[1:]+yedges[:-1])/2
    meanry,stdry,percenterrory = np.zeros(len(H)),np.zeros(len(H)),np.zeros(len(H))
    for i in range(len(H)):
        test = np.logical_and(list_tm_predicted < yedges[i+1],list_tm_predicted >=  yedges[i])
        tmp = list_tm_true[test]
        meanry[i] = np.mean(tmp-ycenter[i])
        stdry[i] = np.std(tmp-ycenter[i])
        abserr = np.abs(np.power(10,tmp)-np.power(10,ycenter[i]))/np.power(10,tmp)
        percenterrory[i] = np.sum(100*abserr)/len(tmp)

    # Statistics
    meanerrory_all = np.nanmean(percenterrory)
    minerrory_all = np.nanmin(percenterrory)
    maxerrory_all = np.nanmax(percenterrory)

    # Statistics format __._ %
    meanerrory_all = float("{:.1f}".format(meanerrory_all))
    minerrory_all = float("{:.1f}".format(minerrory_all))
    maxerrory_all = float("{:.1f}".format(maxerrory_all))

    print('Total mass mean percentage error : {} %'.format(meanerrory_all))

    # Saving stastics tables in a .txt file
    table = [['Average % error','Minimum % error','Maximum % error'],[meanerrory_all,minerrory_all,maxerrory_all]]
    with open(pathimage+'predicted_vs_true_total_mass.txt', 'w') as f:
        f.write(tabulate(table,headers = 'firstrow'))

    # Display the figure
    X,Y = np.meshgrid(xedges,yedges)
    gs  =  gridspec.GridSpec(2, 3, width_ratios = [1,3,0.25], height_ratios = [3,1])
    ax1  =  plt.subplot(gs[0,1])
    ax2  =  plt.subplot(gs[0,0])
    ax3  =  plt.subplot(gs[1,1])
    axecolbar  =  plt.subplot(gs[0,2])
    im = ax1.pcolormesh(X,Y,H,norm = LogNorm(vmin=max(1,np.min(H)), vmax = np.max(np.nan_to_num(H, nan=0, posinf=0))),cmap=cmap)
    cbar = fig.colorbar(im,cax = axecolbar)
    cbar.set_label('Counts',rotation = 90)
    axecolbar.tick_params(axis = 'y',which = 'minor',right = False)
    ax1.plot([lim1,lim2],[lim1,lim2],'-r')  # one-to-one relation
    ax1.set_xlim([lim1,lim2])
    ax1.set_ylim([lim1,lim2])
    ax1.get_yaxis().set_visible(False)
    ax1.get_xaxis().set_visible(False)

    ax2.errorbar(meanry,ycenter,xerr = stdry,color='k') #vertical graph
    ax2.plot([0,0],[lim1,lim2],'r')
    ax2.set_xlim([-0.5,0.5])
    ax2.set_ylim([lim1,lim2])
    ax2.set_xlabel(r"$\mathrm{\mu}$")
    ax2.set_ylabel(r'Predicted $log_{10}(M_{tot}/M_{\odot} \mathrm{kpc}^{2})$')

    ax3.errorbar(xcenter,meanrx,stdrx,color='k') #horizontal graph
    ax3.plot([lim1,lim2],[0,0],'r')
    ax3.set_xlim([lim1,lim2])
    ax3.set_ylim([-0.5,0.5])
    ax3.set_xlabel(r'True $log_{10}(M_{tot}/M_{\odot} \mathrm{kpc}^{2})$')
    ax3.set_ylabel(r"$\mathrm{\xi}$")

    plt.suptitle('Predicted vs true total mass')
    plt.tight_layout()
    plt.subplots_adjust(top = 0.88,wspace = 0.4, hspace = 0.2)
    
    if save:
        fig.savefig(pathimage+save+'Total_mass_map_true_vs_predicted.png')
        print('--> Figure predicted total mass vs. true total mass saved')
    return


def display_predicted_vs_true_total_cluster(pathimage,B_testset,prediction_B,vminB=-8.0,vmaxB=-3.0,cmap ='viridis', save = ''):
    '''Displays the predicted vs true graph (2D histogram) of the total mass using the all the maps of the test set and predictions
    pathimage: the location of the resulting figure saved under the name of 'Total_mass_map_true_vs_predicted.png'
    M_testset: the true mass maps of the test set sample
    prediction_M: the predicted mass maps from pi-DOC
    This also computes statistics of the performances and saves them in tables as .txt files.
    '''
    #transform mass values in linear scale
    B_testset = np.power(10,B_testset)
    prediction_B = np.power(10,prediction_B)
    #calculate total mass of a given map of the test set
    B_testset = np.reshape(B_testset,(np.shape(B_testset)[0],np.shape(B_testset)[1]**2))
    list_tb_true = np.sum(B_testset,axis = 1)
    print('True sum:', list_tb_true, np.min(list_tb_true), np.mean(list_tb_true), np.max(list_tb_true))
    
    #calculate total mass of a given predicted mass map
    prediction_B = np.reshape(prediction_B,(np.shape(prediction_B)[0],np.shape(prediction_B)[1]**2))
    list_tb_predicted = np.sum(prediction_B,axis = 1)
    #take the logarithm of the total mass
    list_tb_true = np.log10(list_tb_true)
    list_tb_predicted = np.log10(list_tb_predicted)
    print('Predicted sum:', list_tb_predicted, np.min(list_tb_predicted), np.mean(list_tb_predicted), np.max(list_tb_predicted))
    #define the histogram
    lim1 = vminB
    lim2 = vmaxB
    fig = plt.figure(3)
    nbrbin = 20
    binx = biny = np.linspace(lim1,lim2,nbrbin)
    histo = np.histogram2d(list_tb_true,list_tb_predicted,bins = (binx, biny))
    H = histo[0].T
    xedges = histo[1]
    yedges = histo[2]

    if np.any(H <= 0):
        print('Negative or zero counts in H:')
        print('# of 0s:', len(H[H==0]))
        print('# of < 0:', len(H[H<0]))
        

    xcenter = (xedges[1:]+xedges[:-1])/2

    meanrx,stdrx,percenterrorx = np.zeros(len(H)),np.zeros(len(H)),np.zeros(len(H))
    for i in range(len(H)):
        test = np.logical_and(list_tb_true < xedges[i+1],list_tb_true >=  xedges[i])
        tmp = list_tb_predicted[test]
        meanrx[i] = np.mean(tmp-xcenter[i])
        stdrx[i] = np.std(tmp-xcenter[i])
        abserr = np.abs(np.power(10,tmp)-np.power(10,xcenter[i]))/np.power(10,tmp)
        percenterrorx[i] = np.sum(100*abserr)/len(tmp)

    ycenter = (yedges[1:]+yedges[:-1])/2
    meanry,stdry,percenterrory = np.zeros(len(H)),np.zeros(len(H)),np.zeros(len(H))
    for i in range(len(H)):
        test = np.logical_and(list_tb_predicted < yedges[i+1],list_tb_predicted >=  yedges[i])
        tmp = list_tb_true[test]
        meanry[i] = np.mean(tmp-ycenter[i])
        stdry[i] = np.std(tmp-ycenter[i])
        abserr = np.abs(np.power(10,tmp)-np.power(10,ycenter[i]))/np.power(10,tmp)
        percenterrory[i] = np.sum(100*abserr)/len(tmp)

    # Statistics
    meanerrory_all = np.nanmean(percenterrory)
    minerrory_all = np.nanmin(percenterrory)
    maxerrory_all = np.nanmax(percenterrory)

    # Statistics format __._ %
    meanerrory_all = float("{:.1f}".format(meanerrory_all))
    minerrory_all = float("{:.1f}".format(minerrory_all))
    maxerrory_all = float("{:.1f}".format(maxerrory_all))

    print('Total cluster mean percentage error : {} %'.format(meanerrory_all))

    # Saving stastics tables in a .txt file
    table = [['Average % error','Minimum % error','Maximum % error'],[meanerrory_all,minerrory_all,maxerrory_all]]
    with open(pathimage+'predicted_vs_true_total_cluster.txt', 'w') as f:
        f.write(tabulate(table,headers = 'firstrow'))

    # Display the figure
    X,Y = np.meshgrid(xedges,yedges)
    gs  =  gridspec.GridSpec(2, 3, width_ratios = [1,3,0.25], height_ratios = [3,1])
    ax1  =  plt.subplot(gs[0,1])
    ax2  =  plt.subplot(gs[0,0])
    ax3  =  plt.subplot(gs[1,1])
    axecolbar  =  plt.subplot(gs[0,2])
    print('Issues here:', np.max(H), np.nanmax(H), np.any(np.isinf(H)), np.max(np.nan_to_num(H, nan=0, posinf=0)))
    im = ax1.pcolormesh(X,Y,H,norm = LogNorm(vmin=max(1,np.min(H)), vmax = np.max(np.nan_to_num(H, nan=0, posinf=0))),cmap=cmap)
    cbar = fig.colorbar(im,cax = axecolbar)
    cbar.set_label('Counts',rotation = 90)
    axecolbar.tick_params(axis = 'y',which = 'minor',right = False)
    ax1.plot([lim1,lim2],[lim1,lim2],'-r')  # one-to-one relation
    ax1.set_xlim([lim1,lim2])
    ax1.set_ylim([lim1,lim2])
    ax1.get_yaxis().set_visible(False)
    ax1.get_xaxis().set_visible(False)

    ax2.errorbar(meanry,ycenter,xerr = stdry,color='k') #vertical graph
    ax2.plot([0,0],[lim1,lim2],'r')
    ax2.set_xlim([-0.5,0.5])
    ax2.set_ylim([lim1,lim2])
    ax2.set_xlabel(r"$\mathrm{\mu}$")
    ax2.set_ylabel(r'Predicted $log_{10}(F/L_{\odot} kpc^{2})$')

    ax3.errorbar(xcenter,meanrx,stdrx,color='k') #horizontal graph
    ax3.plot([lim1,lim2],[0,0],'r')
    ax3.set_xlim([lim1,lim2])
    ax3.set_ylim([-0.5,0.5])
    ax3.set_xlabel(r'True $log_{10}(F/L_{\odot} kpc^{2})$')
    ax3.set_ylabel(r"$\mathrm{\xi}$")

    plt.suptitle('Predicted vs true total cluster')
    plt.tight_layout()
    plt.subplots_adjust(top = 0.88,wspace = 0.4, hspace = 0.2)
    
    if save:
        fig.savefig(pathimage+save+'Total_cluster_map_true_vs_predicted.png')
        print('--> Figure predicted total cluster vs. true total cluster saved')
    return








### Additional Helpers



def colorbar(mappable, label=None, width="3%", height="90%", loc='right', pad=0.05):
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
        cbar.set_label(label, rotation=90)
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
