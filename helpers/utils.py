import os
import numpy as np

from pandas import read_csv, errors
from omegaconf import OmegaConf
from scipy.ndimage import gaussian_filter

import scipy.integrate as integrate
import astropy.units as u

#Constants
vega = {'F336W': 3.30879e-9, 
        'F475W': 5.26539e-9, 
        'F814W': 1.13481e-9}

mags = {'F336W' : 5.49,
        'F475W' : 5.19,
        'F814W' : 4.12}

inds = {'F336W' : 0,
        'F475W' : 1,
        'F814W' : 2,
        'MASS'  : 3}

def create_dir(dir_path):
    if not os.path.exists(dir_path):
        os.makedirs(dir_path)
    return

def get_current_version_dir(exp_dir):
    if os.path.exists(exp_dir):
        try:
            epochs = read_csv(os.path.join(exp_dir, 'training-log.csv'))
            versions = epochs['epoch']
            curr_version = max(versions) + 1 if versions else 0
        except FileNotFoundError and errors.EmptyDataError:
            curr_version = 0
    else:
        curr_version = 0
        
    return curr_version


def build_training_log(log_keys, nstart=1, log_path=None):
    mylog = {}
    if nstart == 1:
        for k in log_keys:
            mylog[k] = []
    else:
        log_pre = np.load(log_path, allow_pickle=True)["log"].item()
        for k in log_keys:
            mylog[k] = log_pre[k][:nstart]
    return mylog


def load_complementary_data(data_dir, filters, split):

    back                = np.load(os.path.join(data_dir, 'Backgrounds.npy')) #HST PHAT backgrounds
            
    trans               = {f.upper():np.loadtxt(os.path.join(data_dir, f'TransmissionCurves/HST_WFC3_UVIS1.{f.upper()}.dat')) for f in filters}
    
    track               = np.loadtxt(os.path.join(data_dir, 'tracker.dat')) #File is not limited to filter1 and filter2

    if split != 'create':
        train_back_indices  = np.loadtxt(os.path.join(data_dir,'dataset/indices_train_back.dat')).astype(np.int64) #Defined in NewDataset/dataset/tests.ipynb
    
        val_back_indices    = np.loadtxt(os.path.join(data_dir,'dataset/indices_val_back.dat')).astype(np.int64)
    
        test_back_indices   = np.loadtxt(os.path.join(data_dir,'dataset/indices_test_back.dat')).astype(np.int64)
    
    if split is None:
        indices = (train_back_indices, val_back_indices, test_back_indices)
    elif split.lower() == 'train':
        indices = train_back_indices
    elif split.lower() == 'val':
        indices = val_back_indices
    elif split.lower() == 'test':
        indices = test_back_indices
    elif split == 'create':
        indices = None

    get_inds = [inds[f.upper()] for f in filters]

    return back[...,get_inds], trans, track, indices



def load_data_chunk(current_chunk_indices, file_path, split, total_samples, filters, subresolution, version):
    #used to have start_index, end_index, instead of current_chunk_indices
    #Luminosities and mass
    fp      = np.memmap(os.path.join(file_path , f'dataset/images_{split}_set_unstd.dat'), dtype='float32', mode='r', shape=(total_samples, subresolution, subresolution, 4))
    images = fp[current_chunk_indices].copy()
    del fp  # Close the memory-mapped file

    get_inds = [inds[f.upper()] for f in filters]

    lums = images[...,get_inds]


    if 'CNN' in version:
        fp      = np.memmap(os.path.join(file_path, f'dataset/information_{split}_set_unstd.dat'), dtype='float32', mode='r', shape=(total_samples, 4))
        info    = fp[current_chunk_indices].copy() #only age and distance for now | array to allow for normalisation as it is read only
        del fp 

        outp = info[:, :2] #age and distance

    elif 'CED' in version:

        outp = images[...,inds['MASS']]

    return lums, outp 


def Lsun2ergs(GC, filters = ['F336W', 'F475W', 'F814W']):
    newGC_cps   = np.zeros_like(GC)
    for i,f in enumerate(filters):
        #Step 1: Convert GC into e-/s
        
        GlobC = (GC[...,i]*u.Lsun / u.kpc**2).to(u.erg/u.cm**2/u.s)
        newGC_cps[...,i] = GlobC.value

    return newGC_cps

def noise_the_GC(masks, GC, background, transmission_curve, PHOTFLAM, filters = ['F336W', 'F475W', 'F814W']):
    rng = np.random.default_rng(seed=20000912)
    
    no_cluster, clean_cluster   = masks
    regular_method              = ~(no_cluster + clean_cluster)

    assert isinstance(GC, np.ndarray)           #mock image of GC
    assert isinstance(background, np.ndarray)   #HST PHAT background
    assert isinstance(transmission_curve, dict) #Transmission curves
    assert isinstance(PHOTFLAM, np.ndarray)     #PHOTFLAM values

    newGC       = np.zeros_like(GC)
    newGC_cps   = np.zeros_like(GC)

    exp_times = {'F336W': 23400., 'F475W': 32400., 'F814W': 28845.}
    
    if len(filters) < GC.shape[-1]:
        raise Warning(f'Using {len(filters)} for array with {GC.shape[-1]} different bands...')
        #can add rotation for backgrounds here


    #Rotate backgrounds - data augmentation. Effectively an infinite amount of unique images
    rots = np.random.choice(4, GC.shape[0])
    for bk in rots:
        background[bk,...,0] = np.rot90(background[bk,...,0], rots[bk])
        background[bk,...,1] = np.rot90(background[bk,...,1], rots[bk])

    for i,f in enumerate(filters): #might have to add another loop to do this thing in batches?

        #--------------------------------------------#
        #Step 1: Convert GC into e-/s
        
        photf = PHOTFLAM[:,i]*u.erg/u.cm**2/u.Angstrom
        tcurv = transmission_curve[f.upper()]
        GlobC = (GC[...,i]*u.Lsun / u.kpc**2).to(u.erg/u.cm**2/u.s)
        backg = background[...,i] * (1/u.s)

        #Integration is carried out pixel-by-pixel -> ok to divide by total area
        tcurv_area = integrate.simpson(y=tcurv[:,1], x=tcurv[:,0])*u.Angstrom #per Ångström
        GlobC /= tcurv_area
        
        GlobC /= photf[:, np.newaxis, np.newaxis] #electron/s
        
        
        #--------------------------------------------#
        #Step 2: Add Poisson noise
        
        median  = np.nanmedian(backg)
        GlobC  += median
        
    
        GlobC   = np.float64(rng.poisson(GlobC.value*exp_times[f]))*GlobC.unit 
        GlobC  /= exp_times[f]
            
        GlobC  -= median

        #regular_method -> noised images with background.
        #no_cluster     -> only backgrounds.
        #clean_cluster  -> Poisson noised images with no backgrounds.

        GlobC[regular_method]  += backg[regular_method]
        GlobC[no_cluster]       = backg[no_cluster]

        
        #--------------------------------------------#
        #Step 3: Convert back into Lsun/kpc2
        
        GlobC = GlobC * photf[:, np.newaxis, np.newaxis] # [electron/s] * [erg / cm^2 / electron / Å]
    
    
        # --> erg/cm2/s per pixel. Since it's per pixel (one value), the integration can be made separate
        F_int   = GlobC * tcurv_area
        newGC_cps[...,i] = F_int.value
        
        newGC[...,i] = (F_int).to(u.Lsun/u.kpc**2) 
        
    return newGC, newGC_cps


def add_positional_encoding(cmd_hist, normalised_edges): #Positions in CMD holds information!
    h, w = cmd_hist.shape
    
    c1, c2, m1, m2 = normalised_edges
    
    col_coords = np.linspace(c1, c2, w).reshape(1, w).repeat(h, axis=0)
    mag_coords = np.linspace(m2, m1, h).reshape(h, 1).repeat(w, axis=1) #CMD is y-axis inverted
    
    # Stack to form (H, W, 3)
    return np.stack([cmd_hist, col_coords, mag_coords], axis=-1)

def hist2d_it(col, mag, CMDbins, N = 64):
    B = col.shape[0]
    
    bins = np.linspace(CMDbins[0], CMDbins[1], N+1), np.linspace(CMDbins[2], CMDbins[3], N+1)
    
    hists2d = np.zeros((B, N, N, 3), np.float32)
    
    # NxN col/mag coordinates!
    col_coords = np.linspace(CMDbins[0], CMDbins[1], N).reshape(1, N).repeat(N, axis=0)
    mag_coords = np.linspace(CMDbins[3], CMDbins[2], N).reshape(N, 1).repeat(N, axis=1) #CMD is y-axis inverted
    
    
    for i in range(B):
        mask1 = (CMDbins[0] < col[i]) & (col[i] < CMDbins[1])
        mask2 = (CMDbins[2] < mag[i]) & (mag[i] < CMDbins[3])
        mask = mask1*mask2
        
        C, _, _ = np.histogram2d(col[i,mask], mag[i,mask], bins = bins)
        
        hists2d[i,...,0] = np.log1p(C.T[::-1]) #invert y-axis to match CMD coordinates
        hists2d[i,...,1] = col_coords
        hists2d[i,...,2] = mag_coords
        
    return hists2d


def prep_data(images, info, filters, cmdresolution, smooth = True):

    # Prep observations into units used for piDOC 
    # not standardised in this function, but constants part of output
    
    GCs = images.copy()
    mag = {}
    
    filters = [f.upper() for f in filters]
    
    #Load standardisation constants
    standardise_imgs = np.load('/home2020/home/observatoire/marklund/pidoc/NewDataset/dataset/standardising.npy')
    standardise_dage = np.load('/home2020/home/observatoire/marklund/pidoc/NewDataset/dataset/standardising_dage.npy')

    if cmdresolution == 64:
        move_index = 0
    elif cmdresolution == 128:
        move_index = 3
    elif cmdresolution == 256:
        move_index = 6
        
    lums_stds   = standardise_imgs[:3]
    mag_stds    = standardise_imgs[7:10]
    mass_stds   = standardise_imgs[3]
    age_stds    = standardise_dage[0]
    dis_stds    = standardise_dage[1]

    
    if len(filters) == 3:
        #F336W - F475W
        col_stds1   = standardise_imgs[4]
        if cmdresolution is not None:
            CMD_stds1   = standardise_imgs[10+move_index] 
            CMD_bins1   = (-1.5, 2.0, 19.0, 28.0)    

        #F336W - F814W
        col_stds2   = standardise_imgs[5]
        if cmdresolution is not None:
            CMD_stds2   = standardise_imgs[11+move_index] 
            CMD_bins2   = (0.0, 4.0, 18.0, 25.0)    
        
        #F475W - F814W
        col_stds3   = standardise_imgs[6]
        if cmdresolution is not None:
            CMD_stds3   = standardise_imgs[12+move_index]
            CMD_bins3   = (0.0, 4.0, 19.0, 28.0)    

        col_stds = col_stds1, col_stds2, col_stds3
        if cmdresolution is not None:            
            CMD_stds = CMD_stds1, CMD_stds2, CMD_stds3
            CMD_bins = CMD_bins1, CMD_bins2, CMD_bins3
        else:
            CMD_stds = None
            CMD_bins = None

    else:
        if 'F814W' not in filters:
            col_stds = standardise_imgs[4]
            if cmdresolution is not None:       
                CMD_stds = standardise_imgs[10+move_index] 
                CMD_bins = (-1.5, 2.0, 19.0, 28.0)    
        elif 'F475W' not in filters:
            col_stds = standardise_imgs[5]
            if cmdresolution is not None:       
                CMD_stds = standardise_imgs[11+move_index] 
                CMD_bins = (0.0, 4.0, 18.0, 25.0)    
        elif 'F336W' not in filters:
            col_stds = standardise_imgs[6]
            if cmdresolution is not None:       
                CMD_stds = standardise_imgs[12+move_index]
                CMD_bins = (0.0, 4.0, 19.0, 28.0)    
        
        if cmdresolution is None:               
            CMD_stds = None
            CMD_bins = None

    care_package = (mass_stds,
                    lums_stds,
                    mag_stds ,
                    col_stds ,
                    CMD_stds ,
                    CMD_bins ,
                    age_stds , 
                    dis_stds )


    #Backgrounds, transmission curves and the PHOTFLAM values for each background
    trans = {f.upper():np.loadtxt(f"/home2020/home/observatoire/marklund/pidoc/NewDataset/TransmissionCurves/HST_WFC3_UVIS1.{f.upper()}.dat") for f in filters}
    tcurv = {f.upper():integrate.simpson(y=trans[f.upper()][:,1], x=trans[f.upper()][:,0])*u.Angstrom for f in filters} #per Ångström

    PHOTFLAMS = {f: info[f'PHOTFLAM_{f}'][:,np.newaxis, np.newaxis] for f in filters}

    if smooth:
        for f in filters:            
            GCs[...,inds[f]] = gaussian_filter(GCs[...,inds[f]], (0,4,4))

    GCs    /= u.s
    flux    = {f : GCs[...,inds[f]] * PHOTFLAMS[f]*u.erg/u.cm**2/u.Angstrom * tcurv[f] for f in filters}
    mag     = {f : mags[f]-2.5*np.log10(flux[f].value/vega[f]) for f in filters}
    
    if len(filters) == 3:
        cols1 = mag[filters[0]] - mag[filters[1]]
        cols2 = mag[filters[0]] - mag[filters[2]]
        cols3 = mag[filters[1]] - mag[filters[2]]

        if cmdresolution is not None:
            CMDs1 = hist2d_it(cols1, mag[filters[1]], CMD_bins1, cmdresolution)
            CMDs2 = hist2d_it(cols2, mag[filters[2]], CMD_bins2, cmdresolution)
            CMDs3 = hist2d_it(cols3, mag[filters[2]], CMD_bins3, cmdresolution)
            CMDs = CMDs1, CMDs2, CMDs3
        else:
            CMDs = None

        cols = [cols1, cols2, cols3]
        
    else:
        cols = mag[filters[0]] - mag[filters[1]]
        if cmdresolution is not None:
            CMDs = hist2d_it(cols, mag[filters[1]], CMD_bins, cmdresolution)
        else:
            CMDs = None
    
    flux_in_Lsuns = {f : np.log10(flux[f].to(u.Lsun/u.kpc**2).value) for f in filters}

    return mag, flux_in_Lsuns, cols, CMDs, care_package


def model_setup(cfg):
    if cfg.verbose:
        print(OmegaConf.to_yaml(cfg))