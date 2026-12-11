import os
import time
import h5py

import numpy as np

from omegaconf import OmegaConf

import astropy.units as u

from .constants import *

def create_dir(dir_path):
    if not os.path.exists(dir_path):
        os.makedirs(dir_path)
    return

def model_setup(cfg, verbose = True):
    print(OmegaConf.to_yaml(cfg))

def get_indices(rnd, sims): #Only used in generate
    """
    Docstring for get_indices
    
    :param rnd: random integers to map to images
    :param sims: Dictionary of simulations (keys) and number of images to consider (values)
    Used to set up the "edges", e.g if sim1 has 100 images, an index between 0-99 will point to this simulation
    while an index 100-199 would point to sim2, assuming sim2 has equally many images as sim1.
    """

    
    #sims could be training or testing
    edges = np.array([0] + list(sims.values())[:-1])
    get_sim = {}
    get_img = {}
    for i,key in enumerate(sims.keys()):        
        get_sim[i] = key        
        get_img[i] = lambda x,i=i: x - edges[i]    #gives the index of an image, e.g. img_10.hd5 of sim2 if x = 111 and len(sim1) = 100
            
    indices = np.digitize(rnd, edges) - 1
    
    return indices, get_sim, get_img

def get_paths(rnd, ind, fsim, fimg, hdir = '', fold = 'Mocks'): #Only used in generate 
    if isinstance(ind, (int, np.int32, np.int64)):
        ind = [ind]
        rnd = [rnd]
    paths   = [os.path.join(hdir, fsim[i], fold, f'img_{fimg[i](n)}.hd5') for i,n in zip(ind, rnd)]
    return paths

def get_paths2(rnd, ind, fsim, hdir = '', fold = 'Mocks'): #Only used in generate 
    #ind points to a simulation, but we can choose rnd freely 
    # within the number of mock images of that simulation.
    # e.g. if ind points to SIM_C_R4_ff02 -> n can be 0-17999
    
    if isinstance(ind, (int, np.int32, np.int64)):
        ind = [ind]
        rnd = [rnd]
    paths   = [os.path.join(hdir, fsim[i], fold, f'img_{n}.hd5') for i,n in zip(ind, rnd)]
    return paths

def load_xtra(path, split, xtra = '2'):

    if split.lower() == 'train': 
        img_ids, back_ids = np.loadtxt(os.path.join(path, 'dataset', f'training_indices{xtra}'), dtype=str, unpack=True)
    elif split.lower() == 'val': 
        img_ids, back_ids = np.loadtxt(os.path.join(path, 'dataset', f'validation_indices{xtra}'), dtype=str, unpack=True)
    elif split.lower() == 'test': 
        img_ids, back_ids = np.loadtxt(os.path.join(path, 'dataset', f'testing_indices{xtra}'), dtype=str, unpack=True)

    stds = np.loadtxt(os.path.join(path, f'standardisation/standardisation{xtra}.txt'))    #DO NOT CHANGE FOR FINETUNING PURPOSES
    
    return img_ids, back_ids, stds

def load_data(images, backgrounds, subresolution): 

    N           = len(images)
    maps        = np.zeros((N, subresolution, subresolution, 4))
    back        = np.zeros((N, subresolution, subresolution, 3))
    info        = np.zeros((N, 4))                                 #age, distance, ellipticity, pos angle
    photf       = np.zeros((N, 3))
    photzpt     = np.zeros((N, 3))
    photbw      = np.zeros((N, 3))
    extinction  = np.zeros((N, 3))

    for j,(f1,f2) in enumerate(zip(images, backgrounds)):
                
        with h5py.File(f1, 'r') as d:

            info[j,0]           = d.attrs['age']
            info[j,1]           = d.attrs['dis']
            info[j,2]           = d.attrs['ellipticity']
            info[j,3]           = d.attrs['pos_angle']
            filters             = d.attrs['filters']

            for i,f in enumerate(filters):
                maps[j, ..., i] = d[f][:]
            maps[j, ..., -1]    = d['mass'][:]

        with h5py.File(f2, 'r') as b:
            for i,f in enumerate(filters):
                back[j, ..., i] = b[f][:]                           # e- / s
                
                photf[j,i]      = b.attrs[f'photflam_{f}']
                photzpt[j,i]    = b.attrs[f'photzpt_{f}']
                photbw[j,i]     = b.attrs[f'photbw_{f}']
                extinction[j,i] = b.attrs[f'MW_extinction_{f}']

    return maps, back, info, photf, photzpt, photbw, extinction

def load_mocca(path, sim, backgrounds, subresolution, filters): #Only relevant for old MOCCA mock images. New one is compatible with load_data

    maps = np.load(os.path.join(path, f'maps_{sim}.npy'))
    info = np.load(os.path.join(path, f'info_{sim}.npy'))

    N = len(info)
    
    photf       = np.zeros((N, 3))
    photzpt     = np.zeros((N, 3))
    photbw      = np.zeros((N, 3))
    extinction  = np.zeros((N, 3))    
    back = np.zeros((N, subresolution, subresolution, 3))

    backs_paths = np.random.choice(backgrounds, N)

    for j,f2 in enumerate(backs_paths):
        with h5py.File(f2, 'r') as b:
            for i,f in enumerate(filters):
                back[j, ..., i] = b[f][:]                           # e- / s
                photf[j,i]      = b.attrs[f'photflam_{f}']
                photzpt[j,i]    = b.attrs[f'photzpt_{f}']
                photbw[j,i]     = b.attrs[f'photbw_{f}']
                extinction[j,i] = b.attrs[f'MW_extinction_{f}']

    return maps, back, info, photf, photzpt, photbw, extinction

def add_noise(lums, dis, backgrounds, photflams, filters, **kwargs):

    mags        = np.zeros_like(lums)
    mask        = kwargs.get('mask', None)
    photzpt     = kwargs.get('photzpt', np.array([zpt for zpt in PHOTZPT.values()]))    
    rotate      = kwargs.get('rotate', True)

    #--- Data augmentation: rotate backgrounds by 0, 90, 180 or 270 deg ---#
    if mags.ndim > 3:
        B = mags.shape[0]
    else:
        B = 1
        
    if rotate:
        rot_back = np.random.choice(4, B)
        if B > 1:
            for idx, rot in enumerate(rot_back):
                backgrounds[idx] = np.rot90(backgrounds[idx], rot, axes=(0,1))
        else: #TODO: Ugly so make a better flow
            if mags.ndim == 4:
                backgrounds = np.rot90(backgrounds, rot_back, axes=(1,2))
            elif mags.ndim == 3 and mags.shape[0] == mags.shape[1]:
                backgrounds = np.rot90(backgrounds, rot_back, axes=(0,1))
            else:
                backgrounds = np.rot90(backgrounds, rot_back, axes=(1,2))
        
    for i,f in enumerate(filters):
        
        #--- Convert mock image form luminosity into flux density ---#
        if B > 1:
            d = dis[:,None,None]
            photf = photflams[:,i][:, np.newaxis, np.newaxis] #erg/cm2/s/Å / (electron/s)
            photz = photzpt[:,i][:, np.newaxis, np.newaxis]            
        else:
            d = dis
            photf = photflams[i]
            photz = photzpt[i]

        mag     = L2m(lums[...,i], d, f)                # ST apparent magnitude
        np.nan_to_num(mag, False, 40., 40., 40.)
        fdens   = mags2ergs(mag, photz)                   #flux_density
        
        #--- Convert mock image into counts per second ---#        
        
        cps     = fdens / photf

        #--- Add background and noise: Bialopetravicius et al. 2019 ---#
        
        backg = backgrounds[...,i]

        if backg.ndim == 3:
            axis = (1,2)
        else:
            axis = (0,1)

        median  = np.nanmedian(backg, axis = axis)
        if B > 1:
            cps     += median[:,None,None]
        else:
            cps     += median
        cps = np.float64(np.random.poisson(cps*TEXP[f]))
        cps  /= TEXP[f]
        if B > 1:
            cps     -= median[:,None,None]
        else:
            cps     -= median

        if mask is None:
            cps += backg
        else:                        
            cps[mask] += backg[mask]                        
        #--- Convert back to mags ---#
        cps *= photf #flux density

        mags[...,i] = ergs2mags(cps, photz)
        np.nan_to_num(mags[...,i], False, 40., 40., 40.)

    return mags


def get_colours(magnitudes, filters, cmdresolution): #input flux density

    CMDbins1 =  CMDbins['F336W-F475W']
    CMDbins2 =  CMDbins['F336W-F814W']
    CMDbins3 =  CMDbins['F475W-F814W']

    if len(filters) == 3:

        c1  = magnitudes[...,0] - magnitudes[...,1] #F336W - F475W
        c2  = magnitudes[...,0] - magnitudes[...,2] #F336W - F814W
        c3  = magnitudes[...,1] - magnitudes[...,2] #F475W - F814W

        colours = np.concatenate([c1[...,np.newaxis],
                                  c2[...,np.newaxis],
                                  c3[...,np.newaxis]], axis = -1)

        if cmdresolution is not None:
            CMDs1 = hist2d_it(c1, magnitudes[...,1], CMDbins1)
            CMDs2 = hist2d_it(c2, magnitudes[...,2], CMDbins2)
            CMDs3 = hist2d_it(c3, magnitudes[...,2], CMDbins3)
            CMDs = CMDs1, CMDs2, CMDs3
        else:
            CMDs = None
    elif len(filters) == 2:
        colours = magnitudes[...,0] - magnitudes[...,1] 

        if cmdresolution is not None:
            if 'F336W' not in filters:
                CMDbin = CMDbins3
            elif 'F475W' not in filters:
                CMDbin = CMDbins2
            elif 'F814W' not in filters:
                CMDbin = CMDbins1
                
            CMDs = hist2d_it(colours, magnitudes[...,1], CMDbin, cmdresolution)
        else:
            CMDs = None
    
    return colours, CMDs
    
        
def hist2d_it(col, mag, CMDbin, N = 64):
    
    if col.ndim > 2:
        B = col.shape[0]
    else:
        B = 1
    
    bins = np.linspace(CMDbin[0], CMDbin[1], N+1), np.linspace(CMDbin[2], CMDbin[3], N+1)
    
    hists2d = np.zeros((B, N, N, 3), np.float32)
    
    # NxN col/mag coordinates!
    col_coords = np.linspace(CMDbin[0], CMDbin[1], N).reshape(1, N).repeat(N, axis=0)
    mag_coords = np.linspace(CMDbin[3], CMDbin[2], N).reshape(N, 1).repeat(N, axis=1) #CMD is y-axis inverted
    
    for i in range(B):

        if B > 1:
            colcmd = col[i].ravel()
            magcmd = mag[i].ravel()
        else:
            colcmd = col.ravel()
            magcmd = mag.ravel()

        C, _, _ = np.histogram2d(colcmd, magcmd, bins = bins)
        
        hists2d[i,...,0] = np.log1p(C.T) #invert y-axis to match CMD coordinates
        hists2d[i,...,1] = col_coords
        hists2d[i,...,2] = mag_coords
    
    if B > 1:
        return hists2d
    else:
        return hists2d[0]
    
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

# Unit conversion functions

# -- For Luminosity -- #
def distance_modulus(d):
    return 5 - 5*np.log10(d*1000) #distance in pc

def m2L(m, d, f): 
    M = m + distance_modulus(d)
    L = 10 ** (-0.4 * (M - MAGS_ST[f])) #mags[f]    
    return L

def L2m(L, d, f):        
    M = -2.5*np.log10(L) + MAGS_ST[f]
    m = M - distance_modulus(d)
    return m

# -- For flux density -- #

def ergs2lsun():
    return (u.erg/u.s/u.cm**2).to(u.Lsun/u.kpc**2)

def lsun2ergs():
    return (u.Lsun/u.kpc**2).to(u.erg/u.s/u.cm**2)

def lsun2mags(img,photzpt):
    img_ergs = img*lsun2ergs()
    return  -2.5*np.log10(img_ergs) + photzpt

def ergs2mags(img,photzpt):    
    return  -2.5*np.log10(img) + photzpt

def mags2ergs(img, photzpt):
    F = 10**(-0.4*(img - photzpt)) #ergs/cm2/s/Å
    return F

def mags2lsun(img, photzpt):
    F = mags2ergs(img,photzpt) * ergs2lsun() #lsun/kpc2/Å
    return F

# -- To get flux -- #
def flux_density2flux(img,photbw):
    return img * photbw

# CPS to other quantities

def cps2mags(img, photflams, photzpt):    

    if img.ndim >= 3:
        if img.shape[0] == img.shape[1] and img.ndim == 3:
            B = 1
        else:
            B = img.shape[0]                 
    else:
        B = 1
    
    if photflams.ndim > 1:
        N = photflams.shape[-1]   
    else:
        N = photflams.shape[0]

    mags = np.zeros_like(img)

    for i in range(N):

        if B > 1:
            if img[...,i].ndim == 3:
                photf   = photflams[:,i][:, np.newaxis, np.newaxis]
                zpt     = photzpt[:,i][:, np.newaxis, np.newaxis]
            elif img[...,i].ndim == 2:
                photf   = photflams[:,i][:, np.newaxis]
                zpt     = photzpt[:,i][:, np.newaxis]      
            elif img[...,i].ndim == 1:
                photf   = photflams[:,i]
                zpt     = photzpt[:,i]    
        else:
            if photflams.ndim == 2:
                photf   = photflams[:,i]
                zpt     = photzpt[:,i]
            else:
                photf   = photflams[i]
                zpt     = photzpt[i]
                                    
        flux = img[...,i] * photf # [electron/s] * [erg / cm^2 / s / (electron/s) / Å]                    
        mags[...,i] = ergs2mags(flux, zpt)
    
    return mags

def mags2cps(img, photflams, photzpt):    

    if img.ndim >= 3:
        if img.shape[0] == img.shape[1] and img.ndim == 3:
            B = 1
        else:
            B = img.shape[0]                 
    else:
        B = 1

        
    if photflams.ndim > 1:
        N = photflams.shape[-1]
    else:
        N = photflams.shape[0]

    #Flux density!!
    cps = np.zeros_like(img)

    for i in range(N):

        if B > 1:
            if img[...,i].ndim == 3:
                photf   = photflams[:,i][:, np.newaxis, np.newaxis]
                zpt     = photzpt[:,i][:, np.newaxis, np.newaxis]
            elif img[...,i].ndim == 2:
                photf   = photflams[:,i][:, np.newaxis]
                zpt     = photzpt[:,i][:, np.newaxis]      
            elif img[...,i].ndim == 1:
                photf   = photflams[:,i]
                zpt     = photzpt[:,i]
        else:
            if photflams.ndim == 2:
                photf   = photflams[:,i]
                zpt     = photzpt[:,i]
            else:
                photf   = photflams[i]
                zpt     = photzpt[i]
        
        flux = mags2ergs(img[...,i], zpt) #flux_density                
        flux /= photf # [erg/cm^2/s/Å] * [erg / cm^2 / s / (electron/s) / Å]^-1                
        cps[...,i] = flux
    
    return cps


def rotated_ellipse(x, a, b, theta): #Perplexity's implementation
    cos_theta = np.cos(theta)
    sin_theta = np.sin(theta)
    xc = x[0]
    yc = x[1]
    xct = xc * cos_theta + yc * sin_theta
    yct = -xc * sin_theta + yc * cos_theta
    return ((xct / a) ** 2 + (yct / b) ** 2) - 1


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

def get_mass_profile(M, center):
    rhalf   = get_half_mass_radius(M, center)
    r_flat  = get_half_mass_radius.r_flat
    M_flat  = get_half_mass_radius.M_flat
    M_cums  = get_half_mass_radius.M_cums
    return rhalf, r_flat, M_flat, M_cums