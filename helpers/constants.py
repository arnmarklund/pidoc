#Constants
import numpy as np

#Vega ZP flux density (erg/s/cm2/Å)
VEGA = {'F336W': 3.30879e-9, 
        'F475W': 5.26539e-9, 
        'F814W': 1.13481e-9}

#Solar magnitude in various bands | vega ZP
MAGS_VEGA = {'F336W' : 5.49,
             'F475W' : 5.19,
             'F814W' : 4.12}

#ZP magnitudes in ST system | Included in background hd5 files
PHOTZPT = {'F336W': -21.09999999999998,
           'F475W': -21.09999999999995, 
           'F814W': -21.09999999999996}

#Solar absolute magnitude in the ST magnitude system
MAGS_ST = {'F336W': 5.582305273639939,
           'F475W': 4.783386587379287,
           'F814W': 5.357058991625983}


#Flux density of Sun in erg/cm2/s/Å
FSUN = {'F336W' : 90.35,
        'F475W' : 188.58,
        'F814W' : 111.18}

#PHAT exposure times
TEXP = {'F336W': 23400., 
        'F475W': 32400., 
        'F814W': 28845.}

# Band width (integrated transmission curve)
BDWD = {'F336W': 101.76429173927818, 
        'F475W': 367.0946800079824, 
        'F814W': 362.96817616577334}

#Bandwidth for real images (PHOTBW header keyword)! Included in background hd5 files
PHOTBW = {'F336W': 158.3991050000003, 
          'F475W': 420.2453299999995, 
          'F814W': 652.3806200000014}


#Index for flux & mass: images and standardisation constant
INDS = {'F336W' : 0,
        'F475W' : 1,
        'F814W' : 2,
        'MASS'  : 3}

# CMD edges in colours (0,1) and magnitudes (2,3)
CMDbins = {
        'F336W-F475W' : (-1.0, 5.0, 22.0, 29.0),
        'F336W-F814W' : (-2.0, 5.0, 22.0, 29.0),
        'F475W-F814W' : (-2.0, 2.0, 22.0, 29.0),
        }

#Mag 31
scaler1 = {
        'bg': np.array([1.6074542e-14, 3.8608023e-14, 3.0609623e-14], dtype=np.float32),
        'hi': np.array([8.9210521e-11, 4.3150769e-10, 3.8584846e-10], dtype=np.float32),
        'w' : np.array([1.1 , 0.5 , 1.15]),
        'g' : np.float64(1.0120856508503515),
        'stretch': 2,
        'gamma': 0.5}
scaler2 = {
        'bg': np.array([3.9810717e-13, 3.9810717e-13, 3.9810717e-13], dtype=np.float32),
        'hi': np.array([1.9904117e-11, 5.3613846e-11, 4.4374067e-11], dtype=np.float32),
        'w': np.array([1.1 , 0.5 , 1.15]),
        'g': np.float64(0.8869925459037572),
        'stretch': 2,
        'gamma': 0.5}        