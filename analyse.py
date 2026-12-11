import os, glob

import numpy as np

import matplotlib.pyplot as plt
import matplotlib as mpl
import matplotlib.gridspec as gridspec
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

from pandas import read_csv, DataFrame

from astropy.table import Table
import astropy.units as u
from astropy.coordinates import SkyCoord

from helpers.analysis import display_real_mosaic_prediction, display_real_mosaic_prediction_rgb, fit_rgb_scaler

plt.style.use("helpers/aas_style.mplstyle")

filters = (
    'F336W', 
    'F475W', 
    'F814W'
)
models  = 'pidoc3', 'pidoc2'            # π-DOC model(s)
extra   = '_extinction', '_extinction'  # file identifier

bas_dir = lambda m: f'data/outputs/{m}/M31/'
out_dir = lambda m: f'data/outputs/{m}/Figures/'

#Load the predictions
if isinstance(models, (tuple, list)):
    model_list = list(models)

    if len(model_list) == 0:
        raise ValueError('models is empty; provide at least one model name')

    # Load first model as the reference (keeps all values except Name on overlaps).
    model0 = model_list[0]
    extra0 = extra if isinstance(extra, str) else extra[0]
    try:
        df = read_csv(bas_dir(model0) + f'pidoc_predictions{extra0}.csv').drop_duplicates()
        myGCs = Table.from_pandas(df)
        imGCs = np.load(bas_dir(model0) + f'pidoc_predictions{extra0}.npy')
        del df
        
        if 'Name' not in myGCs.colnames:
            raise ValueError("Column 'Name' must exist in myGCs")
        exist = True

    except FileNotFoundError:
        print('No predictions for real GCs found')
        exist = False
        pass

    if exist:
        # Round RA/Dec to avoid floating-point tiny mismatches.
        key_precision = 8
        existing_index = {
            (round(float(ra), key_precision), round(float(dec), key_precision)): i
            for i, (ra, dec) in enumerate(zip(myGCs['Ra'], myGCs['Dec']))
        }

    for model in model_list[1:]:
        extra2 = extra if isinstance(extra, str) else extra[1]
        df2 = read_csv(bas_dir(model) + f'pidoc_predictions{extra2}.csv')
        tbl2 = Table.from_pandas(df2)
        arr2 = np.load(bas_dir(model) + f'pidoc_predictions{extra2}.npy')
        del df2
        
        if len(tbl2) != len(arr2):
            raise ValueError(
                f'Length mismatch for {model}: table has {len(tbl2)} rows, '
                f'image array has {len(arr2)} entries'
            )

        new_rows = []
        new_images = []

        for i in range(len(tbl2)):
            key = (
                round(float(tbl2['Ra'][i]), key_precision),
                round(float(tbl2['Dec'][i]), key_precision),
            )

            if key in existing_index:
                # Keep model-1 values, but overwrite Name from later model.
                myGCs['Name'][existing_index[key]] = tbl2['Name'][i]
            else:                
                new_rows.append(tbl2[i])
                new_images.append(arr2[i])


        for row in new_rows:
            myGCs.add_row(row)

        if len(new_images):
            imGCs = np.concatenate([imGCs, np.asarray(new_images)], axis=0)

        # Rebuild index after appending so subsequent models can match new entries too.
        existing_index = {
            (round(float(ra), key_precision), round(float(dec), key_precision)): i
            for i, (ra, dec) in enumerate(zip(myGCs['Ra'], myGCs['Dec']))
        }

    model = model_list[0]
else:
    model = models
    try:
        df = read_csv(bas_dir(model) + f'pidoc_predictions{extra}.csv')
        myGCs = Table.from_pandas(df)
        imGCs = np.load(bas_dir(model) + f'pidoc_predictions{extra}.npy')
        del df
        exist = True
    except FileNotFoundError:
        print('No predictions for real GCs found')
        exist = False
        pass

if exist:
    for i,gc in enumerate(myGCs):
        myGCs['Name'][i] = gc['Name'].replace('Bol ', 'B')

    myGCs['P_a'] = (np.degrees(myGCs['P_a']) + 180) % 180
    if np.isin('P_a_sigma', myGCs.keys()):
        myGCs['P_a_sigma'] = np.degrees(myGCs['P_a_sigma'])

if exist:
    nonchanged_GCs = myGCs.copy()
    nonchanged_img = imGCs.copy()


# Selection of GCs
GCs_to_use = read_csv(f'data/inputs/M31/PHAT+PHAST/GCs.csv')
GCs_to_use['f_C09'] = GCs_to_use['f_C09'].fillna('NaN')
valid_objects = ['old', 'interm', 'cluster', 'NaN', 'young']

#GCs_to_use = GCs_to_use[GCs_to_use['f_C09_clean'].isin(valid_objects)]

# Table A and B must have columns "Ra" and "Dec" in degrees
cA = SkyCoord(ra=nonchanged_GCs["Ra"], dec=nonchanged_GCs["Dec"], unit = 'deg')
cB = SkyCoord(ra=GCs_to_use["Ra"], dec=GCs_to_use["Dec"], unit = 'deg')

# For each object in A, find nearest in B
idxB, sep2d, _ = cA.match_to_catalog_sky(cB)

max_sep = 1.0 * u.arcsec
good = sep2d < max_sep

# Matched subsets
matched_types = GCs_to_use['f_C09'][idxB[good]]

valid_mask = np.isin(matched_types, valid_objects)
myGCs = nonchanged_GCs[good][valid_mask]
imGCs = nonchanged_img[good][valid_mask]

################################################################################################################
# Footprint!
################################################################################################################

mass_range  =   (3.5, 6.4)
age_range   =   (0.0, 14.9)
ell_range   =   (0.0, 0.19)
dis_range   =   (700.0, 900.0)

# Panel definitions: (column_name, title_text, colorbar_label, (vmin, vmax))
panels = [
    ('Mass', 'Mass', r'$\pi$-DOC log$_{10}$(M$_\odot$)', mass_range),
    ('Age',  'Age',  r'$\pi$-DOC Age [Gyr]', age_range),
    ('Ell',  'Ellipticity',  r'$\pi$-DOC Ellipticity', ell_range),
    ('Dis',  'Distance',  r'$\pi$-DOC Distance [kpc]', dis_range),
]

symbols = myGCs['L_F336W'] != 0 # PHAST does not include F336W passband!
cmap = 'magma' ; fs = 16; s = 24 ; alpha = 1 ; edgecols = 'k'

fig, axs = plt.subplots(1, 4, figsize=(17, 4.3), sharex=True, sharey=True, constrained_layout=True)

# Optional symbol split
use_symbols = symbols is not None
if use_symbols:
    symbols = np.asarray(symbols, dtype=bool)
    if len(symbols) != len(myGCs):
        raise ValueError('symbols must have same length as myGCs')
    m1 = symbols
    m2 = ~symbols if not np.all(symbols) else m1

for i,(ax, (col, title, cblab, vr)) in enumerate(zip(axs, panels)):
    norm = plt.Normalize(vmin=vr[0], vmax=vr[1])
    cvals = np.asarray(myGCs[col])

    if use_symbols:
        # First subset: default marker
        ax.scatter(
            myGCs['Ra'][m1], myGCs['Dec'][m1],
            c=cvals[m1], cmap=cmap, norm=norm,
            alpha=alpha, s=s, edgecolors=edgecols
        )
        # Second subset: triangle marker, same style otherwise
        scat = ax.scatter(
            myGCs['Ra'][m2], myGCs['Dec'][m2],
            c=cvals[m2], cmap=cmap, norm=norm,
            alpha=alpha, s=1.8*s, edgecolors=edgecols, marker='^'
        )
    else:
        scat = ax.scatter(
            myGCs['Ra'], myGCs['Dec'],
            c=cvals, cmap=cmap, norm=norm,
            alpha=alpha, s=s, edgecolors=edgecols,fontsize=fs
        )

    # M31 center
    if not i:
        ax.scatter(10.6846, 41.2693, c='black', marker='x', s=150, zorder=5,label='Centre of M31')
    else:
        ax.scatter(10.6846, 41.2693, c='black', marker='x', s=150, zorder=5)

    ax.set_title(title,fontsize=fs)
    ax.grid(linestyle=(0, (5, 10)))
    ax.set_xlabel('R.A. [deg]',fontsize=fs)

    cbar = fig.colorbar(scat, ax=ax, pad=0.01, fraction=0.046)    
    cbar.ax.tick_params(labelsize=fs)
    cbar.set_label(cblab,fontsize=fs)
    
axs[0].set_ylabel('Dec [deg]',fontsize=fs)

plt.gca().invert_xaxis()
if use_symbols:
    axs[0].scatter([], [], c='k', edgecolors='k', s=s, label='PHAT')
    axs[0].scatter([], [], c='k', edgecolors='k', s=s, marker='^', label='PHAST')
axs[0].legend(loc='upper right', fontsize=14)
for ax in axs:
    ax.tick_params(labelsize=fs)

os.makedirs(out_dir(model), exist_ok=True)
print(f'Figures are being saved to {out_dir(model)}')
fig.savefig(out_dir(model)+'multi_footprint.pdf', bbox_inches='tight')

################################################################################################################
#Mosaic figure!!
################################################################################################################

title_font      = {'size':'12', 'color' : 'white'}
distance_font   = {'size':'11', 'color' : 'yellow'}
age_font        = {'size':'11', 'color' : 'red'}
ell_font        = {'size':'11', 'color' : 'gold'}
p_a_font        = {'size':'11', 'color' : 'chartreuse'}
mass_font       = {'size':'11', 'color' : 'white'}
mapl_font       = {'size':'11', 'color' : 'white'}



use_passband = 1
fig, fig1, fig2, fig3 = display_real_mosaic_prediction(
        pathimage       = None,
        L_testset       = imGCs[...,use_passband],
        Names           = myGCs['Name'],
        prediction_M    = imGCs[...,-1],
        prediction_B    = imGCs[...,3+use_passband],
        prediction_age  = myGCs['Age'], 
        prediction_dis  = myGCs['Dis'], 
        prediction_ell  = myGCs['Ell'],
        prediction_p_a  = np.deg2rad(myGCs['P_a']),
        #uncertainty_M   = myGCs['Mass_sigma'],         #So small
        #uncertainty_B   = myGCs['L_F814W_sigma'],      #So small
        #uncertainty_age = myGCs['Age_sigma'],
        #uncertainty_dis = myGCs['Dis_sigma'],
        #uncertainty_ell = myGCs['Ell_sigma'],          #So small
        #uncertainty_p_a = myGCs['P_a_sigma'],
        vminL           = 25,
        vmaxL           = 29,
        vminM           = -.5,
        vmaxM           = 2.0,
        start_maps      = np.array([111,50,63,103]),
        #start_maps      = np.where(np.isin(myGCs['Name'], ['B224-G279', 'B225-G280', 'B182-G233', 'B232-G286']))[0], #alternative
        radius          =True,
        mass_profile    =True,
        do_cum_mass     = True,
        factor          = 2.0,
        OOD             = myGCs['Mahalanobis'],
        filters         = ['F336W','F475W','F814W'][use_passband],
        title_font      =title_font,
        distance_font   =distance_font,
        age_font        =age_font,
        ell_font        =ell_font,
        p_a_font        =p_a_font,
        mass_font       =mass_font,
        map_label_font  =mapl_font, 
)


fig.savefig(out_dir(model)+'Mass_mosaic.png', dpi = 600, bbox_inches = 'tight')
fig1.savefig(out_dir(model)+'Full_mosaic.png', dpi = 600, bbox_inches = 'tight')
fig2.savefig(out_dir(model)+'Mags_mosaic.png', dpi = 600, bbox_inches = 'tight')
fig3.savefig(out_dir(model)+'Mass_profiles.pdf', bbox_inches = 'tight') if fig3 is not None else print('No mass profile')

#RGB Mosaic!


rgb_spex    = (45, 99.8, 2, 0.6)
rgb_spex2    = (45, 99.8, 2, 0.6)
L_input = np.where(imGCs[...,3:4] != 0, 10**(-0.4*imGCs[...,:6]), 1e-20)
rgb_scaler = fit_rgb_scaler(L_input, *rgb_spex, weights=(1.1, 0.5, 1.15))
L_input_capped = np.clip(L_input, 10**(-0.4*30), None)
rgb_scaler2 = fit_rgb_scaler(L_input_capped[...,3:], *rgb_spex2, weights=(1.1, 0.5, 1.15))



fig = display_real_mosaic_prediction_rgb(
    pathimage       = None,
    L_testset       = L_input[...,:3],
    Names           = myGCs['Name'],
    prediction_M    = imGCs[...,-1] if True else smoothed_mass,
    prediction_B    = L_input[...,3:6],
    prediction_age  = myGCs['Age'], 
    prediction_dis  = myGCs['Dis'], 
    prediction_ell  = np.clip(myGCs['Ell'], 0, 1),
    prediction_p_a  = myGCs['P_a'],
    #uncertainty_M   = myGCs['Mass_sigma'],         #So small
    #uncertainty_B   = myGCs['L_F814W_sigma'],      #So small
    uncertainty_age = myGCs['Age_sigma'],
    uncertainty_dis = myGCs['Dis_sigma'],
    #uncertainty_ell = myGCs['Ell_sigma'],          #So small
    uncertainty_p_a = myGCs['P_a_sigma'],
    vminM           = -0.3,
    vmaxM           = 2.0,    
    start_maps      = np.array([111,50,63,103]), #0 20 40 80 D_M percentiles!
    #start_maps      = np.where(np.isin(using_data['Name'], ['B386-G322', 'B476-D074', 'B186', 'B206-G257']))[0],
    radius          = True,        
    factor          = 2.0,
    OOD             = myGCs['Mahalanobis'],
    norm            = 'log',
    power           = 10.0,
    rgb_scaler      = rgb_scaler, rgb_scaler2 = rgb_scaler2,
    vmin            = 1e-12, vmax =500,
    title_font      =title_font,
    distance_font   =distance_font,
    age_font        =age_font,
    ell_font        =ell_font,
    p_a_font        =p_a_font,
    mass_font       =mass_font,
    map_label_font  =mapl_font,     
)

fig.savefig(out_dir(model)+'RGB_mosaic.pdf', dpi = 400)
