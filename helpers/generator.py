#Keras data generator

import numpy as np
from scipy.ndimage import gaussian_filter
from keras.utils import Sequence
from pandas import read_csv, DataFrame

from .utils import *
from .constants import *


class DataGenerator(Sequence):

    def __init__(self, 
                 path, 
                 n_samples, 
                 batch_size, 
                 split, 
                 filters, 
                 subresolution      = 300, 
                 cmdresolution      = 64,                  
                 smoothing          = 0,
                 smooth_all         = False,
                 use_extinction     = True,
                 xtra               = '2',
                 cstd               = 1,
                 mocca_force        = 0.0, #fraction of images per batch to be mocca
                 **kwargs):
        super().__init__(**kwargs)

        self.path           = path
        self.n_samples      = n_samples
        self.batch_size     = batch_size
        self.split          = split
        self.filters        = [f.upper() for f in filters]
        self.subresolution  = subresolution
        self.cmdresolution  = cmdresolution
        self.sigma          = smoothing #gaussian smoothing 
        self.smooth_all     = smooth_all

        self.use_extinction = use_extinction        
        self.cstd           = cstd
        self.mocca_force    = mocca_force

        (
            self.img_ids,       #images
            self.back_ids,      #backgrounds
            self.stds_maps,     #standardisation constants            
            )               = load_xtra(self.path, self.split, xtra)

        self.data_length    = len(self.img_ids)

        #Two separate indices to allow individual shuffling
        self.img_indices0   = np.arange(self.data_length) 
        self.back_indices0  = np.arange(self.data_length)

        # validate mocca_force and build list of mocca image indices (those not starting with 'SIM_')
        if self.mocca_force:
            assert 0.0 <= float(self.mocca_force) < 1.0, "mocca_force must be in [0.0, 1.0)"
            mocca_samples   = ['SIM_' not in iid for iid in self.img_ids]
            self.mocca_ids  = self.img_indices0[mocca_samples]
            if len(self.mocca_ids) == 0:
                # no mocca images available -> disable the feature gracefully
                import warnings
                warnings.warn('mocca_force set but no MOCCA-like images found in img_ids; feature disabled')
                self.mocca_force = 0.0
        else:
            self.force_length = None

        self.extract_standardisation()  #standardisation variables end in _stds, standardised data in _std
        self.on_epoch_end()
       
    def __len__(self):
        return int(np.ceil(len(self.img_indices) / self.batch_size))

    def extract_batches(self): #Not needed for keras. Used to test the generator
        for i in range(self.__len__()):
            item = self.__getitem__(i)
            if isinstance(item, tuple) and len(item) == 3:
                X, y, _ = item
            else:
                X, y = item
            yield X[i], y[i]

    def get_full_dataset(self):
        X_batches = []
        y_batches = []
        for i in range(self.__len__()):
            item = self.__getitem__(i)
            if isinstance(item, tuple) and len(item) == 3:
                X, y, _ = item
            else:
                X, y = item

            if isinstance(X, (tuple, list)):            
                X = np.concatenate(
                    [XX if XX.shape[-1] == 1 else XX[..., None] for XX in X],
                    axis=-1
                )

            X_batches.append(X)
            y_batches.append(y)

        X_full = np.concatenate(X_batches, axis=0)
        y_full = np.concatenate(y_batches, axis=0)
        return X_full, y_full

    def on_epoch_end(self): 

        if self.split == 'train':

            if self.n_samples is not None:                        
                self.img_indices = np.random.choice(
                    self.img_indices0, 
                    min(self.n_samples, self.data_length),
                    replace = False)
                self.back_indices = np.random.choice(
                    self.back_indices0, 
                    min(self.n_samples, self.data_length),
                    replace = False)    
            else:
                p1 = np.random.permutation(len(self.img_indices0))
                p2 = np.random.permutation(len(self.img_indices0))

                self.img_indices    = self.img_indices0[p1]
                self.back_indices   = self.back_indices0[p2]                                                      
         
        else:
            if self.n_samples is not None:
                self.img_indices = np.random.choice(
                    self.img_indices0, 
                    min(self.n_samples, self.data_length),
                    replace = False)
                self.back_indices = np.random.choice(
                    self.back_indices0, 
                    min(self.n_samples, self.data_length),
                    replace = False)  
            else:
                self.img_indices    = self.img_indices0
                self.back_indices   = self.back_indices0  
                
    def __getitem__(self, index):

        self.extract_data(index) #--> maps, backgrounds, global values and photflam, photzpt, photbw, extinction

        #Keep only the relevant filters
        lums            = self.maps[..., [INDS[f] for f in self.filters]]
        self.backs      = self.backs[...,[INDS[f] for f in self.filters]]
        if self.smooth_all:
            lums        = gaussian_filter(lums, sigma = (0,self.sigma,self.sigma,0))        
            self.backs  = gaussian_filter(self.backs, sigma = (0,self.sigma,self.sigma,0))        
        
        self.photf      = self.photf[:,[INDS[f] for f in self.filters]]
        self.photzpt    = self.photzpt[:,[INDS[f] for f in self.filters]]
        self.photbw     = self.photbw[:,[INDS[f] for f in self.filters]]
        self.extinction = self.extinction[:,[INDS[f] for f in self.filters]]
        
        #mass
        self.mass   = self.maps[..., 3:4]
        #print('Smoothing mass maps with:', (0,self.sigma,self.sigma,0))
        self.mass   = np.log10(gaussian_filter(self.mass, sigma = (0,self.sigma,self.sigma,0)))   #Smooth the mass maps
        np.nan_to_num(self.mass, False, nan = -6, posinf= -6, neginf=-6)

        #regression component values
        self.age    = self.info[:,0]    #age
        self.dis    = self.info[:,1]    #distance
        self.ell    = self.info[:,2]    #ellipticity
        self.p_a    = self.info[:,3]    #position angle

        # Avoid periodic boundary issues
        self.p_a_cos2 = np.cos(2*self.p_a)
        self.p_a_sin2 = np.sin(2*self.p_a)
                            
        self.clean_mags = lums.copy()
        for i,f in enumerate(self.filters):
            self.clean_mags[...,i] = np.nan_to_num(L2m(self.clean_mags[...,i], self.dis[:,None,None], f), nan = 40, posinf=40, neginf=40)
        
        if self.split != 'test':
            add_backgrounds = np.random.rand(self.batch_size) > 0.10 #10% of images without backgrounds
        else:
            add_backgrounds = np.random.rand(self.batch_size) > 0.00

        #Correct backgrounds for Milky Way extinction
        if self.use_extinction:

            backmag = cps2mags(self.backs, self.photf, self.photzpt)
            
            if len(self.age) > 1:
                backmag -= self.extinction[:,None,None,:]
            else:
                backmag -= self.extinction
            
            self.backs = mags2cps(backmag, self.photf, self.photzpt)
            del backmag

        self.mags = add_noise(
            lums,
            self.dis,
            self.backs, 
            self.photf,             
            self.filters,
            mask        = add_backgrounds.astype(bool),
            photzpt     = self.photzpt)

        np.nan_to_num(self.mags, False, nan = 40, posinf=40, neginf=40) #nans or infs do not 
        
        self.cols, self.CMDs = get_colours(self.mags, self.filters, self.cmdresolution)
        
        self.standardise_data()
                                    
        if self.cmdresolution is not None:          
            if self.cstd == -1:
                X_set = (self.mags_std, *self.CMDs_std) #TODO: Try stacking the three CMDs (and remove the last two channels?)
            else:
                X_set = (self.mags_std, self.cols_std, *self.CMDs_std)
        else:
            if self.cstd == -1:
                X_set = (self.mags_std)
            else:
                X_set = (self.mags_std, self.cols_std)
        
        x_set = tuple(x.astype(np.float32) for x in X_set)

        if len(self.filters) != self.mags_std.shape[-1]:
            raise ValueError(f'Mistmatch in number of filters {len(self.filters)} and inputs {self.mags_std.shape[-1]}')

        y_set = {
            'flux'  : self.clean_mags_std.astype(np.float32),
            'mass'  : self.mass_std.astype(np.float32),
            'age'   : self.age_std.astype(np.float32),
            'dis'   : self.dis_std.astype(np.float32),
            'ell'   : self.ell_std.astype(np.float32),
            'p_a_cos2'   : self.p_a_cos2.astype(np.float32),
            'p_a_sin2'   : self.p_a_sin2.astype(np.float32)
            }

        if True: #TODO: Dont hardcode this | dont punish PA predictions if e~0
            sample_weight = {}        
            for k in y_set:
                weights = np.ones_like(y_set[k]).astype(np.float32)

                if 'p_a' in k:
                    pa_weights = weights.copy()
                    pa_weights[self.ell < 0.01] = 0.0
                    sample_weight[k] = pa_weights
                else:
                    sample_weight[k] = weights

            return x_set, y_set, sample_weight

        return x_set, y_set

    def extract_data(self, index):
        
        start_index = (index * self.batch_size) 
        end_index   = min(start_index + self.batch_size, len(self.img_indices))

        batch_length = end_index - start_index

        self.current_imgs_id = self.img_indices[start_index:end_index]
        self.current_back_id = self.back_indices[start_index:end_index]

        if batch_length < self.batch_size: #Get other random images to fill an incomplete batch
            random_imgs_ids = np.random.choice(self.img_indices, self.batch_size - batch_length, replace=False)
            self.current_imgs_id = np.append(self.current_imgs_id, random_imgs_ids)

            random_back_ids = np.random.choice(self.back_indices, self.batch_size - batch_length, replace=False)
            self.current_back_id = np.append(self.current_back_id, random_back_ids)
        
        if self.mocca_force:
            total_images = len(self.current_imgs_id)
            # round to nearest integer so small fractions have an effect occasionally
            replace_nums = int(round(self.mocca_force * total_images))
            if replace_nums:
                replace_imgs = np.random.choice(total_images, replace_nums, replace=False)

                # if we don't have enough unique mocca ids, allow sampling with replacement
                if len(self.mocca_ids) >= replace_nums:
                    replace_with = np.random.choice(self.mocca_ids, replace_nums, replace=False)
                else:
                    replace_with = np.random.choice(self.mocca_ids, replace_nums, replace=True)

                self.current_imgs_id[replace_imgs] = replace_with

                #print('Mocca force set to', self.mocca_force)
                #print('Images are:', self.img_ids[self.current_imgs_id])
                #print(sum(['SIM_' not in simname for simname in self.img_ids[self.current_imgs_id]]), 'mocca images found out of', len(self.img_ids[self.current_imgs_id]))

        (self.maps, self.backs, self.info, 
         self.photf, self.photzpt, self.photbw, 
         self.extinction)  = load_data(
            self.img_ids[self.current_imgs_id], 
            self.back_ids[self.current_back_id],             
            self.subresolution)
        
        #Augmentation: rotate images by 0,90,180,270 degrees                
        if self.split == 'train':
            rot_maps = np.random.choice(4, self.maps.shape[0])
            for idx, rot in enumerate(rot_maps):
                self.maps[idx] = np.rot90(self.maps[idx], rot, axes=(0,1))  # rotate entire multi-channel image
                   
            rots = rot_maps*(np.pi/2)
            theta_new = self.info[:,3] + rots
            
            # wrap back into (-π/2, +π/2]
            theta_new = ((theta_new + np.pi/2) % np.pi) - np.pi/2
            
            self.info[:,3] = theta_new
            del theta_new


    def extract_standardisation(self): #TODO: Go over all the indices!!!

        self.flux_stds = self.stds_maps[0]
        self.mags_stds = self.stds_maps[1]
        self.cols_stds = self.stds_maps[2]
        self.cmds_stds = self.stds_maps[3]        
            
        self.mass_stds = self.stds_maps[4]
    
        self.age_stds  = self.stds_maps[5]
        self.dis_stds  = self.stds_maps[6]
        self.ell_stds  = self.stds_maps[7]
        self.p_a_stds  = self.stds_maps[8]


    def standardise_data(self):
                
        self.mags_std       = self.mags.copy()
        self.cols_std       = self.cols.copy()
        self.clean_mags_std = self.clean_mags.copy()
        
        #CMDs are lists/tuples either with one entry or three
        self.CMDs_std = []

        self.mass_std = (self.mass - self.mass_stds[0]) / self.mass_stds[1]
        
        self.age_std = (self.age - self.age_stds[0]) / self.age_stds[1]
        self.dis_std = (self.dis - self.dis_stds[0]) / self.dis_stds[1]
        self.ell_std = (self.ell - self.ell_stds[0]) / self.ell_stds[1]
        #self.p_a_std = (self.p_a - self.p_a_stds[0]) / self.p_a_stds[1]


        #Each passband is standardised the same way -- only subtracting the mean
        self.mags_std       = (self.mags - self.mags_stds[0])
        self.clean_mags_std = (self.clean_mags - self.mags_stds[0])
        #if self.cstd == 1:
            #self.cols_std       = (self.cols - np.mean(self.cols_stds[0])) / self.cols_stds[1]

            
        if len(self.filters) == 3:
            for i,f in enumerate(self.filters):
                if self.cmdresolution is not None:
                    cmd_2std        = self.CMDs[i].copy()
                    
                    cmd_2std[...,0] = (cmd_2std[...,0] - self.cmds_stds[0]) / self.cmds_stds[1] # Global standardisation
                    #if self.cstd == 1:
                        #cmd_2std[...,1] = (cmd_2std[...,1] - self.cols_stds[0]) / self.cols_stds[1] # Colours are unstandardised
                    cmd_2std[...,2] = cmd_2std[...,2] - self.mags_stds[0]              # Same values as mags
                                        
                    self.CMDs_std.append(cmd_2std)

        elif len(self.filters) == 2: #only 1 colour image and 1 CMD!
            if self.cmdresolution is not None:
                cmd_2std        = self.CMDs.copy()
                cmd_2std[...,0] = (cmd_2std[...,0] - self.cmds_stds[0]) / self.cmds_stds[1]
                #if self.cstd == 1:
                    #cmd_2std[...,1] = (cmd_2std[...,1] - self.cols_stds[0]) / self.cols_stds[1]
                cmd_2std[...,2] = cmd_2std[...,2] - self.mags_stds[0]
                self.CMDs_std.append(cmd_2std)   



class RealData: #Load real images, (un)standardise!
    def __init__(
        self,
        path,                 
        filters, 
        subresolution = 300, 
        cmdresolution = 64,        
        smoothing = 0,
        smooth_all = False,
        cstd = 1,
        **kwargs):
        
        self.path           = path        
        self.filters        = [f.upper() for f in filters]
        self.subresolution  = subresolution
        self.cmdresolution  = cmdresolution        
        self.sigma          = smoothing #use gaussian smoothing ??
        self.smooth_all     = smooth_all
        self.std_col        = cstd
        xtra                = kwargs.get('xtra', '_slim')
        self.stds_maps      = np.loadtxt(os.path.join(path, f'standardisation/standardisation{xtra}.txt'))        

        realGC_path = kwargs.get('GCpath', '/home2020/home/observatoire/marklund/pidoc/NewDataset/')

        #Load images -- we could move this to path?
        images          = np.load(os.path.join(realGC_path,'GCs.npy'))
        df              = read_csv(os.path.join(realGC_path,'GCs.csv'))
        self.photflams  = df[[f'PHOTFLAM_{f}' for f in self.filters]].to_numpy()        
        self.photzpts   = np.zeros_like(self.photflams)
        for i,f in enumerate(self.filters):
            self.photzpts[...,i] = PHOTZPT[f]
        
        images          = images[...,[INDS[f] for f in self.filters]]
        self.myGCs      = df

        use_extinction = kwargs.get('use_extinction', False)

        if use_extinction:
            A_lambdas = read_csv(os.path.join(realGC_path, 'MW_extinction_table.csv'))
            #A_lambdas = read_csv('/home2020/home/observatoire/marklund/pidoc/NewDataset/Usher24_extinction_table.csv')            
            selected_GCs = np.isin(self.myGCs['Name'], A_lambdas['Name'])
                        
            self.myGCs  = self.myGCs[selected_GCs].reset_index(drop=True)            
            matched_GC_names, index = np.unique(self.myGCs['Name'].values, return_index=True)

            self.myGCs      = self.myGCs.loc[index]
            images          = images[selected_GCs][index]
            self.photflams  = self.photflams[selected_GCs][index]
            self.photzpts   = self.photzpts[selected_GCs][index]

            #Order A_lambdas according to myGCs:            
            A_lambdas = A_lambdas.set_index('Name').reindex(matched_GC_names).reset_index()
            extinctions = {f:A_lambdas[f'A_{f}'] for f in self.filters}                        
        else:
            extinctions = None

        if self.smooth_all:
            images = gaussian_filter(images, sigma=(0,self.sigma,self.sigma,0))

        self.Nimgs = len(images)

        self.GC_mags = cps2mags(images, self.photflams, self.photzpts)

        if extinctions is not None:
            for i,f in enumerate(self.filters):              
                print(np.asarray(extinctions[f]))  
                self.GC_mags[...,i] -= np.asarray(extinctions[f])[:,None,None]

        self.GC_cols, self.GC_cmds = get_colours(self.GC_mags, self.filters, self.cmdresolution)
        
        if len(self.filters) == 3:
            (self.GC_cmd1, self.GC_cmd2, self.GC_cmd3) = self.GC_cmds
        else:
            self.GC_cmd1 = self.GC_cmds
            if isinstance(self.GC_cmd1, list) or isinstance(self.GC_cmd1, tuple):
                self.GC_cmd1 = self.GC_cmd1[0]  #Only one CMD
                
        #self.extract_standardisation_real()        #...optuna
        self.extract_standardisation_synthetic()    #...optuna2
        self.standardise_data()                     #CMDs_std should be a list
                
        if self.cmdresolution is not None:
            if self.std_col == -1:
                X_set = (self.GC_mags_std, *self.CMDs_std)
            else:
                X_set = (self.GC_mags_std, self.GC_cols_std, *self.CMDs_std)
        else:
            if self.std_col == -1:
                X_set = (self.GC_mags_std, self.GC_cols_std)
            else:
                X_set = (self.GC_mags_std)
        
        self.x_set = tuple(x.astype(np.float32) for x in X_set)        

    def extract_standardisation_synthetic(self): 

        #self.flux_stds = self.stds_maps[[INDS[f] for f in self.filters]].astype(np.float32)
        self.mags_stds = self.stds_maps[1].astype(np.float32)
        self.cols_stds = self.stds_maps[2].astype(np.float32)
        self.cmds_stds = self.stds_maps[3].astype(np.float32)
            
        self.mass_stds = self.stds_maps[4].astype(np.float32)
    
        self.age_stds  = self.stds_maps[5].astype(np.float32)
        self.dis_stds  = self.stds_maps[6].astype(np.float32)
        self.ell_stds  = self.stds_maps[7].astype(np.float32)
        self.p_a_stds  = self.stds_maps[8].astype(np.float32)

    def standardise_data(self): #TODO: Update this consistently with with normal generator

        self.GC_mags_std = self.GC_mags.copy()
        self.GC_cols_std = self.GC_cols.copy()
        self.GC_cmd1_std = self.GC_cmd1.copy()
    
        self.GC_mags_std = (self.GC_mags - self.mags_stds[0]) #/ self.mags_stds[i,1]

        if len(self.filters) == 3:
            
            if self.cmdresolution is not None:
                self.GC_cmd2_std = self.GC_cmd2.copy()
                self.GC_cmd3_std = self.GC_cmd3.copy()

                self.GC_cmd1_std[...,0] = (self.GC_cmd1[...,0] - self.cmds_stds[0]) / self.cmds_stds[1]
                #self.GC_cmd1_std[...,1] = (self.GC_cmd1[...,1] - self.cols_stds[0,0]) / self.cols_stds[0,1]
                self.GC_cmd1_std[...,2] = (self.GC_cmd1[...,2] - self.mags_stds[0]) #/ self.mags_stds[1,1] #F475W
                
                self.GC_cmd2_std[...,0] = (self.GC_cmd2[...,0] - self.cmds_stds[0]) / self.cmds_stds[1]
                #self.GC_cmd2_std[...,1] = (self.GC_cmd2[...,1] - self.cols_stds[1,0]) / self.cols_stds[1,1]
                self.GC_cmd2_std[...,2] = (self.GC_cmd2[...,2] - self.mags_stds[0]) #/ self.mags_stds[2,1] #F814W
                
                self.GC_cmd3_std[...,0] = (self.GC_cmd3[...,0] - self.cmds_stds[0]) / self.cmds_stds[1]
                #self.GC_cmd3_std[...,1] = (self.GC_cmd3[...,1] - self.cols_stds[2,0]) / self.cols_stds[2,1]
                self.GC_cmd3_std[...,2] = (self.GC_cmd3[...,2] - self.mags_stds[0]) #/ self.mags_stds[2,1] #F814W

                self.CMDs_std = [self.GC_cmd1_std, self.GC_cmd2_std, self.GC_cmd3_std]
            else:
                self.CMDs_std = None
                        
            #self.GC_cols_std = (self.GC_cols - self.cols_stds[0]) / self.cols_stds[1]

        elif len(self.filters) == 2:
            if self.cmdresolution is not None:
                self.GC_cmd1_std[...,0] = (self.GC_cmd1[...,0] - self.cmds_stds[0]) / self.cmds_stds[1]
                #self.GC_cmd1_std[...,1] = (self.GC_cmd1[...,1] - self.cols_stds[0]) / self.cols_stds[1]            
                self.GC_cmd1_std[...,2] = (self.GC_cmd1[...,2] - self.mags_stds[0]) #/ self.mags_stds[-1,1]
                
                self.CMDs_std = [self.GC_cmd1_std]
            else:
                self.CMDs_std = None

            #self.GC_cols_std        = (self.GC_cols - self.cols_stds[0]) / self.cols_stds[1]

