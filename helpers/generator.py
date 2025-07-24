import os
os.environ["KERAS_BACKEND"] = "tensorflow"
import gc

import numpy as np

import tensorflow as tf
from keras.utils import Sequence
from scipy.ndimage import gaussian_filter

from .utils import noise_the_GC, load_data_chunk, hist2d_it, load_complementary_data, Lsun2ergs


# Useful Constants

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

#For the final real GC images, remember to transform into Lsun/kpc2!

class DataGeneratorWrapper():

    def __init__(self,
                 path,
                 indices,
                 batch_size,
                 filters,
                 split,
                 back,
                 trans,
                 phot,
                 back_indices,
                 subresolution,
                 cmdresolution,
                 version,
                 smoothing,
                 standardise,
                 standardise_dage,
                 std_col,
                 ):
        
        self.random_threshold = 0       #For switching noised cluster images to clean or no clusters

        self.path           = path
        self.indices        = indices
        self.batch_size     = batch_size
        self.filters        = [f.upper() for f in filters]
        self.filter1        = self.filters[0]
        self.filter2        = self.filters[1]
        if len(self.filters) == 3:
            self.filter3    = self.filters[2]
        else:
            self.filter3    = None

        self.split          = split
        self.back           = back
        self.trans          = trans
        self.phot           = phot
        self.back_indices   = back_indices
        self.subresolution  = subresolution
        self.cmdresolution  = cmdresolution
        self.version        = version.upper()
        self.smoothing      = smoothing
        self.std_col        = std_col

        self.lum_stds1      = standardise[inds[self.filter1]]
        self.lum_stds2      = standardise[inds[self.filter2]]

        self.mag_stds1      = standardise[inds[self.filter1]+7]
        self.mag_stds2      = standardise[inds[self.filter2]+7]

        self.mass_stds      = standardise[3]

        if self.filter3 is not None:
            self.lum_stds3  = standardise[inds[self.filter3]]
            self.mag_stds3  = standardise[inds[self.filter3]+7]

        if standardise_dage is not None:
            self.age_stds   = standardise_dage[0]
            self.dis_stds   = standardise_dage[1]


        if self.cmdresolution is not None:
            if self.cmdresolution == 64:
                move_index  = 0
            elif self.cmdresolution == 128:
                move_index  = 3
            elif self.cmdresolution == 256:
                move_index  = 6
            else:
                raise ValueError('CMD resolution needs to be either 64, 128 or 256 but is:', self.cmdresolution)

            if self.filter3 is not None:
                #F336W - F475W
                self.col_stds1  = standardise[4]
                self.CMD_stds1  = standardise[10+move_index] 
                self.CMDbins1   = (-1.5, 2.0, 19.0, 28.0)    

                #F336W - F814W
                self.col_stds2  = standardise[5]
                self.CMD_stds2  = standardise[11+move_index] 
                self.CMDbins2   = (0.0, 4.0, 18.0, 25.0)    
                
                #F475W - F814W
                self.col_stds3  = standardise[6]
                self.CMD_stds3  = standardise[12+move_index]
                self.CMDbins3   = (0.0, 4.0, 19.0, 28.0)    

            else:
                if 'F336W' not in self.filters:
                    self.col_stds1  = standardise[6]                
                    self.CMD_stds1  = standardise[12+move_index]
                    self.CMDbins1   = (0.0, 4.0, 19.0, 28.0)  

                elif 'F475W' not in self.filters:
                    self.col_stds1  = standardise[5]
                    self.CMD_stds1  = standardise[11+move_index] 
                    self.CMDbins1   = (0.0, 4.0, 18.0, 25.0)    

                elif 'F814W' not in self.filters:
                    self.col_stds1  = standardise[4]                    
                    self.CMD_stds1  = standardise[10+move_index] 
                    self.CMDbins1   = (-1.5, 2.0, 19.0, 28.0)    
                
                else:
                    raise ValueError('Somethings real fishy')

        else:

            if 'F336W' not in self.filters:
                self.col_stds1  = standardise[6]     
                if self.cmdresolution is not None:           
                    self.CMD_stds1  = standardise[12+move_index]
                    self.CMDbins1   = (0.0, 4.0, 19.0, 28.0)  

            elif 'F475W' not in self.filters:
                self.col_stds1  = standardise[5]
                if self.cmdresolution is not None:    
                    self.CMD_stds1  = standardise[11+move_index] 
                    self.CMDbins1   = (0.0, 4.0, 18.0, 25.0)    

            elif 'F814W' not in self.filters:
                self.col_stds1  = standardise[4]                    
                if self.cmdresolution is not None:    
                    self.CMD_stds1  = standardise[10+move_index] 
                    self.CMDbins1   = (-1.5, 2.0, 19.0, 28.0)    
            
            else:
                raise ValueError('Somethings real fishy')
        
        if self.split != 'test':
            self._set_epoch_indices()
        else:
            self.shuffled = self.indices


    def __iter__(self):
        nbatches = range(0, int(np.ceil(len(self.shuffled) / self.batch_size)))
        for i in nbatches:
            batch_idxs = self.shuffled[i*self.batch_size:(i+1)*self.batch_size]
            X, y = self._load_batch(batch_idxs)
            yield X, y

    def _set_epoch_indices(self):
        self.shuffled = np.random.permutation(self.indices)
        #TODO: shuffle back_indices as well? 
        # Do we need to correct photflam values as well in that case?
        

    def get_full_data(self):
        batches = list(self)
        x_batches, y_batches = zip(*batches)


        if 'CNN' in self.version:            
            if self.cmdresolution is not None:
                if self.filter3 is not None:

                    if any([cmd in self.version for cmd in ['CMD12', 'CMD13', 'CMD23']]):
                        x1_batches, x2_batches = zip(*x_batches)

                        x1_set  = np.concatenate(x1_batches, axis=0)
                        x2_set  = np.concatenate(x2_batches, axis=0)                        
                        x_set   = x1_set, x2_set

                    else:
                        x1_batches, x2_batches, x3_batches = zip(*x_batches)

                        x1_set  = np.concatenate(x1_batches, axis=0)
                        x2_set  = np.concatenate(x2_batches, axis=0)
                        x3_set  = np.concatenate(x3_batches, axis=0)
                        x_set   = x1_set, x2_set, x3_set
            else:
                x1_batches, x2_batches = zip(*x_batches)

                x1_set  = np.concatenate(x1_batches, axis=0)
                x2_set  = np.concatenate(x2_batches, axis=0)                        
                x_set   = x1_set, x2_set
    
        elif 'CED' in self.version:
            if self.cmdresolution is not None:
                if self.filter3 is not None:
                    if any([cmd in self.version for cmd in ['CMD12', 'CMD13', 'CMD23']]):
                        raise NotImplementedError()
                    else:
                        raise NotImplementedError()
                else:
                    x1_batches, x2_batches, x3_batches = zip(*x_batches)
                    x1_set  = np.concatenate(x1_batches, axis=0)
                    x2_set  = np.concatenate(x2_batches, axis=0)
                    x3_set  = np.concatenate(x2_batches, axis=0)
                    x_set   = x1_set, x2_set, x3_set
            else:
                x1_batches, x2_batches = zip(*x_batches)
                x1_set  = np.concatenate(x1_batches, axis=0)
                x2_set  = np.concatenate(x2_batches, axis=0)
                x_set   = x1_set, x2_set

        y_set = np.concatenate(y_batches, axis=0)
        return x_set, y_set

    def _load_batch(self, batch_idxs): 
        #Possible to define different batch loading functions here 
        #remember to also update get_output_signature at the bottom of this file
        if 'CNN' in self.version:
            if self.filter3 is not None:
                return self._load_batch_CMDs(batch_idxs)
            else:
                return self._load_batch_CMD(batch_idxs)
        elif 'CED' in self.version:
            if self.filter3 is not None:
                raise NotImplementedError('Come back later')
            else:
                return self._load_batch_CED(batch_idxs)
                

    def _load_batch_CMD(self, batch_idxs): #Single CMD

        lums, dage = load_data_chunk(
            batch_idxs,
            self.path,
            self.split,
            len(self.indices),
            self.filters,
            self.subresolution,
            self.version
            )

        background  = self.back[self.back_indices[batch_idxs]]
        PHOTFLAMS   = self.phot[batch_idxs]

        no_cluster      = np.array([False]*len(lums))
        clean_cluster   = np.array([False]*len(lums))

        lums, lums_cps = noise_the_GC((no_cluster, clean_cluster), 
                                      np.power(10,lums), 
                                      background,
                                      self.trans, 
                                      PHOTFLAMS, 
                                      filters = self.filters)
        
        del lums
        
        lums_cps    = np.where(lums_cps <= 0, 
                               np.min(lums_cps[lums_cps > 0]), 
                               lums_cps) 

        if self.smoothing:
            for i in range(len(self.filters)):
                lums_cps[...,i] = np.log10(gaussian_filter(np.power(10,lums_cps[...,i]), (0,4,4)))


        mag1 = mags[self.filter1]-2.5*np.log10(lums_cps[...,0]/vega[self.filter1])
        mag2 = mags[self.filter2]-2.5*np.log10(lums_cps[...,1]/vega[self.filter2])
        cols =  mag1 - mag2
        del lums_cps
        
        
        CMDs            = hist2d_it(cols, mag2, self.CMDbins1, self.cmdresolution) #F336W - F475W
        CMD_std         = CMDs.copy()
        
        CMD_std[...,0]  = (CMDs[...,0] - self.CMD_stds1[0]) / self.CMD_stds1[1]     #Counts        
        if self.std_col:
            CMD_std[...,1]  = (CMDs[...,1] - self.col_stds1[0]) / self.col_stds1[1]     #Colours
        else:
            CMD_std[...,1] = CMDs[...,1].copy()
        CMD_std[...,2]  = (CMDs[...,2] - self.mag_stds2[0]) / self.mag_stds2[1]     #Magnitudes
        
        dage_std        = dage.copy()
        dage_std[:,0]   = (dage[:,0] - self.age_stds[0]) / self.age_stds[1]         #age
        dage_std[:,1]   = (dage[:,1] - self.dis_stds[0]) / self.dis_stds[1]         #distance

        del dage
        gc.collect()

        return CMD_std.astype(np.float32), dage_std.astype(np.float32)


    def _load_batch_CMDs(self, batch_idxs): #Multiple CMDs
        lums, dage = load_data_chunk(
            batch_idxs,
            self.path,
            self.split,
            len(self.indices),
            self.filters,
            self.subresolution,
            self.version
            )

        background  = self.back[self.back_indices[batch_idxs]]
        PHOTFLAMS   = self.phot[batch_idxs]

        no_cluster      = np.array([False]*len(lums))
        clean_cluster   = np.array([False]*len(lums))

        lums, lums_cps = noise_the_GC((no_cluster, clean_cluster), 
                                      np.power(10,lums), 
                                      background,
                                      self.trans, 
                                      PHOTFLAMS, 
                                      filters = self.filters)
        
        del lums
        
        lums_cps    = np.where(lums_cps <= 0, 
                               np.min(lums_cps[lums_cps > 0]), 
                               lums_cps) 

        if self.smoothing:
            for i in range(len(self.filters)):
                lums_cps[...,i] = np.log10(gaussian_filter(np.power(10,lums_cps[...,i]), (0,4,4)))
                

        magF336W = mags[self.filter1]-2.5*np.log10(lums_cps[...,0]/vega[self.filter1])
        magF475W = mags[self.filter2]-2.5*np.log10(lums_cps[...,1]/vega[self.filter2])
        magF814W = mags[self.filter3]-2.5*np.log10(lums_cps[...,2]/vega[self.filter3])
        cols1    = magF336W - magF475W
        cols2    = magF336W - magF814W
        cols3    = magF475W - magF814W
        del lums_cps

        CMDs1 = hist2d_it(cols1, magF475W, self.CMDbins1, self.cmdresolution) #F336W - F475W
        CMDs2 = hist2d_it(cols2, magF814W, self.CMDbins2, self.cmdresolution) #F336W - F814W
        CMDs3 = hist2d_it(cols3, magF814W, self.CMDbins3, self.cmdresolution) #F475W - F814W

        CMDs1_std = CMDs1.copy()
        CMDs2_std = CMDs2.copy()
        CMDs3_std = CMDs3.copy()

        #F336W - F475W
        CMDs1_std[...,0]    = (CMDs1[...,0] - self.CMD_stds1[0]) / self.CMD_stds1[1] #Counts
        if self.std_col:
            CMDs1_std[...,1]    = (CMDs1[...,1] - self.col_stds1[0]) / self.col_stds1[1] #Colours
        else:
            CMDs1_std[...,1]    = CMDs1[...,1].copy()
        CMDs1_std[...,2]    = (CMDs1[...,2] - self.mag_stds2[0]) / self.mag_stds2[1] #Magnitudes
        
        #F336W - F814W
        CMDs2_std[...,0]    = (CMDs2[...,0] - self.CMD_stds2[0]) / self.CMD_stds2[1] #Counts
        if self.std_col:
            CMDs2_std[...,1]    = (CMDs2[...,1] - self.col_stds2[0]) / self.col_stds2[1] #Colours
        else:
            CMDs2_std[...,1]    = CMDs2[...,1].copy()
        CMDs2_std[...,2]    = (CMDs2[...,2] - self.mag_stds3[0]) / self.mag_stds3[1] #Magnitudes
        
        #F475W - F814W
        CMDs3_std[...,0]    = (CMDs3[...,0] - self.CMD_stds3[0]) / self.CMD_stds3[1] #Counts
        if self.std_col:
            CMDs3_std[...,1]    = (CMDs3[...,1] - self.col_stds3[0]) / self.col_stds3[1] #Colours
        else:
            CMDs3_std[...,1]    = CMDs3[...,1].copy()
        CMDs3_std[...,2]    = (CMDs3[...,2] - self.mag_stds3[0]) / self.mag_stds3[1] #Magnitudes
        
        dage_std        = dage.copy()
        
        dage_std[:,0]   = (dage[:,0] - self.age_stds[0]) / self.age_stds[1] #age
        dage_std[:,1]   = (dage[:,1] - self.dis_stds[0]) / self.dis_stds[1] #distance
        del CMDs1, CMDs2, CMDs3, dage
        gc.collect()

        if 'CMD12' in self.version:
            x_set = (CMDs1_std.astype(np.float32), 
                     CMDs2_std.astype(np.float32)) #F336W-F475W
        elif 'CMD13' in self.version:
            x_set = (CMDs1_std.astype(np.float32), 
                     CMDs3_std.astype(np.float32)) #F336W-F814W
        elif 'CMD23' in self.version:
            x_set = (CMDs1_std.astype(np.float32), 
                     CMDs3_std.astype(np.float32)) #F475W-F814W
        else:
            x_set = (CMDs1_std.astype(np.float32), #F336W-F475W
                     CMDs2_std.astype(np.float32), #F336W-F814W
                     CMDs3_std.astype(np.float32)) #F475W-F814W

        return x_set, dage_std.astype(np.float32)        


    def _load_batch_CED(self, batch_idxs):

        lums, mass = load_data_chunk(
                    batch_idxs,
                    self.path,
                    self.split,
                    len(self.indices),
                    self.filters,
                    self.subresolution,
                    self.version
                    )

        background  = self.back[self.back_indices[batch_idxs]]
        PHOTFLAMS   = self.phot[batch_idxs]

        clean_lums = lums.copy() #log10(Lsun / kpc2)
        
        if self.split != 'test':
            random_sample   = np.random.rand(len(lums)) #random float between 0, 1. 
            no_cluster      = random_sample < self.random_threshold        #Backgrounds only
            clean_cluster   = random_sample > 1. - self.random_threshold   #Clean clusters nonly        
        else:
            no_cluster      = np.array([False]*len(lums))
            clean_cluster   = np.array([False]*len(lums))

        lums, lums_cps = noise_the_GC((no_cluster, clean_cluster), 
                                      np.power(10,lums), 
                                      background,
                                      self.trans, 
                                      PHOTFLAMS, 
                                      filters = self.filters)
        
        lums = np.log10(lums) #re-log it
        lums = np.nan_to_num(lums, nan=-15.0, posinf=15.0, neginf=-15.0)
        lums_cps    = np.where(lums_cps <= 0, 
                               np.min(lums_cps[lums_cps > 0]), 
                               lums_cps) 
        
        if self.smoothing:
            for i in range(len(self.filters)):
                lums[...,i]         = np.log10(gaussian_filter(np.power(10,lums[...,i]), (0,4,4)))
                lums_cps[...,i]     = gaussian_filter(lums_cps[...,i], (0,4,4))
                clean_lums[...,i]   = np.log10(gaussian_filter(np.power(10,clean_lums[...,i]), (0,4,4)))
            mass                    = np.log10(gaussian_filter(np.power(10,mass), (0,4,4)))
        
        if self.split != 'test':
            rots = np.random.choice(4, mass.shape[0])
            for j in rots:
                for i in range(len(self.filters)):
                    lums[j,...,i]       = np.rot90(lums[j,...,i], rots[j])
                    lums_cps[j,...,i]   = np.rot90(lums_cps[j,...,i], rots[j])                        
                    clean_lums[j,...,i] = np.rot90(clean_lums[j,...,i], rots[j])                        
                mass[j]             = np.rot90(mass[j], rots[j])
            
        if self.random_threshold:
            #Backgrounds only -> no mass, no cluster
            mass[no_cluster]        = -6. #E.g. no mass 
            clean_lums[no_cluster]  = -15.


        #TODO: SO far no assumption of filters, I think we can make if statements below!

        mag1 = mags[self.filter1]-2.5*np.log10(lums_cps[...,0]/vega[self.filter1])
        mag2 = mags[self.filter2]-2.5*np.log10(lums_cps[...,1]/vega[self.filter2])
        cols =  mag1 - mag2

        if self.cmdresolution is not None:
            CMDs1 = hist2d_it(cols, mag2, self.CMDbins1, self.cmdresolution) 

            clean_cps = Lsun2ergs(np.power(10,clean_lums), self.filters)
            clean_cps = np.where(clean_cps <= 0, np.min(clean_cps[clean_cps > 0]), clean_cps) 

            #clean_mag1        = mags[self.filter1]-2.5*np.log10(clean_cps[...,0]/vega[self.filter1])
            clean_mag2        = mags[self.filter2]-2.5*np.log10(clean_cps[...,1]/vega[self.filter2])
            #clean_cols1       =  clean_mag1 - clean_mag2               
            
            #Standardise
            CMDs1_std = CMDs1.copy()

            CMDs1_std[...,0]    = (CMDs1[...,0] - self.CMD_stds1[0]) / self.CMD_stds1[1] #Counts
            if self.std_col:
                CMDs1_std[...,1]    = (CMDs1[...,1] - self.col_stds1[0]) / self.col_stds1[1] #Colours
            else:
                CMDs1_std[...,1]    = CMDs1[...,1].copy()
            CMDs1_std[...,2]    = (CMDs1[...,2] - self.mag_stds2[0]) / self.mag_stds2[1] #Magnitudes

            
            mag2_std        = (mag2 - self.mag_stds2[0]) / self.mag_stds2[1] 
            clean_mag2_std  = (clean_mag2 - self.mag_stds2[0]) / self.mag_stds2[1] 
            del mag2, clean_mag2


        else:

            #Standardise
            lums_std        = (lums[...,1] - self.lum_stds2[0]) / self.lum_stds2[1]
            clean_lums_std  = (clean_lums[...,1] - self.lum_stds2[0]) / self.lum_stds2[1]

        #Standardise
        mass_std            = (mass - self.mass_stds[0]) / self.mass_stds[1]
        if self.std_col:
            cols_std        = (cols - self.col_stds1[0]) / self.col_stds1[1] 
        else:
            cols_std        = cols.copy()
        
        del lums, clean_lums, mass, cols #Free up space
        gc.collect()

        #Flux + Colour | OBS: needs to be a tuple for tf.TensorSpec
        if self.cmdresolution is not None:
            x_set = (mag2_std.astype(np.float32), cols_std.astype(np.float32), CMDs1_std.astype(np.float32)) 
            y_set = np.concatenate([mass_std[...,np.newaxis].astype(np.float32),
                                    clean_mag2_std[...,np.newaxis].astype(np.float32)], axis=-1)
                    
        else:
            x_set = (lums_std.astype(np.float32), cols_std.astype(np.float32)) 
            y_set = np.concatenate([mass_std[...,np.newaxis].astype(np.float32),
                                    clean_lums_std[...,np.newaxis].astype(np.float32)], axis=-1)

        for x in x_set:
            if x.shape[0] < 1:
                print('and y:', y_set[0].shape)
                raise ValueError('Not Good for x')

        return x_set, y_set


def data_wrapper(inputs, wrapper = DataGeneratorWrapper):
    gen = wrapper(*inputs)
    gen._set_epoch_indices()
    return iter(gen)  

def get_inputs(cfg_dset, ngpus, split, std_col):

    data_dir        = cfg_dset.data_dir
    version         = cfg_dset.version
    filters         = cfg_dset.filters
    batch_size      = cfg_dset.batch_size
    n_train_set     = cfg_dset.n_train_set
    n_val_set       = cfg_dset.n_val_set
    subresolution   = cfg_dset.subresolution
    cmdresolution   = cfg_dset.cmdresolution
    smoothing       = cfg_dset.smoothing

    dataset_path = os.path.join(data_dir, 'dataset')
    Ntrain, Nval, Ntest = np.loadtxt(os.path.join(dataset_path, 'data_lengths.txt')).astype(np.int64)
    
    if n_train_set is None:
        n_train = Ntrain
    else:
        n_train = min(Ntrain, n_train_set)

    if n_val_set is None:
        n_val = Nval
    else:
        n_val = min(Nval, n_val_set)

    batch_size_tot = ngpus * batch_size

    print('batch_size_tot', batch_size_tot)

    back, trans, track, (train_back_indices, val_back_indices, test_back_indices) = load_complementary_data(data_dir, filters, None)
        
    bins                    = track[:,1] #boundary indices between different bricks 
    
    train_interval_indices  = np.digitize(train_back_indices, bins, right=False) - 1
    val_interval_indices    = np.digitize(val_back_indices, bins, right=False) - 1
    test_interval_indices   = np.digitize(test_back_indices, bins, right=False) - 1

    # Map the interval indices to the corresponding photflams values | same length as indices now
    train_photflams         = track[:,[inds[f]+3 for f in filters]][train_interval_indices]
    val_photflams           = track[:,[inds[f]+3 for f in filters]][val_interval_indices]
    test_photflams          = track[:,[inds[f]+3 for f in filters]][test_interval_indices]

    
    if not smoothing:
        print('Using non-smoothed standardising')
        standardise         = np.load(os.path.join(dataset_path, 'standardising.npy'))
    else:
        print('Using smoothed standardising')
        standardise         = np.load(os.path.join(dataset_path,'standardising_smoothed.npy'))
    
    print('Stds images \n', standardise)

    if 'CNN' in version.upper():
        standardise_dage    = np.load(os.path.join(dataset_path,'standardising_dage.npy'))
        print('Stds age and distance \n', standardise_dage)
    else:
        standardise_dage = None
    
    train_inputs = (
        data_dir, 
        np.arange(n_train), 
        batch_size_tot, 
        filters,
        'train', 
        back, 
        trans, 
        train_photflams, 
        train_back_indices, 
        subresolution, 
        cmdresolution,
        version,
        smoothing,
        standardise,
        standardise_dage,
        std_col
        )

    val_inputs = (
        data_dir,
        np.arange(n_val), 
        batch_size_tot, 
        filters,
        'val', 
        back, 
        trans, 
        val_photflams, 
        val_back_indices, 
        subresolution, 
        cmdresolution,
        version,
        smoothing,
        standardise,
        standardise_dage,
        std_col
        )

    test_inputs = (
        data_dir,
        np.arange(Ntest),
        batch_size_tot, 
        filters,
        'test',
        back,
        trans,
        test_photflams,
        test_back_indices,
        subresolution,
        cmdresolution,
        version,
        smoothing,
        standardise,
        standardise_dage,
        std_col
        )

    split_return = [sp in split.lower() for sp in ['train', 'val', 'test']]
    all_inputs  = [train_inputs, val_inputs, test_inputs]
    return [inp for inp, keep in zip(all_inputs, split_return) if keep]

def build_dataset(cfg_dset, ngpus = 1, std_col = True):

    train_inputs, val_inputs    = get_inputs(cfg_dset, ngpus, 'train val', std_col)
    output_signature            = get_output_signature(cfg_dset)

    train_dataset = tf.data.Dataset.from_generator(
        lambda: data_wrapper(train_inputs), 
        output_signature=output_signature
        )

    val_dataset = tf.data.Dataset.from_generator(
        lambda: data_wrapper(val_inputs),
        output_signature=output_signature
        )

    return train_dataset, val_dataset


def get_output_signature(cfg_dset):
    
    filters         = cfg_dset.filters
    version         = cfg_dset.version
    subresolution   = cfg_dset.subresolution
    cmdresolution   = cfg_dset.cmdresolution
    
    if 'CNN' in version.upper():
        
        if cmdresolution is not None:

            if len(filters) == 3:
                
                if np.any(np.isin(['CMD12', 'CMD13', 'CMD23'] , version.upper())):

                    output_signature = (
                        (                
                            tf.TensorSpec(shape=(None, cmdresolution, cmdresolution, 3), dtype=tf.float32),  
                            tf.TensorSpec(shape=(None, cmdresolution, cmdresolution, 3), dtype=tf.float32)   
                        ),
                            tf.TensorSpec(shape=(None, 2), dtype=tf.float32) 
                            )
                    
                else:

                    output_signature = (
                    (
                        tf.TensorSpec(shape=(None, cmdresolution, cmdresolution, 3), dtype=tf.float32),  # CMDs1
                        tf.TensorSpec(shape=(None, cmdresolution, cmdresolution, 3), dtype=tf.float32),  # CMDs2
                        tf.TensorSpec(shape=(None, cmdresolution, cmdresolution, 3), dtype=tf.float32)   # CMDs3
                    ),
                        tf.TensorSpec(shape=(None, 2), dtype=tf.float32) 
                        )
            else:
                #TODO: What about lums + cols + CMD??
                output_signature = (
                (                    
                    tf.TensorSpec(shape=(None, cmdresolution, cmdresolution, 3), dtype=tf.float32)   # CMDs3
                ),
                    tf.TensorSpec(shape=(None, 2), dtype=tf.float32) 
                    )
        else:            
            if len(filters) == 3:
                raise NotImplementedError()
            else:                
                output_signature = (
                    (
                        tf.TensorSpec(shape=(None, subresolution, subresolution), dtype=tf.float32),  # lums[..., 1]
                        tf.TensorSpec(shape=(None, subresolution, subresolution), dtype=tf.float32),  # cols
                        ),
                        tf.TensorSpec(shape=(None, 2), dtype=tf.float32) 
                    )            
                
    elif 'CED' in version.upper():

        if cmdresolution is not None:

            if len(filters) == 3:

                if np.any(np.isin(['CMD12', 'CMD13', 'CMD23'] , version.upper())):
                    raise NotImplementedError()
                else:
                    raise NotImplementedError()
            else:


                output_signature = (
                    (
                        tf.TensorSpec(shape=(None, subresolution, subresolution), dtype=tf.float32),  # lums[..., 1]
                        tf.TensorSpec(shape=(None, subresolution, subresolution), dtype=tf.float32),   # cols
                        tf.TensorSpec(shape=(None, cmdresolution, cmdresolution, 3), dtype=tf.float32)   # CMDs3
                    ),
                        tf.TensorSpec(shape=(None, subresolution, subresolution, 2), dtype=tf.float32)    
                                    )                       

        else:

            if len(filters) == 3:
                raise NotImplementedError()
            else:
                output_signature = (
                    (
                        tf.TensorSpec(shape=(None, subresolution, subresolution), dtype=tf.float32),  # lums[..., 1]
                        tf.TensorSpec(shape=(None, subresolution, subresolution), dtype=tf.float32)   # cols
                    ),
                        tf.TensorSpec(shape=(None, subresolution, subresolution, 2), dtype=tf.float32)    
                                    )       
      
    return output_signature
# EOF