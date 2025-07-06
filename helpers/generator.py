import os
os.environ["KERAS_BACKEND"] = "tensorflow"

import numpy as np

import tensorflow as tf
from keras.utils import Sequence
from scipy.ndimage import gaussian_filter

from .utils import noise_the_GC, load_data_chunk, hist2d_it, load_complementary_data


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


class DataGenerator(Sequence):
    def __init__(self, path, n_samples, batch_size, chunk_size, split, filters, 
                 subresolution = 300, cmdresolution = 64, version = 'CNN_CMD'):
        
        #
        self.random_threshold = 0.05       #For switching noised cluster images to clean or no clusters
        
        self.version        = version.upper()

        self.path           = path
        self.indices        = np.arange(n_samples)       #Indices for mock images
        self.batch_size     = batch_size
        self.chunk_size     = chunk_size

        self.filters        = [f.upper() for f in filters]
        self.filter1        = self.filters[0]
        self.filter2        = self.filters[1]

        if len(self.filters) == 3:
            self.filter3    = self.filters[2]
        else:
            self.filter3    = None


        back, trans, track, back_indices = load_complementary_data(self.path,
                                                                   self.filters, 
                                                                   split)


        bins = track[:,1] #boundary indices between different bricks (and hence the different PHOTFLAMS)
        interval_indices  = np.digitize(back_indices, bins, right=False) - 1

        # Map the interval indices to the corresponding photflams values | same length as indices now
        self.phot = track[:,[inds[f]+3 for f in self.filters]][interval_indices]
        
        self.back           = back
        self.trans          = trans
        self.split          = split
        self.back_indices   = back_indices  #Indices for backgrounds
        self.subresolution  = subresolution
        self.cmdresolution  = cmdresolution
        
        #TODO: move to get with load_complementary_data? also use os.path.join
        standardise     = np.load(self.path+'dataset/standardising.npy')
        
        print('Stds images ',standardise)
        self.lum_stds1  = standardise[inds[self.filter1.upper()]]
        self.lum_stds2  = standardise[inds[self.filter2.upper()]]

        self.mag_stds1  = standardise[inds[self.filter1.upper()]+7]
        self.mag_stds2  = standardise[inds[self.filter2.upper()]+7]

        if self.filter3 is not None:
            self.lum_stds3  = standardise[inds[self.filter3.upper()]]
            self.mag_stds3  = standardise[inds[self.filter3.upper()]+7]

        if 'CNN' in self.version.upper():
            standard_info   = np.load(self.path+'dataset/standardising_dage.npy')
            self.age_stds   = standard_info[0]
            self.dis_stds   = standard_info[1]
            print('Stds age and distan ', standard_info)
        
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
                    raise Warning('bro...')

        self.current_chunk_data = None  
        self.current_chunk_start = 0   

    def on_epoch_end(self):
        self.current_chunk_data = None  
        self.current_chunk_start = 0    
        if self.split != 'test':
            np.random.shuffle(self.indices)
            print('Random shuffle:', self.indices)
        #np.random.shuffle(self.back_indices) #for backgrounds also?

    def __call__(self):
        for i in range(self.__len__()):
            yield self.__getitem__(i)

            if i == self.__len__() - 1:
                self.on_epoch_end()

    def __len__(self):
        return int(len(self.indices) / self.batch_size) 

    def __getitem__(self, index):
        
        if (self.current_chunk_data is None or (index + 1) *self.batch_size > self.current_chunk_start + self.chunk_size):
            self.load_next_chunk(index)
        
        
        #Issue where the indices do not yield a length equal to batchsize 
        #Once we use a number of images that cannot be divided equally with batch_size: try to skip it
        if 'CED' in self.version:
            lums, mass  = self.current_chunk_data
        elif 'CNN' in self.version:
            lums, dage = self.current_chunk_data

        background  = self.back[self.back_indices[self.current_chunk_indices]]
        PHOTFLAMS   = self.phot[self.current_chunk_indices]
        clean_lums  = lums.copy() 
        

        if self.split != 'test' and 'CED' in self.version:
            random_sample   = np.random.rand(len(lums))                    #random float between 0, 1. 
            no_cluster      = random_sample < self.random_threshold        #Backgrounds only
            clean_cluster   = random_sample > 1. - self.random_threshold   #Clean clusters nonly        
        else:
            no_cluster      = np.array([False]*len(lums))
            clean_cluster   = np.array([False]*len(lums))

        lums, lums_cps = noise_the_GC((no_cluster, clean_cluster), np.power(10,lums), background,
                                       self.trans, PHOTFLAMS, filters = self.filters)
        
        lums = np.log10(lums) #re-log it
        lums = np.nan_to_num(lums, nan=-15.0, posinf=15.0, neginf=-15.0)
        
        #remove negative values
        lums_cps    = np.where(lums_cps <= 0, np.min(lums_cps[lums_cps > 0]), lums_cps) 

        
        #Backgrounds only -> no mass, no cluster
        if 'CNN' in self.version:
            pass
        elif 'CED' in self.version:
            mass[no_cluster]        = -15. 
            clean_lums[no_cluster]  = -15.
            
            
        mag1        = mags[self.filter1]-2.5*np.log10(lums_cps[...,0]/vega[self.filter1])
        mag2        = mags[self.filter2]-2.5*np.log10(lums_cps[...,1]/vega[self.filter2])
        cols1       =  mag1 - mag2

        if self.filter3 is not None:
            mag3    = mags[self.filter3]-2.5*np.log10(lums_cps[...,2]/vega[self.filter3])
            cols2   = mag1 - mag3
            cols3   = mag2 - mag3


        #Standardise the data 
        if self.filter3 is not None:
            lums_std = lums.copy()
            lums_std[...,1] = (lums[...,1] - self.lum_stds2[0]) / self.lum_stds2[1]
        else:
            lums_std            = (lums[...,1] - self.lum_stds2[0]) / self.lum_stds2[1]
        
        cols1_std               = (cols1 - self.col_stds1[0]) / self.col_stds1[1] #normalise colours
        
        mag1_std                = (mag1 - self.mag_stds1[0]) / self.mag_stds1[1]
        mag2_std                = (mag2 - self.mag_stds2[0]) / self.mag_stds2[1]
        

        if 'CNN' in self.version:
            #BUG: FOR EPOCH 1, THE FIRST BATCH GIVES DOUBLE STANDARDISED VALUES
            print('\n Ages:', np.mean(dage[:,0]))
            print('\n Distances:', np.mean(dage[:,1]))
            dage_std    = dage.copy()
            dage_std[:,0] = (dage[:,0] - self.age_stds[0]) / self.age_stds[1] #age
            dage_std[:,1] = (dage[:,1] - self.dis_stds[0]) / self.dis_stds[1] #distance

        elif 'CED' in self.version:
            clean_lums_std = clean_lums.copy() #Treat it the same as lums_std???

            clean_lums_std[...,1]   = (clean_lums[...,1] - self.lum_stds2[0]) / self.lum_stds2[1]
            mass_std                = (mass - self.mass_stds[0]) / self.mass_stds[1]

        if self.filter3 is not None:
            mag3_std = (mag3 - self.mag_stds3[0]) / self.mag_stds3[1]
            if 'CED' in self.version:
                clean_lums_std[...,0] = (clean_lums[...,0] - self.lum_stds1[0]) / self.lum_stds1[1]
                clean_lums_std[...,2] = (clean_lums[...,2] - self.lum_stds3[0]) / self.lum_stds3[1]


        if self.cmdresolution is not None:
            
            if self.filter3 is not None:
                CMDs1 = hist2d_it(cols1, mag1, self.CMDbins1, self.cmdresolution) #F336W - F475W
                CMDs2 = hist2d_it(cols2, mag2, self.CMDbins2, self.cmdresolution) #F336W - F814W
                CMDs3 = hist2d_it(cols3, mag3, self.CMDbins3, self.cmdresolution) #F475W - F814W
            
                #F336W - F475W
                CMDs1[...,0]    = (CMDs1[...,0] - self.CMD_stds1[0]) / self.CMD_stds1[1] #Counts
                CMDs1[...,1]    = (CMDs1[...,1] - self.col_stds1[0]) / self.col_stds1[1] #Colours
                CMDs1[...,2]    = (CMDs1[...,2] - self.mag_stds1[0]) / self.mag_stds1[1] #Magnitudes
                
                #F336W - F814W
                CMDs2[...,0]    = (CMDs2[...,0] - self.CMD_stds2[0]) / self.CMD_stds2[1] #Counts
                CMDs2[...,1]    = (CMDs2[...,1] - self.col_stds2[0]) / self.col_stds2[1] #Colours
                CMDs2[...,2]    = (CMDs2[...,2] - self.mag_stds2[0]) / self.mag_stds2[1] #Magnitudes
                
                cols2_std           = (cols2 - self.col_stds2[0]) / self.col_stds2[1]
                
                #F475W - F814W
                CMDs3[...,0]    = (CMDs3[...,0] - self.CMD_stds3[0]) / self.CMD_stds3[1] #Counts
                CMDs3[...,1]    = (CMDs3[...,1] - self.col_stds3[0]) / self.col_stds3[1] #Colours
                CMDs3[...,2]    = (CMDs3[...,2] - self.mag_stds3[0]) / self.mag_stds3[1] #Magnitudes

                cols3_std           = (cols3 - self.col_stds3[0]) / self.col_stds3[1]
                
            else:
                CMDs1 = hist2d_it(cols1, mag1, self.CMDbins1, self.cmdresolution)
                CMDs1[...,0]    = (CMDs1[...,0] - self.CMD_stds1[0]) / self.CMD_stds1[1] #Counts
                CMDs1[...,1]    = (CMDs1[...,1] - self.col_stds1[0]) / self.col_stds1[1] #Colours
                CMDs1[...,2]    = (CMDs1[...,2] - self.mag_stds1[0]) / self.mag_stds1[1] #Magnitudes



        print('Bug searching')
        for i in range(3):
            print(f'\n CMDs1[...,{i}]:', np.mean(CMDs1[...,i]))
            print(f'\n CMDs2[...,{i}]:', np.mean(CMDs2[...,i]))
            print(f'\n CMDs3[...,{i}]:', np.mean(CMDs3[...,i]))
        
        


        #Gaussian smoothing
        #clean_lums[...,1]   = gaussian_filter(clean_lums[...,1], (0,4,4))
        #lums[...,1]         = gaussian_filter(lums[...,1], (0,4,4))
        #cols                = gaussian_filter(cols, (0,4,4))
        #mass                = gaussian_filter(mass, (0,4,4))


        #Random rotations to augment the data (only CED)!
        if self.split != 'test' and 'CED' in self.version:
            rots = np.random.choice(4, mass.shape[0])
            for i in rots:
                clean_lums_std[i,...,1] = np.rot90(clean_lums_std[i,...,1], rots[i])
                
                mag2_std[i]             = np.rot90(mag2_std[i], rots[i])
                cols1_std[i]            = np.rot90(cols1_std[i], rots[i])
                
                mass_std[i]             = np.rot90(mass_std[i], rots[i])

                #Rotate all filters if necessary
                if self.filter3 is not None:                            
                    if self.cmdresolution is not None:
                        mag1_std[i]             = np.rot90(mag1_std[i], rots[i])
                        mag3_std[i]             = np.rot90(mag3_std[i], rots[i])

                    clean_lums_std[i,...,0] = np.rot90(clean_lums_std[i,...,0], rots[i])
                    clean_lums_std[i,...,2] = np.rot90(clean_lums_std[i,...,2], rots[i])
                    
                    lums_std[i,...,0]       = np.rot90(lums_std[i,...,0], rots[i])
                    lums_std[i,...,2]       = np.rot90(lums_std[i,...,2], rots[i])
        
                    cols2_std[i]             = np.rot90(cols2_std[i], rots[i])
                    cols3_std[i]             = np.rot90(cols3_std[i], rots[i])
                else:
                    lums_std[i]             = np.rot90(lums_std[i], rots[i])



        #Flux + Colour | OBS: needs to be a tuple for tf.TensorSpec

        #For CNN, needs another boolean than filter3, maybe we just want 2 CMDs? Actually same for CED
        #maybe in self.version we can add 1CMD, 2CMD, 3CMD or something?



        if 'CNN' in self.version:

            if self.cmdresolution is not None:

                if self.filter3 is not None:

                    if 'CMD12' in self.version:
                        x_set = (CMDs1.astype(np.float32), CMDs2.astype(np.float32)) 
                    elif 'CMD13' in self.version:
                        x_set = (CMDs1.astype(np.float32), CMDs3.astype(np.float32)) 
                    elif 'CMD23' in self.version:
                        x_set = (CMDs2.astype(np.float32), CMDs3.astype(np.float32)) 
                    else:
                        x_set = (CMDs1.astype(np.float32), CMDs2.astype(np.float32), CMDs3.astype(np.float32)) #CMDs
                else:
                    x_set = (CMDs1.astype(np.float32))  #CMD

                y_set = dage_std.astype(np.float32)         #age and distance

            else:
                raise ValueError('Not implemented yet')
                

        elif 'CED' in self.version:

            if self.cmdresolution is not None:  #Flux given in magnitudes (couples to CMD)
                
                if self.filter3 is not None: #Give everything

                    mags_all = np.concatenate([mag1_std[...,None] , mag2_std[...,None] , mag3_std[...,None]] , axis=-1)
                    cols_all = np.concatenate([cols1_std[...,None], cols2_std[...,None], cols2_std[...,None]], axis=-1)
                    CMDs_all = np.concatenate([CMDs1[...,None], CMDs2[...,None], CMDs3[...,None]], axis=-1)
                    
                    x_set = (mags_all.astype(np.float32),                                                   #filters + colours + CMDs
                             cols_all.astype(np.float32), 
                             CMDs_all.astype(np.float32))  
                
                else:
                
                    x_set = (mag2_std.astype(np.float32), cols1_std.astype(np.float32), CMDs1.astype(np.float32))   #filter2 + colour + CMD

            else:

                if self.filter3 is not None:

                    cols_all = np.concatenate([cols1_std[...,None], cols2_std[...,None], cols2_std[...,None]], axis=-1)
                    x_set = (lums_std.astype(np.float32), cols_all.astype(np.float32))                          #filters + colours

                else:

                    x_set = (lums_std[...,1].astype(np.float32), cols1_std.astype(np.float32))                      #filter2 + colour
            
            if self.filter3 is not None:

                y_set = np.concatenate([mass_std[...,np.newaxis].astype(np.float32), 
                                        clean_lums_std[...,np.newaxis].astype(np.float32)], axis=-1)            #All filters
            
            else:
            
                y_set = np.concatenate([mass_std[...,np.newaxis].astype(np.float32), 
                                        clean_lums_std[...,1,np.newaxis].astype(np.float32)], axis=-1)          #Filter2


        #print('\n x_set:', x_set)
        #print('\n y_set:', y_set)

        return x_set, y_set


    def load_next_chunk(self, index):
        self.current_chunk_start = (index * self.batch_size) // self.chunk_size * self.chunk_size
        self.end_index = min(self.current_chunk_start + self.chunk_size, len(self.indices))
        self.current_chunk_indices = self.indices[self.current_chunk_start:self.end_index]

        #If one (typically last) batch doesn't contain enough images, pad it!
        if len(self.current_chunk_indices) < self.chunk_size:
            pad_size = self.chunk_size - len(self.current_chunk_indices)
            
            pad_indices = np.random.choice(self.indices[:self.current_chunk_start], size=pad_size, replace=False)
            self.current_chunk_indices = np.concatenate([self.current_chunk_indices, pad_indices])

        #print('End indices: ', self.current_chunk_start + self.chunk_size, len(self.indices))

        self.current_chunk_data = load_data_chunk(self.current_chunk_indices, self.path, self.split, 
                                                  len(self.indices), self.filters, self.subresolution, 
                                                  self.version)        



def build_sampler(cfg_dset, ngpus = 1):

    data_dir        = cfg_dset.data_dir
    version         = cfg_dset.version
    filters         = cfg_dset.filters
    batch_size      = cfg_dset.batch_size
    chunk_size      = cfg_dset.chunk_size
    n_train_set     = cfg_dset.n_train_set
    n_val_set       = cfg_dset.n_val_set
    subresolution   = cfg_dset.subresolution
    cmdresolution   = cfg_dset.cmdresolution
    

    Ntrain, Nval, _ = np.loadtxt(data_dir + 'dataset/data_lengths.txt').astype(np.int64)
    
    if n_train_set is None:
        n_train = Ntrain
    else:
        n_train = min(Ntrain, n_train_set)

    if n_val_set is None:
        n_val = Nval
    else:
        n_val = min(Nval, n_val_set)

    batch_size_tot = ngpus * batch_size
    chunk_size_tot = ngpus * chunk_size

    print('batch_size_tot', batch_size_tot)
    print('chunk_size_tot', chunk_size_tot)

    train_generator = DataGenerator(
        data_dir,
        n_train,
        batch_size_tot,
        chunk_size_tot,
        "train",
        filters,
        subresolution,
        cmdresolution,
        version
    )

    val_generator = DataGenerator(
        data_dir,
        n_val,
        batch_size_tot,
        chunk_size_tot,
        "val",
        filters,
        subresolution,
        cmdresolution,
        version
    )


    #Update these based on the different versions we have!

    if 'CNN' in version:


        if cmdresolution is not None:

            if len(filters) == 3:

                if 'CMD+' in version: #Both CMD and flux/colour inputs
                    raise ValueError('Not implemented yet')
                else:
                    if any(f in version for f in ['CMD12', 'CMD13', 'CMD23']):

                        out_sig = (
                            (
                                tf.TensorSpec(shape=(None, cmdresolution, cmdresolution, 3), dtype=tf.float32),  # CMDs1
                                tf.TensorSpec(shape=(None, cmdresolution, cmdresolution, 3), dtype=tf.float32)   # CMDs2                            
                            ),
                                tf.TensorSpec(shape=(None, 2), dtype=tf.float32) 
                                )
                    else:
                        out_sig = (
                            (
                                tf.TensorSpec(shape=(None, cmdresolution, cmdresolution, 3), dtype=tf.float32),  # CMDs1
                                tf.TensorSpec(shape=(None, cmdresolution, cmdresolution, 3), dtype=tf.float32),  # CMDs2
                                tf.TensorSpec(shape=(None, cmdresolution, cmdresolution, 3), dtype=tf.float32)   # CMDs3
                            ),
                                tf.TensorSpec(shape=(None, 2), dtype=tf.float32) 
                                )
                    
            elif len(filters) == 2:

                if 'CMD+' in version: #Both CMD and flux/colour inputs
                    raise ValueError('Not implemented yet')
                else:
                    out_sig = (                        
                            (
                                tf.TensorSpec(shape=(None, cmdresolution, cmdresolution, 3), dtype=tf.float32)  # CMDs1
                                ),  
                            tf.TensorSpec(shape=(None, 2), dtype=tf.float32) 
                            )                    


        else:
            # Define the output signature
            out_sig = (
                (
                    tf.TensorSpec(shape=(None, subresolution, subresolution), dtype=tf.float32),  # lums[..., 1]
                    tf.TensorSpec(shape=(None, subresolution, subresolution), dtype=tf.float32)   # cols
                ),
                    tf.TensorSpec(shape=(None, subresolution, subresolution, 2), dtype=tf.float32)    
                    )
            
    elif 'CED' in version.upper():
        # Define the output signature
        out_sig = (
            (
                tf.TensorSpec(
                    shape=(None, cmdresolution, cmdresolution, 3), dtype=tf.float32
                ),  # CMDs1
                tf.TensorSpec(
                    shape=(None, cmdresolution, cmdresolution, 3), dtype=tf.float32
                ),  # CMDs2
                tf.TensorSpec(
                    shape=(None, cmdresolution, cmdresolution, 3), dtype=tf.float32
                ),  # CMDs3
            ),
            tf.TensorSpec(
                shape=(None, 2), dtype=tf.float32
            ),  # {"Out": tf.TensorSpec(shape=(None,2), dtype=tf.float32)}
        )

    return train_generator, val_generator
    # Create the dataset
    #train_sampler = tf.data.Dataset.from_generator(
    #    train_generator, output_signature=out_sig
    #)

    #val_sampler = tf.data.Dataset.from_generator(
    #    val_generator, output_signature=out_sig
    #)

    #return train_sampler, val_sampler



# EOF
