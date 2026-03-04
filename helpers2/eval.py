import os
os.environ["KERAS_BACKEND"] = "tensorflow"

import numpy as np
import keras

from keras.models import Model

import tensorflow as tf

from .constants import *

pi = tf.constant(np.pi, dtype=tf.float32)


#TODO: Define a loss function; include total mass? include total luminosity with distance and the flux/colour maps, 
# --> 3 predictions ?? Can we do something else with the CMD? Since not all pixels are included we probably can't?
####

@keras.saving.register_keras_serializable()
def mse(y_true, y_pred):
    return keras.losses.mean_squared_error(y_true, y_pred)

@keras.saving.register_keras_serializable()
def masked_mse(y_true, y_pred):
    mask = tf.math.is_finite(y_true)
    mask = tf.cast(mask, tf.float32)
    valid = tf.reduce_sum(mask)
    y_true = tf.where(mask > 0, y_true, 0.0)
    y_pred = tf.where(mask > 0, y_pred, 0.0)
    mse = tf.reduce_sum(tf.square(y_true - y_pred) * mask)
    return tf.where(valid > 0, mse / valid, 0.0)

@keras.saving.register_keras_serializable()
def masked_mse_easy(y_true, y_pred):
    mask = tf.math.is_finite(y_true)  # True for non-NaN (synthetic)
    y_true_masked = tf.boolean_mask(y_true, mask)
    y_pred_masked = tf.boolean_mask(y_pred, mask)
    return tf.reduce_mean(tf.square(y_true_masked - y_pred_masked))

@keras.saving.register_keras_serializable()
def mse_norank(y_true, y_pred):
    """
    Mean squared error averaged over all non-batch axes and then averaged over batch.
    Robust to unknown rank during graph tracing / distribution.
    """
    y_true = tf.cast(y_true, y_pred.dtype)
    # pairwise squared difference
    sq = tf.math.squared_difference(y_true, y_pred)
    # reshape to (batch, -1) so we can average per-sample even if rank is unknown
    sq_flat = tf.reshape(sq, [tf.shape(sq)[0], -1])
    per_sample_mse = tf.reduce_mean(sq_flat, axis=1)   # shape (batch,)
    return tf.reduce_mean(per_sample_mse)              # scalar (mean over batch)


@keras.saving.register_keras_serializable()
def coeff_determination(y_true, y_pred, eps=1e-8):    
    # kind of accuracy metric for regression problems : see Gillet+19
    SS_res = keras.ops.sum(keras.ops.square(y_true - y_pred))
    SS_tot = keras.ops.sum(keras.ops.square(y_true - keras.ops.mean(y_true)))
    return 1.0 - SS_res / (SS_tot + eps)

@keras.saving.register_keras_serializable()
def coeff_determination_norank(y_true, y_pred, eps=1e-8):
    """
    R^2-like metric for regression, safe for tf.function / multi-GPU.
    Works on tensors of any shape.
    """
    y_true = tf.cast(y_true, y_pred.dtype)
    # flatten all non-batch axes
    y_true_flat = tf.reshape(y_true, [tf.shape(y_true)[0], -1])
    y_pred_flat = tf.reshape(y_pred, [tf.shape(y_pred)[0], -1])

    SS_res = tf.reduce_sum(tf.square(y_true_flat - y_pred_flat), axis=1)      # per-sample residual
    SS_tot = tf.reduce_sum(tf.square(y_true_flat - tf.reduce_mean(y_true_flat, axis=1, keepdims=True)), axis=1)
    
    r2_per_sample = 1.0 - SS_res / (SS_tot + eps)
    # average over batch
    return tf.reduce_mean(r2_per_sample)



@keras.saving.register_keras_serializable() 
def mass_loss_tot(y_true, y_pred, mass_stds):

    exp_true = y_true * mass_stds[1] + mass_stds[0]
    exp_pred = y_pred * mass_stds[1] + mass_stds[0]

    exp_pred = tf.clip_by_value(exp_pred, -15.0, 5.0)  # safe exponent range
    exp_true = tf.clip_by_value(exp_true, -15.0, 5.0)

    # rescale to physical values
    true_vals = tf.math.pow(10.0, exp_true)
    pred_vals = tf.math.pow(10.0, exp_pred)

    mass_true = tf.reduce_sum(true_vals, axis=(1, 2, 3))
    mass_pred = tf.reduce_sum(pred_vals, axis=(1, 2, 3))

    mass_true = tf.math.log(mass_true + 1e-8) / tf.math.log(tf.constant(10.0, dtype=tf.float32))
    mass_pred = tf.math.log(mass_pred + 1e-8) / tf.math.log(tf.constant(10.0, dtype=tf.float32))

    if False:
        tf.print("mass_true (first 10):", mass_true[:10])
        tf.print("mass_pred (first 10):", mass_pred[:10])
        tf.print("mass_true shape:", tf.shape(mass_true),
                "min:", tf.reduce_min(mass_true),
                "max:", tf.reduce_max(mass_true),
                "mean:", tf.reduce_mean(mass_true))
        tf.print("mass_pred shape:", tf.shape(mass_pred),
                "min:", tf.reduce_min(mass_pred),
                "max:", tf.reduce_max(mass_pred),
                "mean:", tf.reduce_mean(mass_pred))

    # mse of masses
    Mtot_loss = mse(mass_true, mass_pred)

    return Mtot_loss

@keras.saving.register_keras_serializable()
class TotalMassLoss(keras.losses.Loss):
    def __init__(self, mass_stds, name='total_mass_loss', **kwargs):
        super().__init__(name=name, **kwargs)
        # Convert to tensor in case it's a list or numpy array
        self.mass_stds = tf.convert_to_tensor(mass_stds, dtype=tf.float32)

    def call(self, y_true, y_pred):
        # Call your custom loss function
        return mass_loss_tot(y_true, y_pred, self.mass_stds)

    def get_config(self):
        config = super().get_config()
        config.update({
            'mass_stds': self.mass_stds.numpy().tolist(),  # serialize as list
        })
        return config

    @classmethod
    def from_config(cls, config):
        return cls(**config)




##### Helper functions
@keras.saving.register_keras_serializable()
def align_batch_shapes(y_true, y_pred):
    """
    Ensure that y_true and y_pred have the same shape for elementwise operations.
    
    Typical use case: y_pred comes from Dense(1) -> (N, 1)
                      y_true is (N,)
    Returns: y_true_aligned, y_pred_aligned
    """
    y_true = tf.convert_to_tensor(y_true)
    y_pred = tf.convert_to_tensor(y_pred)
    
    # If y_true is rank 1 (N,), expand last dim
    if tf.rank(y_true) == 1:
        y_true = tf.expand_dims(y_true, axis=-1)
    
    # If y_pred is rank 1 (N,), expand last dim
    if tf.rank(y_pred) == 1:
        y_pred = tf.expand_dims(y_pred, axis=-1)
    
    # If shapes still don’t match, try broadcasting last dim
    y_true_shape = tf.shape(y_true)
    y_pred_shape = tf.shape(y_pred)
    
    # Broadcast if necessary along the last axis
    if y_true_shape[-1] != y_pred_shape[-1]:
        # For Dense(1) vs raw scalar, last axis usually 1 vs 1
        # if mismatch, squeeze y_pred last axis or expand y_true
        y_true = tf.broadcast_to(y_true, y_pred_shape)
    
    return y_true, y_pred


##### Special loss functions


@keras.saving.register_keras_serializable()
def fft_mse_loss(y_true, y_pred, sigma=50.0):
    """
    Weighted MSE loss in Fourier domain.
    Gives more weight to low-frequency modes.
    """

    # 2D FFT (for each sample in batch)
    fft_true = tf.signal.fft2d(tf.cast(y_true, tf.complex64))
    fft_pred = tf.signal.fft2d(tf.cast(y_pred, tf.complex64))

    # Shift zero-freq to center
    fft_true = tf.signal.fftshift(fft_true)
    fft_pred = tf.signal.fftshift(fft_pred)
    
    # Magnitudes
    mag_true = tf.abs(fft_true)
    mag_pred = tf.abs(fft_pred)

    # Normalize magnitudes per sample
    #max_true = tf.reduce_max(mag_true_unnorm, axis=[-2,-1], keepdims=True) + eps
    #mag_true = mag_true_unnorm / max_true
    #mag_pred = mag_pred_unnorm / max_true

    # Radial weight map
    H, W = tf.shape(mag_true)[-2], tf.shape(mag_true)[-1]
    yy, xx = tf.meshgrid(tf.range(H), tf.range(W), indexing="ij")
    cy, cx = H // 2, W // 2
    rr = tf.sqrt(tf.cast((yy - cy)**2 + (xx - cx)**2, tf.float32))
    weights = tf.exp(-rr**2 / (2.0 * sigma**2))  # Gaussian low-freq emphasis

    # Reshape for broadcasting
    weights = tf.reshape(weights, (1, H, W))

    # Weighted Fourier MSE
    loss = tf.reduce_mean(weights * tf.square(mag_true - mag_pred))
    
    return loss * 1e-6

@keras.saving.register_keras_serializable()
def fft_mse_metric(y_true, y_pred):
    return fft_mse_loss(y_true, y_pred)

@keras.saving.register_keras_serializable()
def fft_mse_metric_5(y_true, y_pred):
    return fft_mse_loss(y_true, y_pred, 5.0)

@keras.saving.register_keras_serializable()
def fft_mse_metric_50(y_true, y_pred):
    return fft_mse_loss(y_true, y_pred, 50.0)

@keras.saving.register_keras_serializable()
def fft_mse_metric_100(y_true, y_pred):
    return fft_mse_loss(y_true, y_pred, 100.0)

@keras.saving.register_keras_serializable()
def MSE(y_true, y_pred):
    return tf.reduce_mean(tf.square(y_true - y_pred))

@keras.saving.register_keras_serializable()
def lagrangian_weighted_loss(cum_true, cum_pred, lagr_fac=5.0, eps=1e-8):
    """
    cum_true, cum_pred: [B, N] normalized cumulative distributions (radial, x, or y)
    """
    #B, N = tf.shape(cum_true)[0], tf.shape(cum_true)[1]

    # Define bin edges in fraction of cumulative sum
    bin_edges = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]  # 5 bins
    loss = 0.0
    increasing_lagr_fac = 1.0

    for i in range(len(bin_edges) - 1):
        start, end = bin_edges[i], bin_edges[i+1]

        # Mask: 1 if cum_true fraction is within this bin
        mask = tf.cast((cum_true >= start) & (cum_true < end), tf.float32)  # [B, N]

        # Weighted squared error in this bin
        bin_loss = tf.reduce_sum(mask * tf.square(cum_true - cum_pred), axis=1)  # [B]

        # Apply large factor
        bin_loss *= increasing_lagr_fac

        # Sum over batch
        loss += tf.reduce_mean(bin_loss)
        increasing_lagr_fac += lagr_fac

    return loss



@keras.saving.register_keras_serializable()
def profile_loss(y_true, y_pred, mass_std, lagr_fac = 2.0):
    """
    Loss function comparing cumulative radial, x, and y mass distributions
    between true and predicted maps.

    Args:
        y_true: [B,H,W,1] or [B,H,W], standardized values
        y_pred: same shape as y_true
        mass_std: array-like [mean, std] for unstandardization

    Returns:
        Scalar loss
    """
    eps = 1e-8
    mean = tf.cast(mass_std[0], tf.float32)
    std  = tf.cast(mass_std[1], tf.float32)

    # Ensure shape [B,H,W]
    if y_true.shape.rank == 4:
        y_true = tf.squeeze(y_true, axis=-1)
        y_pred = tf.squeeze(y_pred, axis=-1)

    B,H,W = tf.unstack(tf.shape(y_true))

    # ---- Step 1: unstandardize + log scale ----
    y_true_phys = tf.pow(10.0, y_true * std + mean)
    y_pred_phys = tf.pow(10.0, y_pred * std + mean)

    # ---- Step 2: find center = max pixel ----
    flat_idx_true = tf.argmax(tf.reshape(y_true_phys, [B, -1]), axis=1, output_type=tf.int32)
    coords = tf.unravel_index(flat_idx_true, (H, W))
    yc_true = coords[0]
    xc_true = coords[1]
    # Create coordinate grid
    Y, X = tf.meshgrid(tf.range(H), tf.range(W), indexing="ij")   # [H,W]
    Y = tf.cast(Y, tf.float32)
    X = tf.cast(X, tf.float32)

    # Expand to batch [B,H,W]
    Y = tf.expand_dims(Y, 0) + tf.zeros([B,H,W], dtype=tf.float32)
    X = tf.expand_dims(X, 0) + tf.zeros([B,H,W], dtype=tf.float32)

    # Shift centers
    yc_true = tf.cast(tf.reshape(yc_true, [-1,1,1]), tf.float32)
    xc_true = tf.cast(tf.reshape(xc_true, [-1,1,1]), tf.float32)

    R = tf.sqrt((X - xc_true)**2 + (Y - yc_true)**2)  # [B,H,W]

    # ---- Step 3: radial bins ----
    num_bins = H//2
    r_bins = tf.range(0, num_bins+1, dtype=tf.float32)  # [0..H/2]
    # Digitize distances
    bin_idx = tf.cast(tf.floor(R), tf.int32)
    bin_idx = tf.clip_by_value(bin_idx, 0, num_bins-1)  # [B,H,W]

    # Mass flatten
    M_true_flat = tf.reshape(y_true_phys, [B, -1])
    M_pred_flat = tf.reshape(y_pred_phys, [B, -1])
    bin_idx_flat = tf.reshape(bin_idx, [B, -1])

    # Gather mass into bins with tf.math.unsorted_segment_sum
    def radial_cum(mass_in_bins):
        # Ensure we always have [batch, bins]
        if len(mass_in_bins.shape) == 1:
            mass_in_bins = mass_in_bins[None, :]  # add batch dim

        cum = tf.cumsum(mass_in_bins, axis=-1)
        cum /= (cum[:, -1][:, None] + 1e-8)   # normalize to 1
        return cum

    cum_rad_true = radial_cum(M_true_flat)
    cum_rad_pred = radial_cum(M_pred_flat)

    # ---- Step 4: X cumulative ----
    mass_x_true = tf.reduce_sum(y_true_phys, axis=1)   # [B,W]
    mass_x_pred = tf.reduce_sum(y_pred_phys, axis=1)   # [B,W]
    cum_x_true = tf.cumsum(mass_x_true, axis=1)
    cum_x_pred = tf.cumsum(mass_x_pred, axis=1)
    cum_x_true /= cum_x_true[:,-1][:,None] + eps
    cum_x_pred /= cum_x_pred[:,-1][:,None] + eps

    # ---- Step 5: Y cumulative ----
    mass_y_true = tf.reduce_sum(y_true_phys, axis=2)   # [B,H]
    mass_y_pred = tf.reduce_sum(y_pred_phys, axis=2)
    cum_y_true = tf.cumsum(mass_y_true, axis=1)
    cum_y_pred = tf.cumsum(mass_y_pred, axis=1)
    cum_y_true /= cum_y_true[:,-1][:,None] + eps
    cum_y_pred /= cum_y_pred[:,-1][:,None] + eps

    # ---- Step 6: Loss = MSE across profiles ----
    #loss_rad = tf.reduce_mean(tf.square(cum_rad_true - cum_rad_pred))
    #loss_x   = tf.reduce_mean(tf.square(cum_x_true   - cum_x_pred))
    #loss_y   = tf.reduce_mean(tf.square(cum_y_true   - cum_y_pred))

    # radial loss
    loss_rad = lagrangian_weighted_loss(cum_rad_true, cum_rad_pred, lagr_fac)

    # x-axis loss
    loss_x = lagrangian_weighted_loss(cum_x_true, cum_x_pred, lagr_fac)

    # y-axis loss
    loss_y = lagrangian_weighted_loss(cum_y_true, cum_y_pred, lagr_fac)


    return loss_rad, loss_x, loss_y
    #return MSE(y_true, y_pred) + l1*loss_rad + l2*loss_x + l3*loss_y


@keras.saving.register_keras_serializable()
def rdistr_mse_metric(mass_std, lagr_fac = 2.0):
    def metric_fn(y_true, y_pred):
        loss_rad, _, _ = profile_loss(y_true, y_pred, mass_std, lagr_fac)
        return loss_rad
    return metric_fn 

@keras.saving.register_keras_serializable()
def xdistr_mse_metric(mass_std, lagr_fac = 2.0):
    def metric_fn(y_true, y_pred):
        _, loss_x, _ = profile_loss(y_true, y_pred, mass_std, lagr_fac)
        return loss_x
    return metric_fn 

@keras.saving.register_keras_serializable()
def ydistr_mse_metric(mass_std, lagr_fac = 2.0):
    def metric_fn(y_true, y_pred):
        _, _, loss_y = profile_loss(y_true, y_pred, mass_std, lagr_fac)
        return loss_y
    return metric_fn 


@keras.saving.register_keras_serializable()
class CombinedLossFFT(keras.losses.Loss):
    def __init__(self, sigma = 50.0, name='fft_loss', **kwargs):
        super().__init__(name=name, **kwargs)
        self.sigma = sigma

    def call(self, y_true, y_pred):
        
        mass_true = y_true
        mass_pred = y_pred
        #flux_true = y_true[...,1]
        #flux_pred = y_pred[...,1]

        fft_loss = fft_mse_loss(mass_true, mass_pred)

        return MSE(y_true, y_pred) + fft_loss

    def get_config(self):
        config = super().get_config()
        config.update({
            'sigma': self.sigma,            
        })
        return config

    @classmethod
    def from_config(cls, config):
        return cls(**config)


def mc_dropout_predict_stream(model, X, n_samples=30):
    mean = None
    M2   = None
    n    = 0

    for _ in range(n_samples):
        pred = model(X, training=True)

        if mean is None:
            mean = {k: tf.zeros_like(v) for k, v in pred.items()}
            M2   = {k: tf.zeros_like(v) for k, v in pred.items()}

        n += 1
        for k in pred:
            delta = pred[k] - mean[k]
            mean[k] += delta / n
            M2[k]   += delta * (pred[k] - mean[k])

        del pred

    std = {k: tf.sqrt(M2[k] / (n - 1)) for k in mean}
    return mean, std

def mc_dropout_predict_stream2(model, X, n_samples=30, angle_keys=None):
    """
    Args:
        angle_keys: list of key pairs for angles, e.g., [('p_a_cos2', 'p_a_sin2')]
                   These will be stored as raw samples for circular stats
    """
    mean = None
    M2   = None
    n    = 0
    samples = {k: [] for k in (angle_keys or [])}  # Store raw samples for angles

    for _ in range(n_samples):
        pred = model(X, training=True)

        if mean is None:
            mean = {k: tf.zeros_like(v) for k, v in pred.items()}
            M2   = {k: tf.zeros_like(v) for k, v in pred.items()}

        n += 1
        for k in pred:
            delta = pred[k] - mean[k]
            mean[k] += delta / n
            M2[k]   += delta * (pred[k] - mean[k])
            
            # Store raw samples for angle keys
            if k in samples:
                samples[k].append(pred[k].numpy())

        del pred

    std = {k: tf.sqrt(M2[k] / (n - 1)) for k in mean}
    
    # Convert sample lists to arrays
    for k in samples:
        if samples[k]:
            samples[k] = np.concatenate(samples[k], axis=0)  # (n_samples, batch_size, ...)
    
    return mean, std, samples


class OODDetection:

    def __init__(self, model, feature_layer):

        self.model          = model
        self.feature_layer  = feature_layer
        self.feature_model = self.get_feature_layer()

    def get_feature_layer(self):

        if isinstance(self.feature_layer, (tuple, list)):
            outputs = [self.model.get_layer(feats).output for feats in self.feature_layer]
        else:
            outputs = self.model.get_layer(self.feature_layer).output

        feature_model = Model(
            inputs=self.model.input,
            outputs=outputs
            )       
        return feature_model
        
    def extract(self, X):
        feats = self.feature_model.predict(X, verbose=0)

        # If only one layer, wrap in list
        if not isinstance(feats, list):
            feats = [feats]

        # Concatenate channel-wise
        feats = np.concatenate(feats, axis=-1)

        # Flatten if conv tensors
        if feats.ndim > 2:
            feats = feats.reshape(feats.shape[0], -1)

        return feats


    @staticmethod
    def mahalanobis(feats, mean, cov_inv):
        diff = feats - mean
        return np.sqrt(np.einsum("bi,ij,bj->b", diff, cov_inv, diff))