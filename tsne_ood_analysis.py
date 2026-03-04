"""
t-SNE analysis for understanding OOD detection in pi-DOC.
Compares real GC data with training/validation/test mock images in feature space.
"""

import os
os.environ["KERAS_BACKEND"] = "tensorflow"

import hydra
from omegaconf import DictConfig
import joblib

import numpy as np
import tensorflow as tf
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
import inspect

from pandas import read_csv
from astropy.table import Table

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, Normalize, ListedColormap
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch

from helpers2.analysis import load_model
import helpers2.eval as pidoc_eval
import helpers2.generator2 as gen
import helpers2.utils as utils
from helpers2.constants import *


def load_ood_components(cfg):
    """Load pre-trained OOD detection components."""
    ood_path = os.path.join(cfg.out_dir, cfg.out_mod, cfg.ood.path)
    
    if not os.path.exists(ood_path):
        raise ValueError(f"OOD path not found: {ood_path}")
    
    ipca = joblib.load(os.path.join(ood_path, "ood_ipca.joblib"))
    mean = np.load(os.path.join(ood_path, "ood_mean.npy"))
    cov_inv = np.load(os.path.join(ood_path, "ood_cov_inv.npy"))
    tau_ood = np.load(os.path.join(ood_path, "ood_threshold.npy"))
    
    print(f"Loaded OOD components from {ood_path}")
    print(f"  - PCA dimensions: {ipca.n_components}")
    print(f"  - OOD threshold: {tau_ood:.4f}")
    
    return ipca, mean, cov_inv, tau_ood

def get_gc_properties(generator, filters, **kwargs):
    props = {
        'age': [],
        'dis': [],
        'ell': [],
        'p_a': [],
        'mass': [],
        'split': [],
    }
    for f in filters:
        props[f'm{f}'] = []
        props[f'b{f}'] = []

    properties = kwargs.get('properties', None)
    if properties is None:
        properties = props

    for batch_idx in range(len(generator)):
        generator[batch_idx]

        batch_size = len(generator.age)

        properties['age'].append(generator.age)
        properties['dis'].append(generator.dis)
        properties['ell'].append(generator.ell)
        properties['p_a'].append(generator.p_a)
        properties['mass'].append(np.log10(np.nansum(10**generator.mass, axis=(1, 2, 3))))

        # Todo: Rhalf?
        for f_idx, f in enumerate(filters):
            gc_in_lums = utils.m2L(generator.clean_mags[..., f_idx], generator.dis[:,None,None], f)
            total_lums = np.nansum(gc_in_lums, axis=(1, 2))
            total_mags = utils.L2m(total_lums, generator.dis, f)
            properties[f'm{f}'].append(total_mags)

            bk_in_cps = np.nansum(generator.backs[..., f_idx], axis=(1, 2))
            total_bks = utils.cps2mags(
                bk_in_cps,
                generator.photf[:, f_idx],
                generator.photzpt[:, f_idx],
            )
            properties[f'b{f}'].append(total_bks)

        properties['split'].append([generator.split] * batch_size)

    return properties


def extract_features_from_generator(
    generator, 
    ood_detector, 
    ipca,
    mean,
    cov_inv,
    data_label,
    max_samples=None
):
    """
    Extract PCA-reduced features from a data generator.
    Returns features, OOD scores, and metadata.
    """
    all_features = []
    all_ood_scores = []
    n_samples_loaded = 0
    
    print(f"\nExtracting features from {data_label}...")
    
    for i in range(len(generator)):
        X, _ = generator[i]
        
        # Extract raw features
        raw_feats = ood_detector.extract(X)
        
        # Apply PCA
        feats_pca = ipca.transform(raw_feats)
        
        # Compute OOD score (Mahalanobis distance)
        ood_scores = pidoc_eval.OODDetection.mahalanobis(feats_pca, mean, cov_inv)
        
        all_features.append(feats_pca)
        all_ood_scores.extend(ood_scores)
        n_samples_loaded += len(feats_pca)
        
        if max_samples is not None and n_samples_loaded >= max_samples:
            # Trim to exact max_samples
            excess = n_samples_loaded - max_samples
            if excess > 0:
                all_features[-1] = all_features[-1][:-excess]
                all_ood_scores = all_ood_scores[:-excess]
            break
        
        if (i + 1) % max(1, len(generator) // 10) == 0:
            print(f"  Processed {min(n_samples_loaded, max_samples or n_samples_loaded)} samples...")
    
    features = np.vstack(all_features)
    ood_scores = np.array(all_ood_scores[:features.shape[0]])
    
    print(f"  Extracted {features.shape[0]} samples with shape {features.shape}")
    print(f"  OOD scores: min={ood_scores.min():.4f}, mean={ood_scores.mean():.4f}, max={ood_scores.max():.4f}")
    
    return features, ood_scores, n_samples_loaded


def load_real_data_features(
    cfg,
    ood_detector,
    ipca,
    mean,
    cov_inv,
    **kwargs
):
    """Load and extract features from real GC data."""
    print("\nLoading real GC data...")
    
    # Load real data
    try:        
                        
        real_data = gen.RealData(
            cfg.dset.data_dir,        
            cfg.dset.filters,
            cfg.dset.subresolution,
            cfg.dset.cmdresolution,
            cfg.dset.smoothing,
            cfg.dset.smooth_all,
            use_extinction = cfg.dset.use_extinction,
            cstd = cfg.std_col,
            GCpath = cfg.dset.GC_dir
            )
        
        print(f"  Loaded {real_data.Nimgs} real GC images")
        
        # Normalize to match expected input format
        real_X = real_data.x_set
        
        # Extract features - X should be a tuple/list for the model
        raw_feats = ood_detector.extract([real_X])  # Extract expects list
        feats_pca = ipca.transform(raw_feats)
        ood_scores = pidoc_eval.OODDetection.mahalanobis(feats_pca, mean, cov_inv)
        
        print(f"  Extracted {feats_pca.shape[0]} real samples")
        print(f"  OOD scores: min={ood_scores.min():.4f}, mean={ood_scores.mean():.4f}, max={ood_scores.max():.4f}")
        
        return feats_pca, ood_scores
        
    except Exception as e:
        print(f"  Warning: Could not load real data: {e}")
        print(f"  Continuing without real data...")
        return None, None


def run_tsne(all_features, perplexity=30, n_iter=1000, random_state=42):
    """Run t-SNE on combined features."""
    print(f"\nRunning t-SNE with perplexity={perplexity}, n_iter={n_iter}...")
    print(f"  Input shape: {all_features.shape}")

    tsne_kwargs = dict(
        n_components=2,
        perplexity=perplexity,
        random_state=random_state,
        verbose=1,
    )

    tsne_sig = inspect.signature(TSNE.__init__).parameters
    if "max_iter" in tsne_sig:
        tsne_kwargs["max_iter"] = n_iter
    else:
        tsne_kwargs["n_iter"] = n_iter

    tsne = TSNE(**tsne_kwargs)
    
    features_2d = tsne.fit_transform(all_features)
    print(f"  t-SNE output shape: {features_2d.shape}")
    
    return features_2d


def create_multipanel_plots(
    features_2d,
    all_labels,
    all_ood_scores,
    tau_ood,
    save_path
):
    """
    Create multipanel t-SNE visualizations.
    
    Panel 1: All data with histogram coloring
    Panel 2: Data type (obs vs simulated)
    Panel 3: Real data split by OOD classification
    """
    
    os.makedirs(save_path, exist_ok=True)
    
    # Create figure with 3 subplots
    fig = plt.figure(figsize=(20, 6))
    
    # Normalize coordinates for better visualization
    x_min, x_max = features_2d[:, 0].min(), features_2d[:, 0].max()
    y_min, y_max = features_2d[:, 1].min(), features_2d[:, 1].max()
    
    # ---- Panel 1: All data with sample count density ----
    ax1 = plt.subplot(1, 3, 1)
    
    # Create hexbin for density
    hb = ax1.hexbin(
        features_2d[:, 0], 
        features_2d[:, 1],
        gridsize=30,
        cmap='YlOrRd',
        mincnt=1,
        norm=LogNorm()
    )
    
    ax1.set_xlabel('t-SNE 1', fontsize=12)
    ax1.set_ylabel('t-SNE 2', fontsize=12)
    ax1.set_title('Sample Density (All Data)', fontsize=13, fontweight='bold')
    cb1 = plt.colorbar(hb, ax=ax1)
    cb1.set_label('Count', fontsize=11)
    ax1.grid(alpha=0.3)
    
    # ---- Panel 2: Data source (Real vs Mock) ----
    ax2 = plt.subplot(1, 3, 2)
    
    mask_real = all_labels == 'real'
    mask_mock = all_labels != 'real'
    
    # Plot mock data in background
    ax2.scatter(
        features_2d[mask_mock, 0],
        features_2d[mask_mock, 1],
        c='lightgray',
        alpha=0.3,
        s=10,
        label='Mock data'
    )
    
    # Plot real data on top
    if np.any(mask_real):
        ax2.scatter(
            features_2d[mask_real, 0],
            features_2d[mask_real, 1],
            c='red',
            alpha=0.7,
            s=50,
            edgecolors='darkred',
            linewidth=1,
            label='Real GCs'
        )
    
    ax2.set_xlabel('t-SNE 1', fontsize=12)
    ax2.set_ylabel('t-SNE 2', fontsize=12)
    ax2.set_title('Real vs Mock Data', fontsize=13, fontweight='bold')
    ax2.legend(fontsize=11)
    ax2.grid(alpha=0.3)
    
    # ---- Panel 3: Real data with OOD classification ----
    ax3 = plt.subplot(1, 3, 3)
    
    # Color by train/val/test
    colors = {'train': '#1f77b4', 'val': '#ff7f0e', 'test': '#2ca02c'}
    for data_type in ['train', 'val', 'test']:
        mask = all_labels == data_type
        if np.any(mask):
            ax3.scatter(
                features_2d[mask, 0],
                features_2d[mask, 1],
                c=colors[data_type],
                alpha=0.5,
                s=30,
                label=data_type,
                edgecolors='none'
            )
    
    # Highlight real data
    if np.any(mask_real):
        ax3.scatter(
            features_2d[mask_real, 0],
            features_2d[mask_real, 1],
            c='red',
            alpha=0.8,
            s=100,
            edgecolors='darkred',
            linewidth=1.5,
            marker='*',
            label='Real GCs',
            zorder=100
        )
    
    ax3.set_xlabel('t-SNE 1', fontsize=12)
    ax3.set_ylabel('t-SNE 2', fontsize=12)
    ax3.set_title('Training vs Real Data', fontsize=13, fontweight='bold')
    ax3.legend(fontsize=10, loc='best')
    ax3.grid(alpha=0.3)
    
    plt.tight_layout()
    save_file = os.path.join(save_path, 'tsne_analysis_multipanel.png')
    plt.savefig(save_file, dpi=300, bbox_inches='tight')
    print(f"\nSaved multipanel plot to {save_file}")
    plt.close()
    
    # ---- Additional figure: Real data with OOD scores ----
    if np.any(mask_real):
        fig2, ax = plt.subplots(figsize=(10, 8))
        
        # Background: mock data
        ax.scatter(
            features_2d[mask_mock, 0],
            features_2d[mask_mock, 1],
            c='lightgray',
            alpha=0.2,
            s=5,
        )
        
        # Real data colored by OOD score
        real_ood_scores = all_ood_scores[mask_real]
        scatter = ax.scatter(
            features_2d[mask_real, 0],
            features_2d[mask_real, 1],
            c=real_ood_scores,
            cmap='RdYlGn_r',
            s=200,
            edgecolors='black',
            linewidth=1.5,
            alpha=0.8,
            vmin=real_ood_scores.min(),
            vmax=real_ood_scores.max()
        )
        
        # Add threshold line
        ax.axhline(y=tau_ood, color='red', linestyle='--', linewidth=2, alpha=0.5, label=f'OOD threshold ({tau_ood:.2f})')
        
        ax.set_xlabel('t-SNE 1', fontsize=12)
        ax.set_ylabel('t-SNE 2', fontsize=12)
        ax.set_title('Real GC Data: OOD Scores', fontsize=13, fontweight='bold')
        
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('Mahalanobis Distance (OOD Score)', fontsize=11)
        
        # Add legend for threshold
        ax.legend(fontsize=11)
        ax.grid(alpha=0.3)
        
        plt.tight_layout()
        save_file2 = os.path.join(save_path, 'tsne_real_ood_scores.png')
        plt.savefig(save_file2, dpi=300, bbox_inches='tight')
        print(f"Saved real OOD scores plot to {save_file2}")
        plt.close()


def print_statistics(
    all_labels,
    all_ood_scores,
    tau_ood,
    features_2d
):
    """Print statistics about the data and OOD detection."""
    
    print("\n" + "="*70)
    print("DATA SUMMARY STATISTICS")
    print("="*70)
    
    # Count data types
    unique_labels, counts = np.unique(all_labels, return_counts=True)
    print("\nSample counts by data type:")
    for label, count in zip(unique_labels, counts):
        pct = 100 * count / len(all_labels)
        print(f"  {label:15s}: {count:8d} samples ({pct:5.2f}%)")
    
    total_samples = len(all_labels)
    print(f"  {'TOTAL':15s}: {total_samples:8d} samples")
    
    # OOD statistics
    print("\nOOD Score statistics (Mahalanobis distance):")
    print(f"  Threshold (tau): {tau_ood:.4f}")
    print(f"  Global min:      {all_ood_scores.min():.4f}")
    print(f"  Global mean:     {all_ood_scores.mean():.4f}")
    print(f"  Global max:      {all_ood_scores.max():.4f}")
    print(f"  Global std:      {all_ood_scores.std():.4f}")
    
    # OOD scores per data type
    print("\nOOD scores by data type:")
    for label in unique_labels:
        mask = all_labels == label
        scores = all_ood_scores[mask]
        n_ood = np.sum(scores > tau_ood)
        n_in = len(scores) - n_ood
        
        print(f"\n  {label}:")
        print(f"    Mean OOD score:    {scores.mean():.4f}")
        print(f"    Std OOD score:     {scores.std():.4f}")
        print(f"    In-distribution:   {n_in:6d} ({100*n_in/len(scores):5.2f}%)")
        print(f"    Out-of-dist (OOD): {n_ood:6d} ({100*n_ood/len(scores):5.2f}%)")
    
    # t-SNE statistics
    print("\nt-SNE coordinates statistics:")
    print(f"  X range: [{features_2d[:, 0].min():.2f}, {features_2d[:, 0].max():.2f}]")
    print(f"  Y range: [{features_2d[:, 1].min():.2f}, {features_2d[:, 1].max():.2f}]")
    print(f"  X std:   {features_2d[:, 0].std():.2f}")
    print(f"  Y std:   {features_2d[:, 1].std():.2f}")
    
    print("\n" + "="*70)


@hydra.main(config_path="conf", config_name="CED", version_base=None)
def main(cfg: DictConfig):
    """Main t-SNE analysis pipeline."""
    
    print("\n" + "="*70)
    print("pi-DOC t-SNE OOD Analysis")
    print("="*70)
    
    # Setup model
    print("\nLoading model...")
    model, ngpus = load_model(cfg)
    filters = [f.upper() for f in cfg.dset.filters]
    
    # Load OOD detection components
    ipca, mean, cov_inv, tau_ood = load_ood_components(cfg)
    
    # Initialize OOD detector
    OOD = pidoc_eval.OODDetection(
        model=model,
        feature_layer=cfg.ood.feature_layer
    )
    
    # Extract features from mock data
    print("\n" + "-"*70)
    print("MOCK DATA ANALYSIS")
    print("-"*70)
    
    all_features_list   = []
    all_labels_list     = []
    all_ood_scores_list = []
    properties = None
    
    # Training data
    train_gen = gen.DataGenerator(
        cfg.dset.data_dir,
        cfg.dset.n_train_set,
        cfg.ood.batch_size * ngpus,
        'train',
        filters,
        cfg.dset.subresolution,
        cfg.dset.cmdresolution,
        cfg.dset.smoothing,
        use_extinction=cfg.dset.use_extinction,
        xtra=cfg.dset.dataset,
        cstd=cfg.std_col
    )

   
    properties = get_gc_properties(train_gen, filters, properties=properties)

    feats_train, scores_train, n_train = extract_features_from_generator(
        train_gen, OOD, ipca, mean, cov_inv, "Training Data",
        max_samples=None  # Use all training data
    )
    all_features_list.append(feats_train)
    all_labels_list.extend(['train'] * len(feats_train))
    all_ood_scores_list.extend(scores_train)
    
    # Validation data
    val_gen = gen.DataGenerator(
        cfg.dset.data_dir,
        cfg.dset.n_val_set,
        cfg.ood.batch_size * ngpus,
        'val',
        filters,
        cfg.dset.subresolution,
        cfg.dset.cmdresolution,
        cfg.dset.smoothing,
        use_extinction=cfg.dset.use_extinction,
        xtra=cfg.dset.dataset,
        cstd=cfg.std_col
    )
    
    properties = get_gc_properties(val_gen, filters, properties=properties)

    feats_val, scores_val, n_val = extract_features_from_generator(
        val_gen, OOD, ipca, mean, cov_inv, "Validation Data",
        max_samples=None
    )
    all_features_list.append(feats_val)
    all_labels_list.extend(['val'] * len(feats_val))
    all_ood_scores_list.extend(scores_val)
    
    # Test data (if available)
    
    test_gen = gen.DataGenerator(
        cfg.dset.data_dir,
        cfg.dset.n_test_set,
        cfg.ood.batch_size * ngpus,
        'test',
        filters,
        cfg.dset.subresolution,
        cfg.dset.cmdresolution,
        cfg.dset.smoothing,
        use_extinction=cfg.dset.use_extinction,
        xtra=cfg.dset.dataset,
        cstd=cfg.std_col
    )

    properties = get_gc_properties(test_gen, filters, properties=properties)

    feats_test, scores_test, n_test = extract_features_from_generator(
        test_gen, OOD, ipca, mean, cov_inv, "Test Data",
        max_samples=None
    )
    all_features_list.append(feats_test)
    all_labels_list.extend(['test'] * len(feats_test))
    all_ood_scores_list.extend(scores_test)

    # Real data
    print("\n" + "-"*70)
    print("REAL DATA ANALYSIS")
    print("-"*70)
    

    feats_real, scores_real = load_real_data_features(cfg, OOD, ipca, mean, cov_inv)
    
    if feats_real is not None:
        all_features_list.append(feats_real)
        all_labels_list.extend(['real'] * len(feats_real))
        all_ood_scores_list.extend(scores_real)
    
    # Combine all features
    all_features = np.vstack(all_features_list)
    all_labels = np.array(all_labels_list)
    all_ood_scores = np.array(all_ood_scores_list)
    
    print(f"\nCombined data shape: {all_features.shape}")
    
    # Run t-SNE
    print("\n" + "-"*70)
    print("t-SNE COMPUTATION")
    print("-"*70)
    
    # Adjust perplexity based on dataset size
    n_samples = len(all_features)
    perplexity = min(30, max(5, n_samples // 1000))
    
    features_2d = run_tsne(all_features, perplexity=perplexity, n_iter=1000)
    
    # Create visualizations
    print("\n" + "-"*70)
    print("VISUALIZATION")
    print("-"*70)
    
    save_path = os.path.join(cfg.out_dir, cfg.out_mod, 'tsne_analysis')
    os.makedirs(save_path, exist_ok=True)
    create_multipanel_plots(features_2d, all_labels, all_ood_scores, tau_ood, save_path)
    
    # Print statistics
    print_statistics(all_labels, all_ood_scores, tau_ood, features_2d)
    
    # Save outputs
    print("\nSaving results...")
    np.save(os.path.join(save_path, 'tsne_features_2d.npy'), features_2d)
    np.save(os.path.join(save_path, 'labels.npy'), all_labels)
    np.save(os.path.join(save_path, 'ood_scores.npy'), all_ood_scores)
    
    if properties is not None and len(properties.get("age", [])) > 0:

        for key, values in properties.items():
            if len(values) == 0:
                properties[key] = np.array([])
            else:
                properties[key] = np.concatenate(values)
                
        print(properties['age'].shape)
        dtype = [(k, 'f4') for k in properties.keys() if k != 'split'] + [('split', 'U16')]
        n_rows = len(properties['age'])
        arr = np.empty(n_rows, dtype=dtype)
        for name, _ in dtype:
            arr[name] = np.asarray(properties[name])

        np.save(os.path.join(save_path, 'tsne_properties.npy'), arr)


    print(f"Results saved to {save_path}")
    print("\n" + "="*70)
    print("t-SNE analysis complete!")
    print("="*70)


if __name__ == '__main__':
    main()
