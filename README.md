# π-DOC: Predicting Images for the Dynamics Of globular Clusters

This repository implements the procedure for training the neural networks models described in [this paper](https://arxiv.org/abs/2103.05649).


![Schematic overview of π-DOC](docs/Architecture.pdf)



### Setup

Clone this repo, create and activate a virtual environment (tested with Python 3.9-3.12), and install the required packages:

```
python -m venv .pidoc
source .pidoc/bin/activate
pip install -r requirements.txt
```

Then, get the data (e.g., from [here](https://github.com/paolobianchini87/piDOC/tree/main/input_files)) and unzip it in the `data/` folder (or change the strucure/path accordingly in the config file).

### Train

The main function:
- `train_pidoc.py`: multi-GPU, includes several callbacks (such as saving the best model and applying early stopping), records the training history as a compact .csv file. 

To train the model, simply run:

```
python train_pidoc.py
```

Or check the default provided slurm scripts in `jobs/`

You can choose a configuration file (as a .yaml file in the `conf/` folder), such as `"CED"`. You can either change a parameter value in the file, or build a new config file, as you please.


### Evaluation and analysis

We also provide some helper functions in `helpers/` which can be used for the analysis. To analyse synthetic data see `predict.py`, and for real data see `predict_real.py`!


The `vizualization.ipynb` notebook (coming soon!) allows to easily plot some data and the training history.

Further analysis of the results is coming soon, but some is probably already available on [this repository](https://github.com/paolobianchini87/piDOC).



## Reference

```
@article{chardin2021pidoc,
    author = {Chardin, Jonathan and Bianchini, Paolo},
    title = {Predicting images for the dynamics of stellar clusters (π-DOC): a deep learning framework to predict mass, distance, and age of globular clusters},
    journal = {Monthly Notices of the Royal Astronomical Society},
    volume = {504},
    number = {4},
    pages = {5656-5670},
    year = {2021},
    month = {03},
    doi = {10.1093/mnras/stab737},
}
```