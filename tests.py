
import hydra
from omegaconf import DictConfig
import helpers.utils as utils


@hydra.main(config_path="conf", config_name="config", version_base=None)
def train(cfg: DictConfig):

    print(cfg.dset.version)
    utils.model_setup(cfg, cfg.verbose)


    print(cfg.dset.batch_size, type(cfg.dset.batch_size))

train()
