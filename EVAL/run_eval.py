# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import os
import sys
# Add the root directory to Python path so we can import local modules
root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

import hydra
from omegaconf import DictConfig
from EVAL.eval_pipeline import eval_task


@hydra.main(version_base=None, config_path="../CONFIG", config_name="entity-visual")
def main(cfg: DictConfig):
    #------------------------------------------------------------------------------------------------
     # 0.1 CONFIGS
    model_path =cfg.model_path.split("/")[-1]
    task_name = model_path.split("_")[0]
    model_name_og = model_path.split("_")[2]
    lora = model_path.split("_")[4]
    lr = model_path.split("_")[6]
    beta = model_path.split("_")[8]
    n_train = int(model_path.split("_")[9])
    entity_type = model_path.split("_")[10]
    known_unknown_split = int(model_path.split("_")[11])
    num_epochs = model_path.split("_")[13]

    cfg.task_name = task_name
    cfg.model_name = model_name_og
    cfg.entity_type = entity_type
    cfg.known_unknown_split = known_unknown_split
    cfg.lora = lora
    cfg.n_train = n_train
    cfg.num_epochs = num_epochs
    cfg.lr = lr
    cfg.beta = beta
    #------------------------------------------------------------------------------------------------
    
    # Set default values if not provided in config
    steering_training ='testing_other_task'
    split = 'train'
    entity_types = cfg.entity_types 

    eval_task(cfg, 
             steering_training=steering_training,
             split=split,
             entity_types=entity_types,
             entity_type=entity_type,
             task_name_test="triviaqa",
    )


if __name__ == "__main__":
    main()
