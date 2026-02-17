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
import torch
from pprint import pprint
from vllm import LLM
from transformers import AutoProcessor
import hydra
from ACTIVATION_PCA.pca import activation_pca


@hydra.main(version_base=None, config_path="../CONFIG", config_name="entity")
def run_post_training(cfg):

    # ------------------------------------------------------------------------------------------------
    ################################## 0. PREPARATION ##################################
    # ------------------------------------------------------------------------------------------------
    # 0.1 CONFIGS
    model_path =cfg.model_path.split("/")[-1]
    task_name = model_path.split("_")[0]
    model_name_og = model_path.split("_")[1]
    train_module = model_path.split("_")[2] 
    steer_type = model_path.split("_")[3] 
    layer = int(model_path.split("_")[5])
    steering_strength = int(model_path.split("_")[6])
    entity_type = model_path.split("_")[7]
    known_unknown_split = int(model_path.split("_")[8])
    lr = float(model_path.split("_")[9])
    n_train = int(model_path.split("_")[10])
    epoch = int(model_path.split("_")[11])

    cfg.task_name = task_name
    cfg.model_name = model_name_og
    cfg.train_module = train_module
    cfg.steer_type = steer_type
    cfg.layer_modified = [layer]
    cfg.coeff_list = [steering_strength]
    cfg.entity_type = entity_type
    cfg.known_unknown_split = known_unknown_split
    cfg.lr = lr
    cfg.n_train = n_train
    # cfg.lora_r = lora_r
    cfg.epoch = epoch

    pprint(cfg)

    activation_pca(cfg, split=cfg.split, baseline_steering_training="training")





if __name__ == "__main__":
    run_post_training()