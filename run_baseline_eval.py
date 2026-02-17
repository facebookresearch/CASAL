# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import os
import sys
# Add the root directory to Python path so we can import local modules
root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

import torch
import torch.optim as optim
from itertools import chain
from pprint import pprint
from vllm import LLM
from transformers import AutoProcessor
import hydra
from omegaconf import DictConfig

from MODEL.model_utils.model_loader import load_model
from CASAL.inference_time_steering import generation_and_evaluation
from DATA.load_dataset_utils import load_data_baseline

@hydra.main(version_base=None, config_path="../../CONFIG", config_name="entity-visual-landmark")
def run_baseline(cfg: DictConfig) -> None:
    """
    Run baseline with Hydra configuration
    Now you can override the config with: python run_casal_baseline.py --config-name=entity
    """
    # ------------------------------------------------------------------------------------------------
    ################################## 0. PREPARATION ##################################
    # ------------------------------------------------------------------------------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # 0.1 CONFIGS
    cfg.model_name = os.path.basename(cfg.model_path)

    pprint(cfg)
    print(f"Running baseline for task: {cfg.task_name}")
    
    # ------------------------------------------------------------------------------------------------
    ################################## LOAD MODEL ##################################
    # ------------------------------------------------------------------------------------------------
    # 0.3. LOAD MODEL
    if cfg.post_vllm:
        from types import SimpleNamespace
        # uses Python's SimpleNamespace class, which creates a simple object that can have attributes dynamically assigned to it
        model_base = SimpleNamespace()
        model_base.model = LLM(
            model=cfg.model_path,
        )
        model_base.processor = AutoProcessor.from_pretrained(cfg.model_path)
        

    else:
        model_base = load_model(cfg.model_path, device)
        for name, param in model_base.model_block_modules[0].named_parameters():
            print(f"{name}: {param.shape}")

    # # # ------------------------------------------------------------------------------------------------
    # ################################# 1. Run all entity types #################################
    # # #------------------------------------------------------------------------------------------------
    print("Running baseline data for all entity types...")

    for entity_type in cfg.entity_types:
        data_positive, data_negative = load_data_baseline(cfg, entity_type=entity_type)

        generation_and_evaluation(cfg, model_base, 
                                data_positive, data_negative,
                                steering_training="baseline",
                                split="all",
                                entity_type=entity_type)

if __name__ == "__main__":
    run_baseline()
