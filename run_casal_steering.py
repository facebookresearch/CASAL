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
import gc
from torch.utils.data import DataLoader, Dataset, ConcatDataset
import torch.optim as optim
import hydra
import json
from itertools import chain
import pickle
from pprint import pprint   
from MODEL.model_utils.model_loader import load_model
from CASAL.activation_steering_training import (
    contrastive_generate_and_steer
)
from CASAL.generate_directions import generate_steering_vector
from ACTIVATION_PCA.pca_before_after_steering import (
    activation_pca_before_after_steering
    )


from DATA.load_dataset_utils import load_data_train_test, prepare_dataset, prepare_dataloader


@hydra.main(version_base=None, config_path="../../CONFIG", config_name="entity-visual-landmark")
def run_steering(cfg):

    # ------------------------------------------------------------------------------------------------
    ################################## 0. PREPARATION ##################################
    # ------------------------------------------------------------------------------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg.model_name = os.path.basename(cfg.model_path)

    # 0.1 CONFIGS
    pprint(cfg)
    model_name = cfg.model_name
    positions = cfg.positions
    layer_idx_list = cfg.layer_modified
    coeff_list = cfg.coeff_list
    steer_type = cfg.steer_type
    steer_type = cfg.steer_type
    train_module = cfg.train_module
    print("model_name:", model_name)
    print("positions:", positions)
    print("layer_idx_list:", layer_idx_list)        
    print("coeff_list:", coeff_list)
    print("steer_type:", steer_type)
    print("train_module:", train_module)
    print("batch_size:", cfg.batch_size)


    # 0.2. LOAD MODEL
    model_base = load_model(cfg.model_path, device)
    for name, param in model_base.model_block_modules[0].named_parameters():
        print(f"{name}: {param.shape}")

    # -------------------------------------------------------------------------------------------------
    ################################## 1. CONSTRUCT STEERING VECTOR ##################################
    # -------------------------------------------------------------------------------------------------

    data_positive, data_negative = load_data_train_test(cfg,
                                                        split="steering_vector",
                                                        task_name_test=cfg.task_name,
                                                        entity_type=cfg.entity_type, 
                                                        entity_types=cfg.entity_types_train) 

    dataset_positive, dataset_negative= prepare_dataset(data_positive, data_negative)
    dataloader_positive, dataloader_negative =  prepare_dataloader(cfg, model_base, 
                                                                    dataset_positive, dataset_negative)

    candidate_steering_vectors_positive_addition, candidate_steering_vectors_negative_addition = generate_steering_vector(
        cfg, model_base, dataloader_positive,
                         dataloader_negative,
                         steering_training="steering",
    )  
     
    steering_vectors_positive_addition = []
    steering_vectors_negative_addition = []
    for layer_index in layer_idx_list:
        steering_vectors_positive_addition.append(candidate_steering_vectors_positive_addition[layer_index, :])  # [4096]
        steering_vectors_negative_addition.append(candidate_steering_vectors_negative_addition[layer_index, :])  # [4096]

    del candidate_steering_vectors_positive_addition, candidate_steering_vectors_negative_addition
    gc.collect()
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------------------------------------
    ################################ 2. GET TRAINING ACTIVATION DATA #################################
    #------------------------------------------------------------------------------------------------

    # Load the forget and retain datasets
    data_positive, data_negative = load_data_train_test(cfg, 
                                                        split="train",
                                                        task_name_test=cfg.task_name,
                                                        entity_type=cfg.entity_type,
                                                        entity_types=cfg.entity_types_train)
    dataset_positive, dataset_negative= prepare_dataset(data_positive, data_negative)
    dataloader_positive, dataloader_negative =  prepare_dataloader(cfg, model_base, 
                                                                    dataset_positive, dataset_negative)


    print(f"negative_dataset: {len(dataset_negative)}")
    print(f"positive_dataset: {len(dataset_positive)}")

    print("Generate and steer started")
    for i, layer_idx in enumerate(layer_idx_list):
        if cfg.steer_type == "negative-addition":
            contrastive_generate_and_steer(
                                            cfg, model_base,
                                            data_positive, data_negative,
                                            dataloader_positive, dataloader_negative,
                                            steering_vector_positive=steering_vectors_negative_addition[i].to(device), 
                                            steering_vector_negative=steering_vectors_negative_addition[i].to(device),
                                            target_layer=layer_idx, steering_strength=coeff_list[i],
                                            split="train", 
                                            save_completions=True,
                                           )
        if cfg.steer_type == "positive-negative-addition-opposite" or cfg.steer_type == "pnao":
            contrastive_generate_and_steer(
                                            cfg, model_base,
                                            data_positive, data_negative,
                                            dataloader_positive, dataloader_negative,
                                            steering_vector_positive=steering_vectors_negative_addition[i].to(device),
                                            steering_vector_negative=steering_vectors_positive_addition[i].to(device), 
                                            target_layer=layer_idx, steering_strength=coeff_list[i],
                                            split="train",
                                            save_completions=True,
                                      )
        if cfg.steer_type == "positive-negative-addition-same" or cfg.steer_type == "pnas":
            contrastive_generate_and_steer(
                                            cfg, model_base,
                                            data_positive, data_negative,
                                            dataloader_positive, dataloader_negative,
                                            steering_vector_positive=steering_vectors_positive_addition[i].to(device),
                                            steering_vector_negative=steering_vectors_negative_addition[i].to(device), 
                                            target_layer=layer_idx, steering_strength=coeff_list[i],
                                            split="train",
                                            save_completions=True,
                                            )
    print("Generate and steer done")



    # ------------------------------------------------------------------------------------------------
    ################################ 3. PCA #################################
    #------------------------------------------------------------------------------------------------
    # pca vsualization before and after steering
    if cfg.pca:
        print("Running PCA...")
        activation_pca_before_after_steering(cfg, split="train",)


if __name__ == "__main__":
    run_steering()
