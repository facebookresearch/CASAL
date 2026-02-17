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

# Fix for PyTorch dynamo cache size limit error
torch._dynamo.config.cache_size_limit = 128  # Increase from default 8 to 128
torch._dynamo.config.automatic_dynamic_shapes = False

import gc
import torch.optim as optim
import hydra
from itertools import chain
from pprint import pprint   
from MODEL.training_net_utils.training_net_utils import (
    prepare_training_net_wrapper,
)
from MODEL.model_utils.model_loader import load_model

from CASAL.activation_steering_training import (
    get_activations_to_train,
    prepare_activation_dataset_to_train,
    prepare_dataloader_position_embedding,
    train_multiple_layers, 
)
from CASAL.generate_directions import generate_steering_vector



from DATA.load_dataset_utils import (
     load_data_train_test,
     prepare_dataset,
     prepare_dataloader,
)

def get_position_embeddings_all(model_cfg, 
                                dataloader_positive, dataloder_negative):
    from MODEL.training_net_utils.attention import get_positional_embedding
    
    position_embeddings_all = []
    for batch in dataloader_positive:
        
        input_ids = batch["input_ids"]
        position_embeddings = get_positional_embedding(model_cfg, input_ids)
        cos, sin = position_embeddings
        position_embeddings_all.append((cos, sin))

    for batch in dataloder_negative:

        input_ids = batch["input_ids"]
        position_embeddings = get_positional_embedding(model_cfg, input_ids)
        cos, sin = position_embeddings
        position_embeddings_all.append((cos, sin))
    return position_embeddings_all


@hydra.main(version_base=None, config_path="../../CONFIG", config_name="entity")
def run_training(cfg):

  
    # ------------------------------------------------------------------------------------------------
    ################################## 0. PREPARATION ##################################
    # ------------------------------------------------------------------------------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 0.1 CONFIGS
    cfg.model_name = os.path.basename(cfg.model_path)

    pprint(cfg)
    epoch= cfg.epoch
    task_name = cfg.task_name
    model_name = cfg.model_name
    positions = cfg.positions
    layer_idx_list = cfg.layer_modified
    coeff_list = cfg.coeff_list
    steer_type = cfg.steer_type
    steer_type = cfg.steer_type
    train_module = cfg.train_module
    save_checkpoint = cfg.save_checkpoint
    entity_type = cfg.entity_type
    known_unknown_split = cfg.known_unknown_split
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
    print(f"Model loaded: {model_name} on device {device}")

    # -------------------------------------------------------------------------------------------------
    ################################## 1. CONSTRUCT STEERING VECTOR ##################################
    # -------------------------------------------------------------------------------------------------
    print("Constructing steering vectors...")
    
    data_positive, data_negative = load_data_train_test(cfg, 
                                                        split="steering_vector",
                                                        task_name_test=cfg.task_name,
                                                        entity_types=cfg.entity_types_train, 
                                                        entity_type=cfg.entity_type, 
                                                        )
    dataset_positive, dataset_negative= prepare_dataset(data_positive, data_negative)
    dataloader_positive, dataloader_negative =  prepare_dataloader(cfg, model_base, 
                                                                    dataset_positive, dataset_negative)

    candidate_steering_vectors_positive_addition, candidate_steering_vectors_negative_addition = generate_steering_vector(
        cfg, model_base, dataloader_positive,
                         dataloader_negative,
                         steering_training="training",

    )  # ['n_pos n_layer d_model']
     
    steering_vectors_positive_addition = []
    steering_vectors_negative_addition = []
    for layer_index in layer_idx_list:
        steering_vectors_positive_addition.append(candidate_steering_vectors_positive_addition[layer_index, :])  # list of length 1 if layer_idx_lie = [0,1]
        steering_vectors_negative_addition.append(candidate_steering_vectors_negative_addition[layer_index, :])  

    del candidate_steering_vectors_positive_addition, candidate_steering_vectors_negative_addition
    gc.collect()
    torch.cuda.empty_cache()

    # # # # ------------------------------------------------------------------------------------------------
    # # ################################# 2. GET TRAINING ACTIVATION DATA #################################
    # # # #------------------------------------------------------------------------------------------------
    print("Getting activations for training...")
    # Load the forget and retain datasets
    data_positive, data_negative = load_data_train_test(cfg,
                                                        split="train",
                                                        task_name_test=cfg.task_name,
                                                        entity_types=cfg.entity_types_train,
                                                        entity_type=cfg.entity_type, )
    dataset_positive, dataset_negative= prepare_dataset(data_positive, data_negative)
    dataloader_positive, dataloader_negative =  prepare_dataloader(cfg, model_base, 
                                                                    dataset_positive, dataset_negative)
    # print(f"number of positive samples for training: {len(data_positive['question'])}")
    # print(f"number of negative samples for training: {len(data_negative['question'])}")

    # Get activations for training
    (
        harmless_input_list,
        harmless_target_list,
        harmful_input_list,
        harmful_target_list,
    ) = get_activations_to_train(
        cfg,
        layer_idx_list,
        model_base,
        data_positive, data_negative,
        dataloader_positive, dataloader_negative,
        steering_vectors_positive_addition,
        steering_vectors_negative_addition,
        coeff_list,
        device,
    )

    # # ------------------------------------------------------------------------------------------------
    # #############################  3. TRAINING THE SUBMODULE   #################################
    # # ------------------------------------------------------------------------------------------------
    # 3.1 Prepare the train loader
    print("Preparing the train loader...")
    print(f"number of positive inputs {harmless_input_list[0].shape[0]} ")
    print(f"number of negative inputs {harmful_input_list[0].shape[0]} ")
    print(f"number of positive targets {harmless_target_list[0].shape[0]} ")
    print(f"number of negative targets {harmful_target_list[0].shape[0]} ")

    train_loader = prepare_activation_dataset_to_train(cfg, 
                                                       harmless_input_list, harmless_target_list,
                                                       harmful_input_list, harmful_target_list
                                                       ) 
    # 3.2 Prepare the model to train
    training_net_prep = prepare_training_net_wrapper(cfg)
    estimated_net_list = training_net_prep(cfg, model_base=model_base,
                                           device=device,
                                           layer_idx_list=layer_idx_list,
                                           init_model_list=None,
                                           model_config=model_base.model.config,
                                           lora_r=cfg.lora_r,
                                           )
    
    # 3.3 Optimizer and scheduler
    optimizer = optim.AdamW(
        chain(*[model.parameters() for model in estimated_net_list]), lr=cfg.lr
    )
    scheduler = optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.9)
    
    # 3.4 Train the model
    print("Training the model...")

    train_multiple_layers(
        model_base, layer_idx_list, 
        estimated_net_list,
        train_loader,
        optimizer,
        scheduler,
        device=device,
        num_epochs=cfg.num_epochs,
        dtype=model_base.model.config.torch_dtype,
        cfg=cfg,
        model_config=model_base.model.config,
        save_checkpoint=save_checkpoint,
        save_every_n_epochs=cfg.save_every_n_epochs,
    )

if __name__ == "__main__":
    print("start entity training")
    run_training()
