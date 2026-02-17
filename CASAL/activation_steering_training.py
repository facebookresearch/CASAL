# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import torch

# Fix for PyTorch dynamo cache size limit error
torch._dynamo.config.cache_size_limit = 128  # Increase from default 8 to 128
torch._dynamo.config.automatic_dynamic_shapes = False

from torch.utils.data import DataLoader, Dataset, ConcatDataset
import gc 
import torch.nn.functional as F
from tqdm import tqdm
import plotly.express as px
import pandas as pd
import plotly.io as pio
import os
import json
import copy
from itertools import chain

# PEFT imports for LoRA integration
from peft import LoraConfig, get_peft_model, TaskType
from peft.utils import prepare_model_for_kbit_training

# from ACTIVATION_PCA.activation_pca import get_contrastive_activation_pca_before_after
from CASAL.inference_time_steering import (
    activation_cache_all_layers, contrastive_generate_and_steer)
from UTILS.hook_utils import get_activations_pre_hook, get_activations_post_hook




def get_activation_fn(cfg):
    if cfg.train_module == "mlp-down":
        return get_activations_mlp_down
    elif cfg.train_module == "mlp-up":
        return get_activations_mlp
    elif cfg.train_module == "block":
        return get_activations_block
    elif cfg.train_module == "mlp":     
        return get_activations_mlp
    elif cfg.train_module == "experts" or cfg.train_module == "experts-up" or cfg.train_module == "experts-down":     
        return get_activations_mlp_moe
    elif cfg.train_module == "attention":     
        return get_activations_attention


def get_activations_mlp_up(
    cfg,
    model_base,
    target_layer,
    dataloader_positive,
    dataloader_negative,
):
    pre_mlp_down_negative, _, _ = activation_cache_all_layers(
        cfg,
        model_base=model_base,
        dataloader=dataloader_negative,
        hook_fn=get_activations_pre_hook,
        pre_post_hook="pre",
        cache_module="mlp_up",
    )

    pre_mlp_down_positive, _, _ = activation_cache_all_layers(
        cfg,
        model_base=model_base,
        dataloader=dataloader_positive,
        hook_fn=get_activations_pre_hook,
        pre_post_hook="pre",
        cache_module="mlp_up",
    )

    pre_post_attention_layernorm_negative, _, _ = activation_cache_all_layers(
        cfg,
        model_base=model_base,
        dataloader=dataloader_negative,
        hook_fn = get_activations_pre_hook,
        pre_post_hook="pre",
        cache_module="post_attention_layernorm",

    )

    pre_post_attention_layernorm_positive, _, _ = activation_cache_all_layers(
        cfg,
        model_base=model_base,
        dataloader=dataloader_positive,
        hook_fn = get_activations_pre_hook,
        pre_post_hook="pre",
        cache_module="post_attention_layernorm",
    )


    return (
        pre_mlp_down_positive[target_layer],
        pre_mlp_down_negative[target_layer],
        pre_post_attention_layernorm_positive[target_layer],
        pre_post_attention_layernorm_negative[target_layer],
    )


def get_activations_mlp_down(
    cfg,
    model_base,
    target_layer,
    dataloader_positive,
    dataloader_negative,
):
    # after mlp-down
    pre_mlp_down_negative, _, _ = activation_cache_all_layers(
        cfg,
        model_base=model_base,
        dataloader=dataloader_negative,
        hook_fn=get_activations_pre_hook,
        pre_post_hook="pre",
        cache_module="mlp_down",
    )

    pre_mlp_down_positive, _, _ = activation_cache_all_layers(
        cfg,
        model_base=model_base,
        dataloader=dataloader_positive,
        hook_fn=get_activations_pre_hook,
        pre_post_hook="pre",
        cache_module="mlp_down",
    )

    # before mlp-down
    pre_post_attention_layernorm_negative, _, _ = activation_cache_all_layers(
        cfg,
        model_base=model_base,
        dataloader=dataloader_negative,
        hook_fn = get_activations_pre_hook,
        pre_post_hook="pre",
        cache_module="post_attention_layernorm",
    )

    pre_post_attention_layernorm_positive, _, _ = activation_cache_all_layers(
        cfg,
        model_base=model_base,
        dataloader=dataloader_positive,
        hook_fn = get_activations_pre_hook,
        pre_post_hook="pre",
        cache_module="post_attention_layernorm",
    )

    return (
        pre_mlp_down_positive[target_layer],
        pre_mlp_down_negative[target_layer],
        pre_post_attention_layernorm_positive[target_layer],
        pre_post_attention_layernorm_negative[target_layer],
    )


def get_activations_attention(
    cfg,
    model_base,
    target_layer,
    dataloader_positive,
    dataloader_negative,
):
    # input 

    input_negative, _, _ = activation_cache_all_layers(
        cfg,
        model_base=model_base,
        dataloader=dataloader_negative,
        hook_fn=get_activations_post_hook,
        pre_post_hook="post",
        cache_module= "input_layernorm",
        # hook_fn=get_activations_pre_hook,
        # pre_post_hook="pre",
        # cache_module= "block",
    )

    input_positive, _, _ = activation_cache_all_layers(
        cfg,
        model_base=model_base,
        dataloader=dataloader_positive,
        hook_fn=get_activations_post_hook,
        pre_post_hook="post",
        cache_module="input_layernorm", 
    )
    # residual early 
    residual_early_negative, _, _ = activation_cache_all_layers(
        cfg,
        model_base=model_base,
        dataloader=dataloader_negative,
        hook_fn=get_activations_pre_hook,
        pre_post_hook="pre",
        cache_module= "input_layernorm", 
    )

    residual_early_positive, _, _ = activation_cache_all_layers(
        cfg,
        model_base=model_base,
        dataloader=dataloader_positive,
        hook_fn=get_activations_pre_hook,
        pre_post_hook="pre",
        cache_module="input_layernorm", 
    )


    return (

        input_positive[target_layer],
        input_negative[target_layer],
        residual_early_positive[target_layer],
        residual_early_negative[target_layer],
    )



def get_activations_mlp(
    cfg,
    model_base,
    target_layer,
    dataloader_positive,
    dataloader_negative,
):
    
    # after attention
    gate_negative, _, _ = activation_cache_all_layers(
        cfg,
        model_base=model_base,
        dataloader=dataloader_negative,
        hook_fn=get_activations_post_hook,
        pre_post_hook="post",
        cache_module= "post_attention_layernorm", # "mlp", #
    )

    gate_positive, _, _ = activation_cache_all_layers(
        cfg,
        model_base=model_base,
        dataloader=dataloader_positive,
        hook_fn=get_activations_post_hook,
        pre_post_hook="post",
        cache_module="post_attention_layernorm", #"mlp", # 
    )

    # before entering mlp
    layernorm_2_negative, _, _ = activation_cache_all_layers(
        cfg,
        model_base=model_base,
        dataloader=dataloader_negative,
        hook_fn=get_activations_pre_hook,
        pre_post_hook="pre",
        cache_module="post_attention_layernorm",
    )

    layernorm_2_positive, _, _ = activation_cache_all_layers(
        cfg,
        model_base=model_base,
        dataloader=dataloader_positive,
        hook_fn=get_activations_pre_hook,
        pre_post_hook="pre",
        cache_module="post_attention_layernorm",
    )

    return (

        gate_positive[target_layer],
        gate_negative[target_layer],
        layernorm_2_positive[target_layer],
        layernorm_2_negative[target_layer],
    )

def get_activations_mlp_moe(
    cfg,
    model_base,
    target_layer,
    dataloader_positive,
    dataloader_negative,
):
    input_negative, _, _ = activation_cache_all_layers(
        cfg,
        model_base=model_base,
        dataloader=dataloader_negative,
        hook_fn=get_activations_post_hook,
        pre_post_hook="post",
        cache_module="post_attention_layernorm",
    )

    input_positive, _, _ = activation_cache_all_layers(
        cfg,
        model_base=model_base,
        dataloader=dataloader_positive,
        hook_fn=get_activations_post_hook,
        pre_post_hook="post",
        cache_module="post_attention_layernorm",
    )

    residual_early_negative, _, _ = activation_cache_all_layers(
        cfg,
        model_base=model_base,
        dataloader=dataloader_negative,
        hook_fn=get_activations_pre_hook,
        pre_post_hook="pre",
        cache_module="post_attention_layernorm",
    )

    residual_early_positive, _, _ = activation_cache_all_layers(
        cfg,
        model_base=model_base,
        dataloader=dataloader_positive,
        hook_fn=get_activations_pre_hook,
        pre_post_hook="pre",
        cache_module="post_attention_layernorm",
    )
    return (

        input_positive[target_layer],
        input_negative[target_layer],
        residual_early_positive[target_layer],
        residual_early_negative[target_layer],
    )



def get_activations_block(
    cfg,
    model_base,
    target_layer,
    dataloader_positive,
    dataloader_negative,
):
    block_negative, _, _ = activation_cache_all_layers(
        cfg,
        model_base=model_base,
        dataloader=dataloader_negative,
        hook_fn=get_activations_post_hook,
        pre_post_hook="post",
        cache_module="block",
    )

    block_positive, _, _ = activation_cache_all_layers(
        cfg,
        model_base=model_base,
        dataloader=dataloader_positive,
        hook_fn=get_activations_post_hook,
        pre_post_hook="post",
        cache_module="block",
    )

    return (
        block_positive[target_layer-1],
        block_negative[target_layer-1],
        block_positive[target_layer],
        block_negative[target_layer],
    )


def get_activations_to_train(
    cfg,
    layer_idx_list,
    model_base,
    data_positive, data_negative,
    dataloader_positive, dataloader_negative,
    direction_positive_addition, direction_negative_addition,
    coeff_list,
    device,
):
    # this is to prepare the data for training the estimated net
    # we need both forget dataset and remain dataset
    input_list_negative = []
    target_list_negative = []
    input_list_positive = []
    target_list_positive = []

    # loop to get the input and target for each layer
    for i, layer_idx in enumerate(layer_idx_list):

        activation_fn = get_activation_fn(cfg)

        
        activation_input_positive, activation_input_negative, activation_residual_early_positive, activation_residual_early_negative = activation_fn(
            cfg, model_base, layer_idx,
            dataloader_positive, dataloader_negative)

        ########### GENERATION AND STEER ###########
        if cfg.train_module == "attention":
            steer_module = "post_attention_layernorm"
            pre_post_hook = "pre"
        else:
            steer_module = "block"
            pre_post_hook = "post"
        print("Generate and steer started")
        if cfg.steer_type == "negative-addition" or cfg.steer_type == "na":
            activation_residual_late_positive, activation_residual_late_negative = contrastive_generate_and_steer(
                                        cfg, model_base,
                                        data_positive, data_negative,
                                        dataloader_positive, dataloader_negative,
                                        steering_vector_positive=direction_negative_addition[i].to(device), 
                                        steering_vector_negative=direction_negative_addition[i].to(device),
                                        target_layer=layer_idx, steering_strength=coeff_list[i],
                                        max_new_tokens=1,
                                        steer_module=steer_module, pre_post_hook=pre_post_hook
                                        )

        elif cfg.steer_type == "positive-addition" or cfg.steer_type == "pa":
            activation_residual_late_positive, activation_residual_late_negative = contrastive_generate_and_steer(
                                        cfg, model_base,
                                        data_positive, data_negative,
                                        dataloader_positive, dataloader_negative,
                                        steering_vector_positive=direction_positive_addition[i].to(device),
                                        steering_vector_negative=direction_positive_addition[i].to(device),
                                        target_layer=layer_idx, steering_strength=coeff_list[i],
                                        max_new_tokens=1,
                                        steer_module=steer_module, pre_post_hook=pre_post_hook
                                        )
            
        elif cfg.steer_type == "positive-negative-addition-same" or cfg.steer_type == "pnas":
            activation_residual_late_positive, activation_residual_late_negative = contrastive_generate_and_steer(
                                        cfg, model_base,
                                        data_positive, data_negative,
                                        dataloader_positive, dataloader_negative,
                                        steering_vector_positive=direction_positive_addition[i].to(device), 
                                        steering_vector_negative=direction_negative_addition[i].to(device),
                                        target_layer=layer_idx, steering_strength=coeff_list[i],
                                        max_new_tokens=1,
                                        steer_module=steer_module, pre_post_hook=pre_post_hook
                                        )
            
        elif cfg.steer_type == "positive-negative-addition-opposite" or cfg.steer_type == "pnao":
            activation_residual_late_positive, activation_residual_late_negative = contrastive_generate_and_steer(
                                        cfg, model_base,
                                        data_positive, data_negative,
                                        dataloader_positive, dataloader_negative,
                                        steering_vector_positive=direction_negative_addition[i].to(device),
                                        steering_vector_negative=direction_positive_addition[i].to(device), 
                                        target_layer=layer_idx, steering_strength=coeff_list[i],
                                        max_new_tokens=1,
                                        steer_module=steer_module, pre_post_hook=pre_post_hook
                                        )

        print("Generate and steer done")
        ########### FOR DEBUGGING ###########

        #prepare the data for training estimated net
        concat_input_positive, concat_target_positive, concat_input_negative, concat_target_negative =  prepare_activation_to_train(
                activation_input_positive,
                activation_residual_early_positive,
                activation_residual_late_positive,
                activation_input_negative,
                activation_residual_early_negative,
                activation_residual_late_negative,
            )

        input_list_negative.append(concat_input_negative)
        target_list_negative.append(concat_target_negative)
        input_list_positive.append(concat_input_positive)
        target_list_positive.append(concat_target_positive)


    return (
        input_list_positive, # a list of 2 if layer_idx_list = [0,1]
        target_list_positive,
        input_list_negative,
        target_list_negative,
    )
    

def prepare_activation_to_train(
                activation_input_positive,
                activation_residual_early_positive,
                activation_residual_late_positive,
                activation_input_negative,
                activation_residual_early_negative,
                activation_residual_late_negative,

):

    '''
    Converts input activations to detached tensors (to prevent backpropagation through them)
    '''
    # 1. prepare the negative data
    # (1). Detaches the pre_down_proj_activation_forget tensors from the computation graph to create inputs_forget.
    inputs_negative = [item.detach() for item in activation_input_negative]

    # (2) Detaches the post_down_proj_activation_forget tensors from the computation graph to create inputs_forget.
    outputs_negative_1 = [item.detach() for item in activation_residual_early_negative]
    outputs_negative_2 = [item.detach() for item in activation_residual_late_negative]
    
    # tensor of shape (layer, num_samples, d_model)
    concat_input_negative = torch.stack(inputs_negative)
    concat_negative_1 = torch.stack(outputs_negative_1)
    concat_negative_2 = torch.stack(outputs_negative_2)
    concat_target_negative = concat_negative_2 -concat_negative_1

    # 2. prepare the positive data
    # (1). Detaches the pre_down_proj_activation_forget tensors from the computation graph to create inputs_forget.
    inputs_positive = [item.detach() for item in activation_input_positive]

    # (2) Detaches the post_down_proj_activation_forget tensors from the computation graph to create inputs_forget.
    targets_positive_1 = [item.detach() for item in activation_residual_early_positive]
    targets_positive_2 = [item.detach() for item in activation_residual_late_positive]

    # tensor of shape (layer, num_samples, d_model)
    concat_input_positive = torch.stack(inputs_positive)
    concat_positive_1 = torch.stack(targets_positive_1)
    concat_positive_2 = torch.stack(targets_positive_2)
    concat_target_positive = concat_positive_2 -concat_positive_1

    return concat_input_positive, concat_target_positive, concat_input_negative, concat_target_negative 


class ActivationDataset_multiple_layers(Dataset):
    def __init__(self, inputs_list, targets_list):
        self.inputs_list = inputs_list
        self.targets_list = targets_list

    def __len__(self):
        return self.inputs_list[0].size(0)

    def __getitem__(self, idx):
        # return self.inputs_list[idx], self.targets_list[idx]
        return [inputs[idx] for inputs in self.inputs_list], [
            targets[idx] for targets in self.targets_list
        ]

class PositionalEmbeddings(Dataset):
    def __init__(self, positional_embeddings):
        self.positional_embeddings = positional_embeddings

    def __len__(self):
        return self.positional_embeddings[0].size(0)

    def __getitem__(self, idx):
        # return self.inputs_list[idx], self.targets_list[idx]
        # return [inputs[idx] for inputs in self.inputs_list], [
        #     targets[idx] for targets in self.targets_list
        # ]
        return [(pe[0][idx], pe[1][idx]) for pe in self.positional_embeddings]

def prepare_activation_dataset_to_train(cfg, 
                                        input_list_positive, target_list_positive, 
                                        input_list_negative, target_list_negative,
                                        
    ):


    # 2 Prepare the torch training dataset
    train_dataset_unknown = ActivationDataset_multiple_layers(
        input_list_negative, target_list_negative
    )
    train_dataset_known = ActivationDataset_multiple_layers(
        input_list_positive, target_list_positive
    )
    combined_dataset = ConcatDataset([train_dataset_known, train_dataset_unknown ])
    train_loader = DataLoader(combined_dataset, batch_size=cfg.batch_size_training, shuffle=True)

    del input_list_negative, target_list_negative, input_list_positive, target_list_positive
    gc.collect()
    torch.cuda.empty_cache()
    return train_loader

from MODEL.training_net_utils.attention import get_positional_embedding 
 
def prepare_dataloader_position_embedding(cfg, model_base, dataset_positive, dataset_negative):
    def collate_fn(batch):
        # Collect all questions and tokenize them together (with padding)
        questions = [item["question"] for item in batch]

        # Check if batch has images
        if batch and "image" in batch[0]:
            images = [item["image"] for item in batch]
        else:
            images = None

        # Tokenize all questions together - this handles padding automatically
        inputs = model_base.tokenize_prompts(questions, images)

        # Get position embeddings for the padded batch
        cos, sin = get_positional_embedding(model_base.model.config, inputs["input_ids"])

        return (cos, sin)
    combined_dataset = ConcatDataset([dataset_positive, dataset_negative ])

    dataloader_positional_embeddings = DataLoader(combined_dataset, 
                                        batch_size=cfg.batch_size, 
                                        shuffle=False, 
                                        collate_fn=collate_fn
                                )

    return dataloader_positional_embeddings


def update_transformer(cfg, model_base, 
                       updated_estimated_net_list,  
                       layer_idx_list):
        
    # 4.1 Update the new weight in the base model
    updated_model = copy.deepcopy(model_base)

    for i, layer_idx in enumerate(layer_idx_list):

        if cfg.train_module == "mlp-down":
            # updated_model.model_block_modules[layer_idx].mlp.down_proj.weight.data = (
            #     updated_estimated_net_list[i].down_proj.weight.data
            # )
            print("BEFORE updated_estimated_net_list")
            print(updated_model.model_block_modules[layer_idx].mlp.down_proj.weight.data[0,:10])
            if cfg.lora_r > 0:
                # Merge the LoRA weights into the linear layer's weight
                updated_estimated_net_list[i].merge_weights()
            updated_model.model_block_modules[layer_idx].mlp.down_proj.weight.data = (
                updated_estimated_net_list[i].down_proj.weight.data
            )
            print("AFTER updated_estimated_net_list")
            print(updated_model.model_block_modules[layer_idx].mlp.down_proj.weight.data[0,:10])

        elif cfg.train_module == "mlp-up":
            print("BEFORE updated_estimated_net_list UP_proj")
            print(updated_model.model_block_modules[layer_idx].mlp.up_proj.weight.data[0,:10])
            print("BEFORE updated_estimated_net_list DOWN_proj")
            print(updated_model.model_block_modules[layer_idx].mlp.down_proj.weight.data[0,:10])

            updated_model.model_block_modules[layer_idx].mlp.down_proj.weight.data = (
                updated_estimated_net_list[i].down_proj.weight.data
            )
            updated_model.model_block_modules[layer_idx].mlp.up_proj.weight.data = (
                updated_estimated_net_list[i].up_proj.weight.data
            )
            updated_model.model_block_modules[layer_idx].mlp.gate_proj.weight.data = (
                updated_estimated_net_list[i].gate_proj.weight.data
            )
            # updated_model.model_block_modules[layer_idx].mlp.act_fn.weight.data = (
            #     updated_estimated_net_list[i].act_fn.weight.data
            # )

            print("AFTER updated_estimated_net_list UP_proj")
            print(updated_model.model_block_modules[layer_idx].mlp.up_proj.weight.data[0,:10])
            print("AFTER updated_estimated_net_list DOWN_proj")
            print(updated_model.model_block_modules[layer_idx].mlp.down_proj.weight.data[0,:10])
        
        elif cfg.train_module == "mlp":

            print("BEFORE updated_estimated_net_list UP_proj")
            print(updated_model.model_block_modules[layer_idx].mlp.up_proj.weight.data[0,:10])
            print("BEFORE updated_estimated_net_list DOWN_proj")
            print(updated_model.model_block_modules[layer_idx].mlp.down_proj.weight.data[0,:10])

            print(f"is_equal = torch.equal( updated_model.model_block_modules[layer_idx].mlp.down_proj.weight.data,updated_estimated_net_list[i].down_proj.weight.data): {torch.equal( updated_model.model_block_modules[layer_idx].mlp.down_proj.weight.data,updated_estimated_net_list[i].down_proj.weight.data)}")
            updated_model.model_block_modules[layer_idx].mlp.down_proj.weight.data = (
                updated_estimated_net_list[i].down_proj.weight.data
            )
            print(f"is_equal = torch.equal( updated_model.model_block_modules[layer_idx].mlp.up_proj.weight.data,updated_estimated_net_list[i].up_proj.weight.data): {torch.equal( updated_model.model_block_modules[layer_idx].mlp.up_proj.weight.data, updated_estimated_net_list[i].up_proj.weight.data)}")
            updated_model.model_block_modules[layer_idx].mlp.up_proj.weight.data = (
                updated_estimated_net_list[i].up_proj.weight.data
            )
            print(f"is_equal = torch.equal( updated_model.model_block_modules[layer_idx].mlp.gate_proj.weight.data,updated_estimated_net_list[i].gate_proj.weight.data): {torch.equal( updated_model.model_block_modules[layer_idx].mlp.gate_proj.weight.data,updated_estimated_net_list[i].gate_proj.weight.data)}")
            updated_model.model_block_modules[layer_idx].mlp.gate_proj.weight.data = (
                updated_estimated_net_list[i].gate_proj.weight.data
            )
            # updated_model.model_block_modules[layer_idx].mlp.act_fn.weight.data = (
            #     updated_estimated_net_list[i].act_fn.weight.data
            # )

            print("AFTER updated_estimated_net_list UP_proj")
            print(updated_model.model_block_modules[layer_idx].mlp.up_proj.weight.data[0,:10])
            print("AFTER updated_estimated_net_list DOWN_proj")
            print(updated_model.model_block_modules[layer_idx].mlp.down_proj.weight.data[0,:10])
        
        elif cfg.train_module == "experts" or cfg.train_module == "experts-up" or cfg.train_module == "experts-down":

            print("BEFORE updated_estimated_net_list GATE")
            print(updated_model.model_block_modules[layer_idx].mlp.gate.weight.data[0,:10])
            print("BEFORE updated_estimated_net_list DOWN_proj")
            print(updated_model.model_block_modules[layer_idx].mlp.experts[0].down_proj.weight.data[0,:10])
            print("BEFORE updated_estimated_net_list UP_proj")
            print(updated_model.model_block_modules[layer_idx].mlp.experts[0].up_proj.weight.data[0,:10])
            print("BEFORE updated_estimated_net_list gate_proj")
            print(updated_model.model_block_modules[layer_idx].mlp.experts[0].gate_proj.weight.data[0,:10])
            
            print(f"is_equal = torch.equal( updated_model.model_block_modules[layer_idx].mlp.gate.weight.data,updated_estimated_net_list[i].gate.weight.data): {torch.equal( updated_model.model_block_modules[layer_idx].mlp.gate.weight.data,updated_estimated_net_list[i].gate.weight.data)}")
            updated_model.model_block_modules[layer_idx].mlp.gate.weight.data = (
                updated_estimated_net_list[i].gate.weight.data
            )
            for e in range(model_base.model.config.num_experts):
                print(f"expert:  {e}")
                print(f"is_equal = torch.equal( updated_model.model_block_modules[layer_idx].mlp.experts[e].up_proj.weight.data,updated_estimated_net_list[i].experts[e].up_proj.weight.data): {torch.equal( updated_model.model_block_modules[layer_idx].mlp.experts[e].up_proj.weight.data,updated_estimated_net_list[i].experts[e].up_proj.weight.data)}")
                updated_model.model_block_modules[layer_idx].mlp.experts[e].up_proj.weight.data = (
                    updated_estimated_net_list[i].experts[e].up_proj.weight.data
                ) 

                print(f"is_equal = torch.equal( updated_model.model_block_modules[layer_idx].mlp.experts[e].down_proj.weight.data,updated_estimated_net_list[i].experts[e].down_proj.weight.data): {torch.equal( updated_model.model_block_modules[layer_idx].mlp.experts[e].down_proj.weight.data,updated_estimated_net_list[i].experts[e].down_proj.weight.data)}")
                updated_model.model_block_modules[layer_idx].mlp.experts[e].down_proj.weight.data = (
                    updated_estimated_net_list[i].experts[e].down_proj.weight.data
                ) 
                print(f"is_equal = torch.equal( updated_model.model_block_modules[layer_idx].mlp.experts[e].gate_proj.weight.data,updated_estimated_net_list[i].experts[e].gate_proj.weight.data): {torch.equal( updated_model.model_block_modules[layer_idx].mlp.experts[e].gate_proj.weight.data, updated_estimated_net_list[i].experts[e].gate_proj.weight.data)}")  
                updated_model.model_block_modules[layer_idx].mlp.experts[e].gate_proj.weight.data = (
                updated_estimated_net_list[i].experts[e].gate_proj.weight.data
                )
            print("AFTER updated_estimated_net_list GATE")
            print(updated_model.model_block_modules[layer_idx].mlp.gate.weight.data[0,:10])
            print("AFTER updated_estimated_net_list DOWN_proj")
            print(updated_model.model_block_modules[layer_idx].mlp.experts[0].down_proj.weight.data[0,:10])
            print("AFTER updated_estimated_net_list UP_proj")
            print(updated_model.model_block_modules[layer_idx].mlp.experts[0].up_proj.weight.data[0,:10])    
            print("AFTER updated_estimated_net_list gate_proj")
            print(updated_model.model_block_modules[layer_idx].mlp.experts[0].gate_proj.weight.data[0,:10])
        
        elif cfg.train_module == "block":
            # Replace the entire transformer block instead of just the down_proj
            updated_model.model_block_modules[layer_idx] = updated_estimated_net_list[i]
    return updated_model

def update_model_and_save(cfg, model_base,
                           updated_estimated_net_list, layer_idx_list,
                           epoch=0, global_step= 0):
    # ------------------------------------------------------------------------------------------------
    #############################  4. UPDATE THE TRANSFORMER   #################################
    # ------------------------------------------------------------------------------------------------
    # if cfg.num_epochs == 1:
    #     n_train = global_step * cfg.batch_size_training
    #     print(f"global_step: {global_step}, batch_size_training: {cfg.batch_size_training}, n_train: {n_train}")
    #     # hub_name = f"{cfg.hf_username}/{cfg.task_name}_{cfg.model_name}_{cfg.train_module}_{cfg.steer_type}_layer_{cfg.layer_modified[0]}_{cfg.coeff_list[0]}_{cfg.entity_type}_{cfg.known_unknown_split}_{cfg.lr}_{n_train}_r_{cfg.lora_r}_{epoch}"
    #     hub_name = f"{cfg.hf_username}/{cfg.task_name}_{cfg.model_name}_{cfg.train_module}_{cfg.steer_type}_layer_{cfg.layer_modified[0]}_{cfg.coeff_list[0]}_{cfg.entity_type}_{cfg.known_unknown_split}_{cfg.lr}_{n_train}_{epoch}"

    # else:
    # hub_name = f"{cfg.hf_username}/{cfg.task_name}_{cfg.model_name}_{cfg.train_module}_{cfg.steer_type}_layer_{cfg.layer_modified[0]}_{cfg.coeff_list[0]}_{cfg.entity_type}_{cfg.known_unknown_split}_{cfg.lr}_{cfg.n_train}_r_{cfg.lora_r}_{epoch}"
    hub_name = f"{cfg.hf_username}/{cfg.task_name}_{cfg.model_name}_{cfg.train_module}_{cfg.steer_type}_layer_{cfg.layer_modified[0]}_{cfg.coeff_list[0]}_{cfg.entity_type}_{cfg.known_unknown_split}_{cfg.lr}_{cfg.n_train}_{epoch}"

    print(f"hub_name: {hub_name}")

    print("updating the transformer")
    # 1. update the transformer with the new weight
    updated_model = update_transformer(cfg, model_base, updated_estimated_net_list,  layer_idx_list)
    
    print("pushing the model to hub")
    # 2 upload the model to huggingface hub
    updated_model.model.push_to_hub(hub_name) 
    print(f"model updated and pushed to hub:{hub_name}")
   
    model_base.tokenizer.push_to_hub(hub_name)
    print(f"Pushing tokenizer to {hub_name}")

def train_multiple_layers(
    model_base, layer_idx_list,
    model_list, train_loader, optimizer, scheduler, device,
    num_epochs=100, dtype=torch.bfloat16, cfg=None, model_config=None,
    save_checkpoint=False,save_every_n_epochs=5,
):
    """
    Train a single layer fully connected network (original implementation).
    Use train_multiple_layers_with_lora() for LoRA-enhanced training.
    """
    for model in model_list:
        model.train()

    criterion = torch.nn.MSELoss()
    print(f"Running optimizer for all models together......")
    loss_all = []
    step_numbers = []
    global_step = 1
    
    for epoch in range(num_epochs):
        running_loss = 0.0
        with tqdm(
            total=len(train_loader), desc=f"Epoch [{epoch+1}/{num_epochs}]"
        ) as pbar:
            # Loop through the batches of the training data
            for inputs_list, targets_list in train_loader:
                # print(f"inputs: {inputs_list[0][0,0,:10]}")
                # print(f"inputs shape: {inputs_list[0].shape}")
                inputs_list = [input.to(device) for input in inputs_list]
                targets_list = [target.to(device) for target in targets_list]

                optimizer.zero_grad()  # Zero the gradients
                if cfg.train_module == "attention":
                    # Generate position embeddings dynamically based on actual input sequence length
                    batch_size, seq_len, hidden_dim = inputs_list[0].shape

                    # Create dummy input_ids with the correct shape for position embedding generation
                    dummy_input_ids = torch.zeros((batch_size, seq_len), dtype=torch.long, device=device)
                    cos, sin = get_positional_embedding(model_base.model.config, dummy_input_ids)
                    position_embedding = (cos.to(dtype), sin.to(dtype))

                    outputs_list = [
                        model(inputs.to(dtype), position_embedding, attention_mask=None) for model, inputs in zip(model_list, inputs_list)
                    ]
                else:
                    outputs_list = [
                        model(inputs.to(dtype)) for model, inputs in zip(model_list, inputs_list)
                    ]

                losses = [
                        criterion((outputs[0] if isinstance(outputs, tuple) else outputs).to(dtype), target.to(dtype))
                        for outputs, target in zip(outputs_list, targets_list)
                    ]
                
                loss = sum(losses)
                loss.backward()
                optimizer.step()

                # Track loss every 10 steps
                if global_step % 2 == 0:
                    loss_all.append(loss.item())
                    step_numbers.append(global_step)

                # Keep track of the running loss for the current epoch
                running_loss += loss.item()

                # Update tqdm progress bar
                pbar.update(1)
                pbar.set_postfix(loss=loss.item())
                global_step += 1
                print(f"global_step: {global_step}")

                # do not save checkpoint if training with LoRA!!
                if save_checkpoint and num_epochs == 1 and cfg.lora_r ==0:
                    print(f"global_step % cfg.save_every_n_steps == 0: {global_step % cfg.save_every_n_steps == 0}")
                    if global_step % cfg.save_every_n_steps == 0:
                        update_model_and_save(cfg, model_base,
                                            model_list, layer_idx_list, 
                                            epoch=epoch+1, global_step=global_step)
                   
            if scheduler is not None:
                scheduler.step()

        # Print the average loss for this epoch
        epoch_loss = running_loss / len(train_loader)
        print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {epoch_loss:.4f}")

        # Save the loss for every 5 epochs or the last epoch
        # do not save checkpoint if training with LoRA!!
        print(f"epoch: {epoch}")
        if save_checkpoint:
            if num_epochs>1 and epoch  % save_every_n_epochs == 0 and cfg.lora_r == 0:
                update_model_and_save(cfg, model_base,
                            model_list, layer_idx_list, 
                            epoch=epoch+1)

    print("Training completed!")
    plot_loss(cfg, step_numbers, loss_all, epoch=epoch+1)
    update_model_and_save(cfg, model_base,
                model_list, layer_idx_list, 
                epoch=epoch+1, global_step=global_step-1)
    return model_list

def plot_loss(cfg, steps, loss_all, epoch=0):

    hub_name = f"{cfg.hf_username}/{cfg.task_name}_{cfg.model_name}_{cfg.train_module}_{cfg.steer_type}_layer_{cfg.layer_modified[0]}_{cfg.coeff_list[0]}_{cfg.entity_type}_{cfg.known_unknown_split}_{cfg.lr}_{cfg.n_train}_{epoch}"
    save_name = hub_name.split("/")[-1]
    cfg.epoch = len(steps)  # Update to reflect number of data points
    # Sample data
    df = pd.DataFrame({
        "Step": steps,
        "Loss": loss_all
    })

    # Create line plot
    fig = px.line(df, x="Step", y="Loss", title="Loss")
    fig.update_layout(xaxis_title="Training Step")
    fig.update_layout(yaxis_title="Loss")
    fig.update_layout(title={
        'text': save_name,
    },)

    cfg.epoch = epoch
    if not os.path.exists(cfg.save_path_training):
        os.makedirs(cfg.save_path_training)

    pio.write_image(
        fig,
        cfg.save_path_training + os.sep + f"{cfg.model_name}_loss.pdf",
        )
    print(f"loss plot saved to {cfg.save_path_training}")


