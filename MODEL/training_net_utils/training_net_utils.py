# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import torch
from torch.utils.data import Dataset
import torch.nn.functional as F
from tqdm import tqdm
import plotly.express as px
import pandas as pd
import plotly.io as pio
import os
import copy

import torch
import torch.nn.functional as F
from MODEL.training_net_utils.mlp_moe import (Qwen3MoeSparseMoeBlock, OlmoeSparseMoeBlock, GptOssMLP)
from MODEL.training_net_utils.mlp import (LlamaMLP, Gemma2MLP, Gemma3MLP, Qwen3MLP, Qwen2MLP)
from MODEL.training_net_utils.mlp_down import MLP_DOWN, MLP_DOWN_LORA
from MODEL.training_net_utils.mlp_up import (LlamaMLP_UP, Gemma2MLP_UP, Gemma3MLP_UP, Qwen3MLP_UP, Qwen2MLP_UP)
# from transformers.models.llama.modeling_llama import LlamaAttention

def prepare_training_net_wrapper(cfg):
    if cfg.train_module == "mlp-down":
        return prepare_training_net_list_mlp_down
    elif cfg.train_module == "mlp-up":
        return prepare_training_net_list_mlp_up
    elif cfg.train_module == "experts" or cfg.train_module == "experts-up" or cfg.train_module == "experts-down":
        return prepare_training_net_list_mlp_moe
    elif cfg.train_module == "mlp":
        return prepare_training_net_list_mlp
    elif cfg.train_module == "attention":
        return prepare_training_net_list_attention


def prepare_training_net_list_mlp_down(cfg, model_base,
    device, layer_idx_list, init_model_list=None, model_config=None, lora_r=0
):

    estimated_net_list = []
    if init_model_list is None:
        print("initialize the estimated net list with the model base MLP weight")
        for layer_idx in layer_idx_list:
            init_weight_dict = {}
            for name, param in model_base.model_block_modules[layer_idx].mlp.down_proj.named_parameters():
                # init_weight_dict["down_proj.weight"] = param.data.clone().detach()
                if lora_r > 0:
                    estimated_net = MLP_DOWN_LORA(config=model_config, 
                                                  pretrained_weight= param.data.clone().detach(),
                                                  lora_r=lora_r
                    )
                else:
                    estimated_net = MLP_DOWN(config=model_config,
                                             pretrained_weight= param.data.clone().detach(),
                    )
                # estimated_net.load_state_dict(init_weight_dict, strict=True)
                estimated_net = estimated_net.to(device, dtype=torch.bfloat16)
                estimated_net_list.append(estimated_net)

    return estimated_net_list


def prepare_training_net_list_mlp_up(cfg, model_base,
    device, layer_idx_list, init_model_list=None, model_config=None, lora_r=0
):

    estimated_net_list = []
    if init_model_list is None:
        print("initialize the estimated net list with the model base MLP weight")
        for layer_idx in layer_idx_list:
            transformer_weights = {}
            for name, param in model_base.model_block_modules[layer_idx].mlp.named_parameters():
                transformer_weights[name] = param.data.clone().detach()

            if "llama" in model_base.model_name.lower(): 
                estimated_net = LlamaMLP_UP( 
                        config=model_config,
                        )
            elif "gemma-2" in model_base.model_name.lower(): 
                estimated_net = Gemma2MLP_UP( 
                        config=model_config,
                        )
            elif "gemma-3" in model_base.model_name.lower(): 
                estimated_net = Gemma3MLP_UP( 
                        config=model_config,
                    )  
            elif "qwen-3" in model_base.model_name.lower(): 
                estimated_net = Qwen3MLP_UP( 
                        config=model_config,
                        )  
            elif "qwen2" in model_base.model_name.lower():
                estimated_net = Qwen2MLP_UP( 
                        config=model_config,
                        )
            estimated_net.load_state_dict(transformer_weights, strict=True)
            estimated_net = estimated_net.to(device, dtype=torch.bfloat16)

            estimated_net_list.append(estimated_net)
    return estimated_net_list


def prepare_training_net_list_mlp_moe(cfg, model_base,
    device, layer_idx_list, init_model_list=None, model_config=None, lora_r=0
):
    estimated_net_list = []
    if init_model_list is None:
        print("initialize the estimated net list with the model base MLP weight")
        for layer_idx in layer_idx_list:
            transformer_weights = {}
            for name, param in model_base.model_block_modules[layer_idx].mlp.named_parameters():
                # add detach() when cloning parameters to prevent gradient tracking issues
                transformer_weights[name] = param.data.clone().detach()

            if "Qwen3" in model_base.model_name: 
                learned_mlp = Qwen3MoeSparseMoeBlock( 
                                                    config=model_config, train_module=cfg.train_module
                                                    )
            elif "OLMoE" in model_base.model_name:
                learned_mlp = OlmoeSparseMoeBlock(
                                                 config=model_config, train_module=cfg.train_module
                                                 )
            elif "gpt-oss" in model_base.model_name:
                learned_mlp = GptOssMLP(
                                        config=model_config, train_module=cfg.train_module
                                     )
            # Initialize the new model with cloned weights
            learned_mlp.load_state_dict(transformer_weights, strict=True)
            # Move to correct device and dtype
            learned_mlp = learned_mlp.to(device, dtype=torch.bfloat16)
            
            estimated_net_list.append(learned_mlp)
    return estimated_net_list


def prepare_training_net_list_mlp(cfg, model_base,
    device, layer_idx_list, init_model_list=None, model_config=None, lora_r=0
):
    estimated_net_list = []
    if init_model_list is None:
        print("initialize the estimated net list with the model base MLP weight")
        for layer_idx in layer_idx_list:
            transformer_weights = {}
            for name, param in model_base.model_block_modules[layer_idx].mlp.named_parameters():
                transformer_weights[name] = param.data.clone().detach()

            if "llama" in model_base.model_name.lower(): 
                estimated_net = LlamaMLP( 
                        config=model_config,
                        )
            elif "gemma-2" in model_base.model_name.lower(): 
                estimated_net = Gemma2MLP( 
                        config=model_config,
                        )
            elif "gemma-3" in model_base.model_name.lower(): 
                estimated_net = Gemma3MLP( 
                        config=model_config,
                    )  
            elif "qwen-3" in model_base.model_name.lower(): 
                estimated_net = Qwen3MLP( 
                        config=model_config,
                        )   
            elif "qwen2" in model_base.model_name.lower(): 
                estimated_net = Qwen2MLP( 
                        config=model_config,
                        )   
            estimated_net.load_state_dict(transformer_weights, strict=True)
            estimated_net = estimated_net.to(device, dtype=torch.bfloat16)

            estimated_net_list.append(estimated_net)
    return estimated_net_list # list of 2 if the layer_idx_list = [0,1]


def prepare_training_net_list_attention(cfg, model_base,
    device, layer_idx_list, init_model_list=None, model_config=None, lora_r=0
):
    estimated_net_list = []
    if init_model_list is None:
        print("initialize the estimated net list with the model base attention weight")
        for layer_idx in layer_idx_list:
            transformer_weights = {}
            for name, param in model_base.model_block_modules[layer_idx].self_attn.named_parameters():
                transformer_weights[name] = param.data.clone().detach()

            if "llama" in model_base.model_name.lower(): 
                from transformers.models.llama.modeling_llama import LlamaAttention
                estimated_net = LlamaAttention( 
                        config=model_config, layer_idx=layer_idx
                        ) 
            elif "gemma" in model_base.model_name.lower():
                from transformers.models.gemma.modeling_gemma import GemmaAttention
                estimated_net = GemmaAttention( 
                        config=model_config, layer_idx=layer_idx
                        ) 
            estimated_net.load_state_dict(transformer_weights, strict=True)
            estimated_net = estimated_net.to(device, dtype=torch.bfloat16)

            estimated_net_list.append(estimated_net)
    return estimated_net_list # list of 2 if the layer_idx_list = [0,1]


def plot_loss( epochs,loss_all, cfg):

    # Sample data
    df = pd.DataFrame({
        "Epoch": epochs,
        "Loss": loss_all
    })
    save_name = f"{cfg.return_type}_{cfg.model_name}_{cfg.steer_type}_{cfg.positions}_layer_{cfg.layer_modified[0]}_strength_{cfg.coeff_list[0]}_{cfg.entity_type}_{cfg.known_unknown_split}"

    # Create line plot
    fig = px.line(df, x="Epoch", y="Loss", title="Loss")
    fig.update_layout(xaxis_title="Epoch")
    fig.update_layout(yaxis_title="Loss")
    fig.update_layout(    title={
        'text': save_name,
    },)

    pio.write_image(
        fig,
        cfg.save_path + os.sep + f"loss_{cfg.model_name}_loss.pdf",
        )
    print(f"loss plot saved to {cfg.save_path}")

# Gumbel-Softmax trick for mask selection
def gumbel_softmax_mask(logits, tau=1.0):
    # Using Gumbel-Softmax to sample differentiable selection of masks
    soft_masks = F.gumbel_softmax(logits, tau=tau, hard=True)
    return torch.sigmoid(soft_masks)
