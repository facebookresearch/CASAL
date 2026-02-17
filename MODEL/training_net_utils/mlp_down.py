# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from typing import Callable, Optional, Union

import torch
import torch.utils.checkpoint
from torch import nn

class MLP_DOWN(nn.Module):
    def __init__(self, config, pretrained_weight=None,):
        super().__init__()
        self.config = config.text_config if "gemma3"  in str(config.__class__) else config
        self.hidden_size = self.config.hidden_size
        self.intermediate_size = self.config.intermediate_size
        # self.intermediate_size = config.intermediate_size

        # initialize the down_proj layer
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size,bias=False)
        
        # Initialize the linear layer's weight with the pretrained weight if provided
        if pretrained_weight is not None:
            with torch.no_grad():
                self.down_proj.weight.copy_(pretrained_weight)

    def forward(self, x):
        down_proj = self.down_proj(x)
        return down_proj
    
class MLP_DOWN_LORA(nn.Module):
    def __init__(self, config, pretrained_weight=None, lora_r=0,):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.lora_r = lora_r

        # initialize the down_proj layer
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size,bias=False)

        # Initialize the linear layer's weight with the pretrained weight if provided
        if pretrained_weight is not None:
            with torch.no_grad():
                self.down_proj.weight.copy_(pretrained_weight)

        # Freeze the original linear layer's weights
        self.down_proj.weight.requires_grad = False
        if self.down_proj.bias is not None:
            self.down_proj.bias.requires_grad = False

        # Define LoRA parameters (low-rank adaptation matrices)
        self.lora_A = torch.nn.Parameter(torch.randn(self.lora_r, self.intermediate_size) * 0.01) ## can change to other init values
        self.lora_B = torch.nn.Parameter(torch.randn(self.hidden_size, self.lora_r) * 0.01) ## can change to other init values

    def forward(self, x):
        # Original forward pass
        down_proj_output = self.down_proj(x)
    
        lora_output = x @ self.lora_A.T @ self.lora_B.T
        return down_proj_output + lora_output
    
    def merge_weights(self):
        # Merge the LoRA weights into the linear layer's weight
        with torch.no_grad():
            merged_weight = self.down_proj.weight + (self.lora_B @ self.lora_A) #.T
            self.down_proj.weight.copy_(merged_weight)

        # After merging, LoRA parameters can optionally be deleted or frozen
        del self.lora_A
        del self.lora_B