# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from transformers.models.llama.modeling_llama import LlamaAttention
import torch
from torch import nn
from typing import Callable, Optional, Union
from functools import wraps
import sys
import typing
import math

if sys.version_info >= (3, 11):
    Unpack = typing.Unpack
else:
    import typing_extensions
    Unpack = typing_extensions.Unpack
from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding    
from transformers.models.gemma.modeling_gemma import GemmaRotaryEmbedding    

from typing import Tuple



def get_positional_embedding(config, input_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Generate positional embeddings using Llama's rotary position embedding.

    This function creates rotary position embeddings for the input tokens using the
    LlamaRotaryEmbedding mechanism. It generates position IDs for all positions
    and computes the cosine and sine components for rotary embedding:

    freqs = torch.einsum("...i,j->...ij", t, rotary_emb.inv_freq.to(input_ids.device))
    i: The last dimension of the first tensor (seq_len)
    j: The only dimension of the second tensor (inv_freq_dim)
    result.shape = [batch_size, seq_len, inv_freq_dim]
    This einsum creates an outer product between each position and each inverse frequency
    For each position in each sequence, it multiplies that position value by every inverse frequency, creating the frequency matrix needed for rotary position embedding.


    Returns:
        Tuple[torch.Tensor, torch.Tensor]: A tuple containing:
            - cos: Cosine components of the rotary embedding of shape
              (batch_size, sequence_length, head_dim)
            - sin: Sine components of the rotary embedding of shape
              (batch_size, sequence_length, head_dim)
    """
    batch_size, seq_len = input_ids.shape
    position_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).repeat(batch_size, 1)

    rotary_emb = LlamaRotaryEmbedding(config=config)

    # Compute cos and sin manually following transformers implementation
    t = position_ids.float()
    # Ensure rotary_emb.inv_freq is on the same device as input_ids
    # i: The last dimension of the first tensor (seq_len)
    # j: The only dimension of the second tensor (inv_freq_dim)
    # result.shape = [batch_size, seq_len, inv_freq_dim]
    # This einsum creates an outer product between each position and each inverse frequency
    #  For each position in each sequence, it multiplies that position value by every inverse frequency, creating the frequency  matrix needed for rotary position embedding.
    freqs = torch.einsum("...i,j->...ij", t, rotary_emb.inv_freq.to(input_ids.device))
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = emb.cos()
    sin = emb.sin()
    return cos, sin

