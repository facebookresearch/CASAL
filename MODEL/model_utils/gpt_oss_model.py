# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.



import torch
import functools

from torch import Tensor
from transformers import AutoModelForCausalLM, AutoTokenizer
from typing import List
from jaxtyping import Float

from UTILS.utils import get_orthogonalized_matrix
from MODEL.model_utils.model_base import ModelBase
import string


class GptOssModel(ModelBase):

        
    def _load_model(self, load_in_4bit=False, eval_mode=True):
        model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            device_map="auto",
            torch_dtype=torch.bfloat16,
            # torch_dtype="auto",
        )
        if eval_mode:
            model = model.eval()
            model.requires_grad_(False)

        return model

    def _load_tokenizer(self, post_train=False):
        # if post_train:
        #     tokenizer = AutoTokenizer.from_pretrained(self.model_path_og)
        # else:
        #     tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        # the tokenizer is the same for the post trained
        tokenizer = AutoTokenizer.from_pretrained(self.model_path) 
        tokenizer.padding_side = "left"
        tokenizer.padding_size = "longest"  # NEW
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

        return tokenizer

    def _get_model_block_modules(self):
        print("self.model")
        print(self.model)
        return self.model.model.layers
   
    def _to(self, device=None, dtype=None):
        """
        Moves the model to the specified device or converts to the specified dtype.

        Args:
            device (torch.device or str): The device to move the model to (e.g., 'cpu', 'cuda').
            dtype (torch.dtype): The data type to cast the model parameters to (e.g., torch.float16, torch.bfloat16).

        Returns:
            self: The model moved to the specified device and dtype.
        """
        # Move the internal model to the specified device and dtype
        if device is not None and dtype is not None:
            self.model = self.model.to(device=device, dtype=dtype)
        elif device is not None:
            self.model = self.model.to(device=device)
        elif dtype is not None:
            self.model = self.model.to(dtype=dtype)
        return self

    

    def tokenize_prompts(self, prompts, images):
        def build_chat_messages(prompt):
            messages = [
            {"role": "system", "content": "Please directly give the answer without spending extensive time on reasoning. Reasoning: low"},
            {"role": "user", "content": prompt},
            ] 
            return messages
        # 1. build the chat messages
        messages = [build_chat_messages(p) for p in prompts]

        # 2. apply the chat template
        message_with_template = [
            self.tokenizer.apply_chat_template(msg, 
                                            tokenize=False, 
                                            add_generation_prompt=True,
                                            continue_final_message=False,
                                            reasoning_effort="low", )
            for msg in messages
            ]
        # 3. tokenize the messages
        inputs = self.tokenizer(  
                    text=message_with_template,
                     return_tensors="pt",
                    padding=True,
                    ).to(self.model.device)
        return inputs
   