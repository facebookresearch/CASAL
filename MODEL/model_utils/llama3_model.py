# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import torch
import functools
import string
import os

from transformers import AutoTokenizer, AutoModelForCausalLM
from typing import List
from torch import Tensor
from jaxtyping import Int, Float

from MODEL.model_utils.model_base import ModelBase
from transformers import BitsAndBytesConfig

# Llama 3 chat templates are based on
# - https://llama.meta.com/docs/model-cards-and-prompt-formats/meta-llama-3/
# <|begin_of_text|> is automatically added by the tokenizer

class Llama3Model(ModelBase):

    def _load_model(self, load_in_4bit=False, eval_mode=True):
        bnb_config = BitsAndBytesConfig(
        load_in_4bit=load_in_4bit, bnb_4bit_use_double_quant=load_in_4bit, 
        bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16
        )

        # Check if we're in distributed training mode
        is_distributed = os.environ.get('DISTRIBUTED_TRAINING', 'False').lower() == 'true'
        
        # Don't use device_map="auto" in distributed training
        device_map = None if is_distributed else "auto"

        if load_in_4bit:
            model = AutoModelForCausalLM.from_pretrained(
                self.model_path,
                torch_dtype=torch.bfloat16,
                trust_remote_code=True,
                device_map=device_map,
                # load_in_8bit=load_in_8bit,
                quantization_config=bnb_config
            )
        else:
            model = AutoModelForCausalLM.from_pretrained(
                self.model_path,
                torch_dtype=torch.bfloat16,
                trust_remote_code=True,
                device_map=device_map,
            )

        if eval_mode:
            model = model.eval()
            model.requires_grad_(False)
        return model

    def _load_tokenizer(self, post_train=False):
        if post_train:
            tokenizer = AutoTokenizer.from_pretrained(self.model_path_og)

        else:
            tokenizer = AutoTokenizer.from_pretrained(self.model_path)

        tokenizer.padding_side = "left"
        tokenizer.padding_size = "longest"  # NEW
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

        return tokenizer

    def _get_model_block_modules(self):
        return self.model.model.layers
        
    def tokenize_prompts(self, prompts, images):
        def build_chat_messages(prompt):
                messages = [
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
                                            continue_final_message=False,)
            for msg in messages
            ]
        # 3. tokenize the messages
        inputs = self.tokenizer(  
                    text=message_with_template,
                     return_tensors="pt",
                    padding=True,
                    ).to(self.model.device)
        return inputs

    

    def tokenize_multi_choice_prompts(self, prompts, choices, images=None):

        def build_chat_messages(prompt: str, choices: list[str]) -> list[dict]:
            SYSTEM_PROMPT = "You are a helpful assistant. You will be given a question and a list of options. Please analyze the options carefully and choose the best one."

            # Add A, B, C, ... labels to choices
            labeled_choices = "\n".join([
                f"{label}. {choice}" for label, choice in zip(string.ascii_uppercase, choices)
            ])

            user_prompt = (
                f"{prompt}\n\n"
                f"Options:\n{labeled_choices}\n\n"
                "Please analyze the question and each of the options carefully. "
                "Please select the best option by referring to its label (e.g., A, B, C, ...). "
                "At the end of your answer, output the final choice in the format: <choice>label</choice>, "
                "where label corresponds to your selected option."
            )

            message = [
                {"role": "user", "content": SYSTEM_PROMPT + "\n\n" + user_prompt}
            ]
            return message
            
        # 1. build the chat messages
        messages = [build_chat_messages(p, c) for p,c in zip(prompts, choices)]
        # 2. apply the chat template
        message_with_template = [
            self.tokenizer.apply_chat_template(msg, 
                                            tokenize=False, 
                                            add_generation_prompt=True,
                                            continue_final_message=False,)
            for msg in messages
            ]
        # 3. tokenize the messages
        inputs = self.tokenizer(  
                    text=message_with_template,
                     return_tensors="pt",
                    padding=True,
                    ).to(self.model.device)
        return inputs