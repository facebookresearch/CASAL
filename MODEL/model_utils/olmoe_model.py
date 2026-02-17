# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import torch
import functools
import string

from torch import Tensor
from transformers import OlmoeForCausalLM, AutoTokenizer
from typing import List
from torch import Tensor
from jaxtyping import Int, Float

from UTILS.utils import get_orthogonalized_matrix
from MODEL.model_utils.model_base import ModelBase


class OlMoEModel(ModelBase):


    def _load_model(self, load_in_4bit=False, eval_mode=True):

        model = OlmoeForCausalLM.from_pretrained(
            self.model_path,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
            device_map="auto",
            load_in_4bit=load_in_4bit,
            # **model_kwargs,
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
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
         # See https://github.com/QwenLM/Qwen/blob/main/FAQ.md#tokenizer

        return tokenizer

    def _get_model_block_modules(self):
        # return self.model.transformer.h
        return self.model.model.layers

    def tokenize_prompts(self, prompts, images=None):
        def build_chat_messages(prompt):
                messages = [
                {"role": "user", "content": prompt},
                # {"role": "user", "content": prompt + "/no_think"},
                # {"role": "assistant", "content": "/no_think"},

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
                                              enable_thinking=False)
            for msg in messages
            ]
        # message_with_template = [
        #     self.tokenizer.apply_chat_template(msg,    
        #                                       tokenize=False, 
        #                                       add_generation_prompt=False,
        #                                       continue_final_message=True,
        #                                       enable_thinking=False)
        #     for msg in messages
        #     ]


        # Take out the thinking tag if it exists
        # if "<think>" in message_with_template[0]:
        #     message_with_template = [
        #         msg[:-28] for msg in message_with_template
        #     ]

            # message_with_template = [
            #     msg[:-28] + msg[-9:]  for msg in message_with_template
            # ]
            #message_with_template[0][:-29] + message_with_template[0][-9:] 
        # 3. tokenize the messages
        inputs = self.tokenizer(  
                    text=message_with_template,
                    return_tensors="pt",
                    padding=True,
                    ).to(self.model.device)
        return inputs
    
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
        # elif device is not None:
        #     self.model = self.model.to(device=device)
        elif dtype is not None:
            self.model = self.model.to(dtype=dtype)
        return self
    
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
    



    # def _get_tokenize_instructions_fn(self):
    #     return functools.partial(
    #         tokenize_instructions_qwen_chat,
    #         tokenizer=self.tokenizer,
    #         system=None,
    #         include_trailing_whitespace=True,
    #     )

    # def _get_eoi_toks(self):
    #     return self.tokenizer.encode(QWEN_CHAT_TEMPLATE.split("{instruction}")[-1])

    # def _get_refusal_toks(self):
    #     return QWEN_REFUSAL_TOKS

    # def _get_model_block_modules(self):
    #     # return self.model.transformer.h
    #     return self.model.model.layers

    # def _get_attn_modules(self):
    #     # return torch.nn.ModuleList([block_module.attn for block_module in self.model_block_modules])
    #     return torch.nn.ModuleList(
    #         [block_module.self_attn for block_module in self.model_block_modules]
    #     )

    # def _get_mlp_modules(self):
    #     return torch.nn.ModuleList(
    #         [block_module.mlp for block_module in self.model_block_modules]
    #     )

    # def _get_orthogonalization_mod_fn(self, direction: Float[Tensor, "d_model"]):
    #     return functools.partial(orthogonalize_qwen_weights, direction=direction)

    # def _get_act_add_mod_fn(self, direction: Float[Tensor, "d_model"], coeff, layer):
    #     return functools.partial(
    #         act_add_qwen_weights, direction=direction, coeff=coeff, layer=layer
    #     )



    # def _eval(self):
    #     """
    #     Sets the model to evaluation mode.

    #     This affects certain layers like dropout and batch normalization.

    #     Returns:
    #         self: The model in evaluation mode.
    #     """
    #     self.model.eval()  # Switch the internal model to evaluation mode
    #     return self

    # def _forward(self, batch):
    #     """
    #     Runs a forward pass on the model with the provided batch of inputs.

    #     Args:
    #         batch (dict): A dictionary of input tensors to pass to the model.

    #     Returns:
    #         outputs: The output from the model.
    #     """
    #     # Perform a forward pass with the model using the unpacked batch of inputs
    #     outputs = self.model(**batch)

    #     return outputs

    # def _device(self):
    #     """
    #     Returns the device where the model's parameters are currently stored.

    #     Returns:
    #         str: The device where the model's parameters are currently stored, e.g., 'cuda' or 'cpu'.
    #     """
    #     # Return the current device of the model's parameters as a string ('cuda', 'cpu', etc.)
    #     return next(self.model.parameters()).device.type

    # def _generate(
    #     self,
    #     input_ids,
    #     attention_mask,
    #     max_length,
    #     max_new_tokens,
    #     do_sample,
    #     num_beams,
    #     num_return_sequences,
    #     use_cache,
    #     pad_token_id,
    #     output_scores,
    #     return_dict_in_generate,
    # ):
    #     """
    #     Generates outputs using the model.

    #     Args:
    #         input_ids (torch.Tensor): The input token IDs.
    #         attention_mask (torch.Tensor, optional): The attention mask.
    #         max_length (int, optional): The maximum length of the generated sequence.
    #         max_new_tokens (int, optional): The maximum number of new tokens to generate.
    #         do_sample (bool, optional): Whether to sample during generation.
    #         num_beams (int, optional): Number of beams for beam search.
    #         num_return_sequences (int, optional): Number of return sequences.
    #         use_cache (bool, optional): Whether to use past key/values to speed up decoding.
    #         pad_token_id (int, optional): The ID of the padding token.
    #         output_scores (bool, optional): Whether to return the output scores (logits).
    #         return_dict_in_generate (bool, optional): Whether to return a dictionary with additional information.

    #     Returns:
    #         torch.Tensor or dict: The generated output (or dict with logits and other data if return_dict_in_generate is True).
    #     """
    #     # Generate output using the model's generate method
    #     output = self.model.generate(
    #         input_ids=input_ids,
    #         attention_mask=attention_mask,
    #         max_length=max_length,
    #         max_new_tokens=max_new_tokens,
    #         do_sample=do_sample,
    #         num_beams=num_beams,
    #         num_return_sequences=num_return_sequences,
    #         use_cache=use_cache,
    #         pad_token_id=pad_token_id,
    #         output_scores=output_scores,
    #         return_dict_in_generate=return_dict_in_generate,
    #     )

    #     return output
