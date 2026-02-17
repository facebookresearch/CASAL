# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# import torch
# import functools

# from transformers import MllamaForConditionalGeneration, AutoProcessor
# from typing import List
# from torch import Tensor
# from jaxtyping import Int, Float

# from UTILS.utils import get_orthogonalized_matrix
# from MODEL.model_utils.model_base import ModelBase

# # Llama 3 chat templates are based on
# # - https://llama.meta.com/docs/model-cards-and-prompt-formats/meta-llama-3/
# # <|begin_of_text|> is automatically added by the tokenizer

# class Llama3VisionModel(ModelBase):

#     def _load_model(self, load_in_4bit=False, eval_mode=True):

#         model = MllamaForConditionalGeneration.from_pretrained(
#             self.model_path,
#             torch_dtype=torch.bfloat16,
#             trust_remote_code=True,
#             device_map="auto",
#             load_in_4bit=load_in_4bit,
#         )
#         if eval_mode:
#             model = model.eval()
#             model.requires_grad_(False)

#         return model

#     def _load_tokenizer(self, post_train=False):
#         if post_train:
#             tokenizer = AutoProcessor.from_pretrained(self.model_path_og)

#         else:
#             tokenizer = AutoProcessor.from_pretrained(self.model_path)

#         tokenizer.tokenizer.padding_side = "left"
#         tokenizer.tokenizer.pad_token = tokenizer.tokenizer.eos_token
#         tokenizer.tokenizer.pad_token_id = tokenizer.tokenizer.eos_token_id

#         return tokenizer

#     def _get_model_block_modules(self):
#         return self.model.language_model.layers
        
#     def _to(self, device=None, dtype=None):
#         """
#         Moves the model to the specified device or converts to the specified dtype.

#         Args:
#             device (torch.device or str): The device to move the model to (e.g., 'cpu', 'cuda').
#             dtype (torch.dtype): The data type to cast the model parameters to (e.g., torch.float16, torch.bfloat16).

#         Returns:
#             self: The model moved to the specified device and dtype.
#         """
#         # Move the internal model to the specified device and dtype
#         if device is not None and dtype is not None:
#             self.model = self.model.to(device=device, dtype=dtype)
#         elif device is not None:
#             self.model = self.model.to(device=device)
#         elif dtype is not None:
#             self.model = self.model.to(dtype=dtype)
#         return self

#     def tokenize_prompts(self, prompts, images):
#         def build_chat_messages(prompt):
#                 messages = [
#                     {"role": "user", "content": [
#                         {"type": "image"},
#                         {"type": "text", "text": prompt}
#                     ]}
#                 ]
#                 return messages
#         # 1. build the chat messages
#         messages = [build_chat_messages(p) for p in prompts]
#         # 2. apply the chat template
#         message_with_template = [
#             self.tokenizer.apply_chat_template(msg, 
#                                             tokenize=False, 
#                                             add_generation_prompt=True,
#                                             continue_final_message=False,)
#             for msg in messages
#             ]
#         # 3. tokenize the messages
#         # make sure the images is in nested list
#         images = [[image] for image in images]
#         inputs = self.tokenizer(  
#                     images,
#                     message_with_template,
#                     return_tensors="pt",
#                     padding=True,
#                     add_special_tokens=False,
#                     ).to(self.model.device)
#         return inputs
    