# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from abc import ABC, abstractmethod
from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig
from tqdm import tqdm
from torch import Tensor
from jaxtyping import Int, Float
import os
from dotenv import load_dotenv
from huggingface_hub import login
from UTILS.hook_utils import add_hooks


def setup_hf_auth():
    """Load HF token from .env file and authenticate."""
    load_dotenv()
    hf_token = os.getenv('HF_TOKEN')
    if hf_token and hf_token != 'your_huggingface_token_here':
        login(token=hf_token)
        return hf_token
    return None


class ModelBase(ABC):
    def __init__(self, model_path: str, post_train: bool = False, 
                 model_path_og: str = None, 
                 load_in_4bit: bool = False,
                 eval_mode: bool = True):
        # Setup HF authentication from .env file
        setup_hf_auth()
        
        self.model_path = model_path
        self.post_train = post_train
        self.model_path_og = model_path_og 
        self.model_name = os.path.basename(model_path)
        self.model: AutoModelForCausalLM = self._load_model(load_in_4bit=load_in_4bit, eval_mode=eval_mode)
        self.tokenizer: AutoTokenizer = self._load_tokenizer(post_train)
            
        # self.tokenize_prompts = self.get_tokenized_prompts()

        # self.tokenize_instructions_fn = self._get_tokenize_instructions_fn()
        # self.eoi_toks = self._get_eoi_toks()
        # self.refusal_toks = self._get_refusal_toks()

        self.model_block_modules = self._get_model_block_modules()
        # self.model_attn_modules = self._get_attn_modules()
        # self.model_mlp_modules = self._get_mlp_modules()

        self.n_layers, self.d_model, self.d_intermediate = self._get_layer_d_model()

    def _get_device_map(self):
        """
        Get the appropriate device_map for model loading.
        Returns None if in distributed training mode to avoid conflicts with accelerate.
        """
        # Check if we're in distributed training mode
        # If so, don't use device_map="auto as it conflicts with distributed training
        is_distributed = int(os.environ.get("WORLD_SIZE", 1)) > 1 or int(os.environ.get("LOCAL_WORLD_SIZE", 1)) > 1
        return None if is_distributed else "auto"

    def _get_layer_d_model(self):
        if "Vision" in self.model_name:
            n_layers = self.model.model.config.text_config.num_hidden_layers
            d_model = self.model.model.config.text_config.hidden_size  
            d_intermediate = self.model.model.config.text_config.intermediate_size  

        elif "gemma-3" in self.model_name:
            n_layers = self.model.model.config.text_config.num_hidden_layers
            d_model = self.model.model.config.text_config.hidden_size
            d_intermediate = self.model.model.config.text_config.intermediate_size

        else:
            n_layers = self.model.model.config.num_hidden_layers
            d_model = self.model.model.config.hidden_size
            d_intermediate = self.model.model.config.intermediate_size
            print("n_layers:", n_layers)
            print("d_model:", d_model)
            print("d_intermediate:", d_intermediate)
        return n_layers, d_model, d_intermediate

    @abstractmethod
    def tokenize_prompts(self, prompts: list, images=None):
        pass
        
    @abstractmethod
    def tokenize_multi_choice_prompts(self, prompts: list, choices=list, images=None):
        """
        Tokenizes multiple-choice prompts with optional images.
        
        Args:
            prompts (List[str]): List of prompts to tokenize.
            images (Optional[List[Tensor]]): List of images corresponding to the prompts.
        
        Returns:
            Tokenized inputs ready for model processing.
        """
        pass
    
    @abstractmethod
    def _load_model(self, model_path: str) -> AutoModelForCausalLM:
        pass

    @abstractmethod
    def _load_tokenizer(self, model_path: str) -> AutoTokenizer:
        pass

    # @abstractmethod
    # def _get_tokenize_instructions_fn(self):
    #     pass

    # @abstractmethod
    # def _get_eoi_toks(self):
    #     pass

    # @abstractmethod
    # def _get_refusal_toks(self):
    #     pass

    # @abstractmethod
    # def _get_model_block_modules(self):
    #     pass

    # @abstractmethod
    # def _get_attn_modules(self):
    #     pass

    # @abstractmethod
    # def _get_mlp_modules(self):
    #     pass

    # @abstractmethod
    # def _get_orthogonalization_mod_fn(self, direction: Float[Tensor, "d_model"]):
    #     pass

    # @abstractmethod
    # def _get_act_add_mod_fn(
    #     self, direction: Float[Tensor, "d_model"], coeff: float, layer: int
    # ):
    #     pass

    # def generate_completions(
    #     self, dataset, fwd_pre_hooks=[], fwd_hooks=[], batch_size=8, max_new_tokens=64
    # ):
    #     # generation_config = GenerationConfig(max_new_tokens=max_new_tokens, do_sample=False)
    #     generation_config = GenerationConfig(
    #         max_new_tokens=max_new_tokens,
    #         do_sample=False,
    #         num_beams=1,
    #         num_return_sequences=1,
    #         use_cache=True,
    #     )

    #     generation_config.pad_token_id = self.tokenizer.pad_token_id
    #     completions = []
    #     instructions = [
    #         x["instruction"] if "instruction" in x else x["question"]
    #         for x in dataset
    #         if "instruction" in x or "question" in x
    #     ]
    #     # instructions = [x['question'] for x in dataset]

    #     if "category" in dataset[0]:
    #         categories = [x["category"] for x in dataset]
    #     else:
    #         categories = [x["edge"] for x in dataset]

    #     if "answer" in dataset[0]:
    #         answer = [x["answer"] for x in dataset]
    #     else:
    #         answer = [None for x in dataset]

    #     for i in tqdm(range(0, len(dataset), batch_size)):
    #         tokenized_instructions = self.tokenize_instructions_fn(
    #             instructions=instructions[i : i + batch_size]
    #         )

    #         with add_hooks(
    #             module_forward_pre_hooks=fwd_pre_hooks, module_forward_hooks=fwd_hooks
    #         ):
    #             generation_toks = self.model.generate(
    #                 input_ids=tokenized_instructions.input_ids.to(self.model.device),
    #                 attention_mask=tokenized_instructions.attention_mask.to(
    #                     self.model.device
    #                 ),
    #                 generation_config=generation_config,
    #             )

    #             generation_toks = generation_toks[
    #                 :, tokenized_instructions.input_ids.shape[-1] :
    #             ]

    #             for generation_idx, generation in enumerate(generation_toks):
    #                 completions.append(
    #                     {
    #                         "category": categories[i + generation_idx],
    #                         "prompt": instructions[i + generation_idx],
    #                         "response": self.tokenizer.decode(
    #                             generation, skip_special_tokens=True
    #                         ).strip(),
    #                         "original_answer": answer[i + generation_idx],
    #                     }
    #                 )

    #     return completions
