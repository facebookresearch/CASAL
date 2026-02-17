# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import torch
import os
import gc
from typing import List
from jaxtyping import Float
from torch import Tensor
from tqdm import tqdm
import pickle
from UTILS.hook_utils import (
    add_hooks, get_activations_post_hook
    )
from MODEL.model_utils.model_base import ModelBase

# from CASAL.inference_time_steering import (
#     activation_cache_all_layers)

from CASAL.inference_time_steering import (
    activation_cache_all_layers)


# def get_mean_activations(
#     cfg,
#     model_base,
#     instructions,
# ):
#     torch.cuda.empty_cache()
#     if cfg.positions == "last":
#         positions = [-1]
#     batch_size = cfg.batch_size

#     model = model_base.model
#     block_modules = model_base.model_block_modules
#     n_layers = model_base.n_layers
#     d_model = model_base.d_model

#     # we store the mean activations in high-precision to avoid numerical issues
#     mean_activations = torch.zeros(
#         (n_layers, d_model), dtype=torch.float64, device=model.device
#     )
#     if cfg.steer_module == "mlp_down":
#         post_hooks = [
#             (
#                 block_modules[layer].mlp.down_proj,
#                 get_mean_activations_post_hook(
#                     layer=layer,
#                     cache=mean_activations,
#                     positions=positions,
#                 ),
#             )
#             for layer in range(n_layers)
#         ]
#     elif cfg.steer_module == "block":
#         post_hooks = [
#             (
#                 block_modules[layer],
#                 get_mean_activations_post_hook(
#                     layer=layer,
#                     cache=mean_activations,
#                     positions=positions,
#                 ),
#             )
#             for layer in range(n_layers)
#         ]

#     for i in tqdm(range(0, len(instructions), batch_size)):
#         # inputs = tokenize_instructions_fn(instructions=instructions[i : i + batch_size])
#         inputs = model_base.tokenize_prompts(instructions[i : i + batch_size])

#         with add_hooks(module_forward_pre_hooks=[], module_forward_hooks=post_hooks):
#             model(
#                 input_ids=inputs.input_ids.to(model.device),
#                 attention_mask=inputs.attention_mask.to(model.device),
#             )
#     return mean_activations

def get_mean_diff(
    cfg,
    model_base,
    dataloader_positive,
    dataloader_negative,
):
    
    post_activation_negative, _, _ = activation_cache_all_layers(
        cfg,
        model_base,
        dataloader_negative,
        hook_fn=get_activations_post_hook, 
        pre_post_hook="post", 
        cache_module="block",
        max_new_tokens=1,
    )
    mean_activations_negative = post_activation_negative.mean(dim=1)

    del post_activation_negative
    gc.collect()
    torch.cuda.empty_cache()

    post_activation_positive, _, _ = activation_cache_all_layers(
        cfg,
        model_base,
        dataloader_positive,
        hook_fn=get_activations_post_hook, 
        pre_post_hook="post", 
        cache_module="block",
        max_new_tokens=1,
    )

    
    mean_activations_positive = post_activation_positive.mean(dim=1)
    mean_diff_negative_addition: Float[Tensor, "n_layers 1 d_model"] = (
        mean_activations_negative - mean_activations_positive
    )

    mean_diff_positive_adddition: Float[Tensor, " n_layers 1 d_model"] = (
    mean_activations_positive - mean_activations_negative 
    )
    del post_activation_positive
    gc.collect()
    torch.cuda.empty_cache()
    
    return mean_diff_positive_adddition, mean_diff_negative_addition

def generate_directions(
    cfg,
    model_base: ModelBase,
    dataloader_positive,
    dataloader_negative,
):
    # if not os.path.exists(artifact_dir):
    #    os.makedirs(artifact_dir)

    mean_diff_positive_adddition, mean_diff_negative_addition = get_mean_diff(
        cfg,
        model_base,
        dataloader_positive,
        dataloader_negative,
    )


    assert mean_diff_positive_adddition.shape == (
        model_base.n_layers,
        1,
        model_base.d_model,
    )
    assert not mean_diff_positive_adddition.isnan().any()

    # torch.save(mean_diffs, f"{artifact_dir}/mean_diffs.pt")

    return mean_diff_positive_adddition, mean_diff_negative_addition

# def generate_candidate_directions(cfg, model_base, target_train, source_train):
#     """Generate and save candidate directions."""

#     mean_diffs_positive_addition, mean_diffs_negative_addition = generate_directions(
#         cfg,
#         model_base,
#         target_train,
#         source_train,
#         # artifact_dir=os.path.join(cfg.artifact_path(), "generate_directions")
#     )

#     return mean_diffs_positive_addition, mean_diffs_negative_addition


def generate_steering_vector(cfg, model_base, dataloader_positive, dataloader_negative,
                             steering_training="steering"):
    """Generate and save candidate directions."""
    # if type(dataset_negative) is list:
    #     quries_negative = [dataset_negative[i]["prompt"] for i in range(len(dataset_negative))]
    #     quries_positive = [dataset_positive[i]["prompt"] for i in range(len(dataset_positive))]
    # elif type(dataset_negative) is dict:
    #     quries_negative = dataset_negative["prompt"]
    #     quries_positive = dataset_positive["prompt"]

    mean_diff_positive_adddition, mean_diff_negative_addition = generate_directions(
        cfg,
        model_base,
        dataloader_positive,
        dataloader_negative,
    )

    # Save the mean differences as candidate steering vectors
    mean_diff = {
        "mean_diff_positive": mean_diff_positive_adddition.to(torch.float32).detach().cpu().numpy(),
        "mean_diff_negative": mean_diff_negative_addition.to(torch.float32).detach().cpu().numpy(),
    }

    if steering_training == "steering":
        if not os.path.exists(os.path.join(cfg.save_path_steering, "activations")):
            os.makedirs(os.path.join(cfg.save_path_steering, "activations"))
        with open(
            os.path.join(cfg.save_path_steering, "activations", "mean_diff.pkl"),
            "wb",
        ) as f:
            pickle.dump(mean_diff, f)
    elif steering_training == "training":
        if not os.path.exists(os.path.join(cfg.save_path_training, "activations")):
            os.makedirs(os.path.join(cfg.save_path_training, "activations"))
        with open(
            os.path.join(cfg.save_path_training, "activations", "mean_diff.pkl"),
            "wb",
        ) as f:
            pickle.dump(mean_diff, f)

    return mean_diff_positive_adddition, mean_diff_negative_addition