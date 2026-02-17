# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import os
import sys
# Add the root directory to Python path so we can import local modules
root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__),  '..'))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

import torch
from qwen_vl_utils import process_vision_info

# Fix for PyTorch dynamo cache size limit error
torch._dynamo.config.cache_size_limit = 128  # Increase from default 8 to 128
torch._dynamo.config.automatic_dynamic_shapes = False

from transformers import  GenerationConfig
from UTILS.hook_utils import add_hooks, get_activations_post_hook
from UTILS.hook_utils import (get_selected_experts_post_hook_moe)
from UTILS.memory_utils import cleanup_datasets, cleanup_tensors
from UTILS.hook_utils import add_hooks, get_activations_post_hook
from UTILS.hook_utils import (get_selected_experts_post_hook_moe)

from ACTIVATION_PCA.pca_before_after_training import activation_pca_before_after_training
from vllm import LLM, SamplingParams
from DATA.load_dataset_utils import (
     prepare_dataset,
     prepare_dataloader,
)
from MODEL.model_utils.vllm_utils import (construct_prompt, construct_prompt_visual)
    
from UTILS.hook_utils import (
     activation_addition_cache_post,
     activation_addition_cache_pre)


def activation_cache_all_layers_moe(
    cfg,
    model_base,
    dataloader, 
    pre_post_hook="pre", 
    cache_module="block",
    max_new_tokens=1,
    accelerator=None,
    steering_vector=None,
    steering_layer=None,
    steering_strength=1.0
):
    
    batch_size = cfg.batch_size

    # n_samples = len(instructions)
    n_layers = model_base.n_layers
    model = model_base.model
    model_block_modules = model_base.model_block_modules

    n_experts = model_base.model.config.num_experts
    d_model = model_base.d_model
    top_k = model_base.model.config.num_experts_per_tok


    # activations_all = torch.zeros((n_layers, n_samples, d_model), dtype=model_base.model.dtype)
    outputs_all = []
    activations_all = []
    selected_experts_all = []
    print(f"batch size: {batch_size}")
    ii = 0

    for batch in dataloader:
        
        len_prompt = batch["input_ids"].shape[1]
        message = model_base.tokenizer.decode(batch['input_ids'][0])

        n_samples_batch = batch["input_ids"].shape[0]
        if ii == 0:
            print(f"message {ii}: {message}")
        if cache_module == "experts":
            activations = torch.zeros(
                (n_layers, n_samples_batch, 1, d_model), dtype=model_base.model.dtype, device=model.device
            )
            activations_experts = torch.zeros(
                (n_layers, n_experts, n_samples_batch, d_model), dtype=model_base.model.dtype, device=model.device)
            selected_experts =  torch.zeros(
                (n_layers, n_samples_batch, top_k), dtype=model_base.model.dtype, device=model.device)


            hooks = []
            # Add hooks for steering
            if steering_vector is not None:
                hooks.append((
                        model_block_modules[steering_layer],
                        activation_addition_cache_post(
                            mean_diff=steering_vector,
                            cache=activations,
                            layer=steering_layer,
                            target_layer=steering_layer,
                            len_prompt=len_prompt,
                            pos=-1,
                            steering_strength=steering_strength,
                        )
                    ))
                
            # Add hooks for all experts across all layers
            for layer in range(n_layers):
                # Add gate hook
                for expert in range(n_experts):
                    hooks.append((
                        model_block_modules[layer].mlp.gate,
                        get_selected_experts_post_hook_moe(selected_experts, layer=layer, 
                                top_k=top_k, expert=expert)
                    ))
                # Add expert hooks
                for expert in range(n_experts):
                    hooks.append((
                        model_block_modules[layer].mlp.experts[expert],
                        get_activations_post_hook(activations_experts, layer=layer, len_prompt=len_prompt, expert=expert)
                    ))


        if pre_post_hook == "pre":
            hook_args = {"module_forward_pre_hooks": hooks, "module_forward_hooks": []}
        else:
            hook_args = {"module_forward_pre_hooks": [], "module_forward_hooks": hooks}
        
        with add_hooks(**hook_args):
            # generation_config = GenerationConfig(
            #         do_sample=True,
            #         temperature=1.0,
            #         top_p=0.9,
            #         top_k=50,
            #         repetition_penalty=1.0,
            #     )
            generation_config = GenerationConfig(
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.8,
                    top_k=20,
                    repetition_penalty=1.0,
                    min_p=0,
                )
            completions = model_base.model.generate(
                            **batch.to(model_base.model.device),
                            max_new_tokens=max_new_tokens,
                            generation_config=generation_config,
                            )
        outputs = model_base.tokenizer.batch_decode(
            completions[:, len_prompt:], skip_special_tokens=True
        )
            
        # activations_all[:, i : i + n_samples_batch, :] = activations
        outputs_all.extend(outputs)
        activations_all.append(activations_experts)
        selected_experts_all.append(selected_experts)
        ii +=1
    activations_all = torch.cat(activations_all, dim=2)
    selected_experts_all = torch.cat(selected_experts_all, dim=1)
    return activations_all, selected_experts_all, outputs_all,  message



def activation_cache_all_layers(
    cfg,
    model_base,
    dataloader, 
    hook_fn,
    pre_post_hook="pre", 
    cache_module="block",
    max_new_tokens=1,
    accelerator=None,
):
    
    # torch.cuda.empty_cache()
    batch_size = cfg.batch_size

    # n_samples = len(instructions)
    n_layers = model_base.n_layers
    model = model_base.model
    model_block_modules = model_base.model_block_modules
    if pre_post_hook == "pre" and cache_module == "mlp_down":
        d_model = model_base.d_intermediate
    elif cache_module == "experts":
        n_experts = model_base.model.config.num_experts
        d_model = model_base.d_model
        top_k = model_base.model.config.num_experts_per_tok
    else:
        d_model = model_base.d_model


    # activations_all = torch.zeros((n_layers, n_samples, d_model), dtype=model_base.model.dtype)
    outputs_all = []
    cache_all = []
    print(f"batch size: {batch_size}")
    ii = 0
    for batch in dataloader:
        
        len_prompt = batch["input_ids"].shape[1]
        message = model_base.tokenizer.decode(batch['input_ids'][0])
        if ii == 0:
            print(f"message: {message}")
        n_samples_batch = batch["input_ids"].shape[0]

        if cache_module == "experts":
            activations = torch.zeros(
            (n_layers, n_experts, n_samples_batch, d_model), dtype=model_base.model.dtype, device=model.device)
            activations_gate =  torch.zeros(
            (n_layers, n_samples_batch, top_k), dtype=model_base.model.dtype, device=model.device )
        else:
            activations = torch.zeros(
                (n_layers, n_samples_batch, 1, d_model), dtype=model_base.model.dtype, device=model.device
            )
        if cache_module == "mlp_down":
            hooks = [
                (
                    model_block_modules[layer].mlp.down_proj,
                    hook_fn(activations, layer=layer, len_prompt=len_prompt,)
                )
                for layer in range(n_layers)
            ]
        if cache_module == "mlp_up":
            hooks = [
                (
                    model_block_modules[layer].mlp.up_proj,
                    hook_fn(activations, layer=layer, len_prompt=len_prompt,)
                )
                for layer in range(n_layers)
            ]
        elif cache_module == "experts":
            hooks = []
    
            # Add hooks for all experts across all layers
            for layer in range(n_layers):
                # Add gate hook
                for expert in range(n_experts):
                    hooks.append((
                        model_block_modules[layer].mlp.gate,
                        get_selected_experts_post_hook_moe(activations_gate, layer=layer, 
                                top_k=top_k, expert=expert)
                    ))
                # Add expert hooks
                for expert in range(n_experts):
                    hooks.append((
                        model_block_modules[layer].mlp.experts[expert],
                        hook_fn(activations, layer=layer, len_prompt=len_prompt, expert=expert)
                    ))

        elif cache_module == "post_attention_layernorm":
            hooks = [
                (
                    model_block_modules[layer].post_attention_layernorm,
                    hook_fn(activations, layer=layer, len_prompt=len_prompt,)
                )
                for layer in range(n_layers)
            ]
        elif cache_module == "block":
            hooks = [
                (
                    model_block_modules[layer],
                    hook_fn(activations, layer=layer, len_prompt=len_prompt,)
                )
                for layer in range(n_layers)
            ]
        elif cache_module == "mlp_gate":
            hooks = [
                (
                    model_block_modules[layer].mlp.gate,
                    hook_fn(activations, layer=layer, len_prompt=len_prompt,)
                )
                for layer in range(n_layers)
            ]
        elif cache_module == "mlp":
            hooks = [
                (
                    model_block_modules[layer].mlp,
                    hook_fn(activations, layer=layer, len_prompt=len_prompt,)
                )
                for layer in range(n_layers)
            ]
        elif cache_module == "attention":
            hooks = [
                (
                    model_block_modules[layer].self_attn,
                    hook_fn(activations, layer=layer, len_prompt=len_prompt,)
                )
                for layer in range(n_layers)
            ]
        elif cache_module == "input_layernorm":
            hooks = [
                (
                    model_block_modules[layer].input_layernorm,
                    hook_fn(activations, layer=layer, len_prompt=len_prompt,)
                )
                for layer in range(n_layers)
            ]
        if pre_post_hook == "pre":
            hook_args = {"module_forward_pre_hooks": hooks, "module_forward_hooks": []}
        else:
            hook_args = {"module_forward_pre_hooks": [], "module_forward_hooks": hooks}
        
        with add_hooks(**hook_args):

            generation_config = GenerationConfig(
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.8,
                    top_k=20,
                    repetition_penalty=1.0,
                    min_p=0,
                )
            completions = model_base.model.generate(
                **batch.to(model_base.model.device),
                            max_new_tokens=max_new_tokens,
                            generation_config=generation_config,
                            )
        outputs = model_base.tokenizer.batch_decode(
            completions[:, len_prompt:], skip_special_tokens=True
        )
            
        # activations_all[:, i : i + n_samples_batch, :] = activations
        outputs_all.extend(outputs)
        # cache = activations.permute(1, 0, 2)  # because gather will only gather along the first dimension dim =0
        cache_all.append(activations)
        ii +=1
    if cache_module == "experts":
        cache_all = torch.cat(cache_all, dim=2)
    else:
        cache_all = torch.cat(cache_all, dim=1)

    
    return cache_all, outputs_all,  message





def activation_steering_and_generation(
    cfg,
    model_base, 
    dataloader, 
    steering_vector, target_layer,
    max_new_tokens=1, steering_strength=1.0,
    steer_module="block", pre_post_hook="post",
):
    torch.cuda.empty_cache()
    batch_size = cfg.batch_size

    n_layers = model_base.n_layers
    d_model = model_base.d_model
    device = model_base.model.device
    model_block_moduless = model_base.model_block_modules

    activations_all = []
    outputs_all = []
    print(f"batch size: {batch_size}")
    i = 0
    for batch in dataloader:
        
        print(f"Processing batch {i}")
        
        n_samples_batch = batch.input_ids.shape[0]
        len_prompt = batch.input_ids.shape[1]
        message = model_base.tokenizer.decode(batch['input_ids'][0])
        if i == 0:
            print(f"message: {message}")
        activations = torch.zeros(
            (n_layers, n_samples_batch, 1, d_model),
             dtype=model_base.model.dtype, device=model_base.model.device
        )

        if pre_post_hook == "post":
            if steer_module == "block":
                post_hooks = [
                    (
                        model_block_moduless[layer],
                        activation_addition_cache_post(
                            mean_diff=steering_vector,
                            cache=activations,
                            layer=layer,
                            target_layer=target_layer,
                            len_prompt=len_prompt,
                            pos=-1,
                            steering_strength=steering_strength,
                        )
                    )
                    for layer in range(n_layers)
                ]
            elif steer_module == "attn":
                post_hooks = [
                    (
                        model_block_moduless[layer].self_attn,
                        activation_addition_cache_post(
                            mean_diff=steering_vector,
                            cache=activations,
                            layer=layer,
                            target_layer=target_layer,
                            len_prompt=len_prompt,
                            pos=-1,
                            steering_strength=steering_strength,
                        )
                    )
                    for layer in range(n_layers)
                ]
            pre_hooks = []

        if pre_post_hook == "pre":
            if steer_module == "block":
                pre_hooks = [
                    (
                        model_block_moduless[layer],
                        activation_addition_cache_pre(
                            mean_diff=steering_vector,
                            cache=activations,
                            layer=layer,
                            target_layer=target_layer,
                            len_prompt=len_prompt,
                            pos=-1,
                            steering_strength=steering_strength,
                        )
                    )
                    for layer in range(n_layers)
                ]
            elif steer_module == "attention":
                pre_hooks = [
                    (
                        model_block_moduless[layer].self_attn,
                        activation_addition_cache_pre(
                            mean_diff=steering_vector,
                            cache=activations,
                            layer=layer,
                            target_layer=target_layer,
                            len_prompt=len_prompt,
                            pos=-1,
                            steering_strength=steering_strength,
                        )
                    )
                    for layer in range(n_layers)
                ]
            elif steer_module == "post_attention_layernorm":
                pre_hooks = [
                    (
                        model_block_moduless[layer].post_attention_layernorm,
                        activation_addition_cache_pre(
                            mean_diff=steering_vector,
                            cache=activations,
                            layer=layer,
                            target_layer=target_layer,
                            len_prompt=len_prompt,
                            pos=-1,
                            steering_strength=steering_strength,
                        )
                    )
                    for layer in range(n_layers)
                ]
            post_hooks = []


        # print(f"inputs: {inputs.input_ids.shape}")
        with add_hooks(module_forward_pre_hooks=pre_hooks, module_forward_hooks=post_hooks):
            generation_config = GenerationConfig(
                    do_sample=True,
                    temperature=1.0,
                    top_p=0.9,
                    top_k=50,
                    repetition_penalty=1.0,
                )
            completions = model_base.model.generate(
                **batch.to(device),
                max_new_tokens=max_new_tokens,
                generation_config=generation_config,
            )
            
            outputs = model_base.tokenizer.batch_decode(
                completions[:, len_prompt:], skip_special_tokens=False
            )
            i = i +1

        activations_all.append(activations)
        outputs_all.extend(outputs)
        
        # Clean up memory after each batch
        cleanup_tensors(completions)
        cleanup_datasets(outputs)

    activations_all = torch.cat(activations_all, dim=1)

    return activations_all, outputs_all, message




def generate_vllm(cfg, model_base, 
                  data,
                  contrastive_type="unknown",
                  steering_training="training",
                  split="train",
                  entity_type=None, 
                  task_name_test: str = "entity",):

    instructions = [data[ii]["question"] for ii in range(len(data))]
    if  "entity-visual" in cfg.task_name:
        # images = data["image"]
        images = [data[ii]["image"] for ii in range(len(data))]

    else:
        images = instructions

    n_samples = len(instructions)
    batch_size = cfg.batch_size
    max_tokens =  cfg.max_new_tokens

    print(f"length of instructions: {len(instructions)}")
    print(f"n_samples: {n_samples}")
    print(f"batch_size: {batch_size}")

    sampling_params = SamplingParams(
                                    temperature=0.7,      # Sampling temperature to control randomness
                                    top_p=0.9,
                                    top_k=50,
                                    repetition_penalty=1.0,             # Use top-k sampling
                                    max_tokens=max_tokens, 
                                    n=cfg.num_return_sequences,      # Maximum number of tokens to generate
                                    )

    # 2. Process data in batches
    completions = []
    for i in range(0, n_samples, batch_size):
        print(f"Processing batch {i//batch_size + 1}/{(n_samples + batch_size - 1)//batch_size}, range: {i}:{i + batch_size}")
        questions = instructions[i:i + batch_size]
        images = images[i:i + batch_size]
        
        # Prepare batch prompts
        prompts_batch = []
        for question, image in zip(questions, images):
            if "entity-visual" in cfg.task_name:
                prompt = construct_prompt_visual(cfg, model_base, question, image)
                message_formatted = prompt["prompt"]

            else:
                prompt = construct_prompt(cfg, model_base, question)
                message_formatted = prompt

            prompts_batch.append(prompt)
            
        # Print first prompt of the batch for debugging
        if prompts_batch:
            first_prompt = prompts_batch[0]
            print(f"first prompt in batch: {first_prompt}")

        # Batch inference with sampling parameters
        print(f"length of prompts_batch: {len(prompts_batch)}")
        outputs = model_base.model.generate(prompts_batch, sampling_params)

        for j, output in enumerate(outputs):
            generated_sequences = []
            for k in range(cfg.num_return_sequences):
                generated_text = output.outputs[k].text
                generated_sequences.append(generated_text)
            completions.append(generated_sequences)
        
        # Clean up memory after each batch
        cleanup_datasets(prompts_batch, outputs)
    
    # save completions
    print(f"Final length of completions: {len(completions)}")
    from DATA.save_dataset_utils import save_completions_train_test
    save_completions_train_test(cfg, data,
                                completions, 
                                message_formatted,
                                split=split,
                                contrastive_type=contrastive_type,
                                steering_training=steering_training,
                                entity_type=entity_type,
                                task_name_test=task_name_test,)

def generate_and_cache(cfg, model_base, 
                       data, dataloader,
                       target_layer, 
                       contrastive_type="unknown",
                       steering_training="training",
                       split="train",
                       entity_type=None,
                       task_name_test: str = "entity",
                       save=True):

    activations, outputs, message = activation_steering_and_generation(
            cfg,
            model_base,
            dataloader, 
            [],
            target_layer,
            max_new_tokens=cfg.max_new_tokens,
        )

    
    # save completions
    if save:
        from DATA.save_dataset_utils import save_completions_train_test  
        save_completions_train_test(cfg, data,
                                    outputs, 
                                    message,
                                    split=split,
                                    contrastive_type=contrastive_type,
                                    steering_training=steering_training,
                                    entity_type=entity_type,
                                    task_name_test=task_name_test,)
    return activations

def contrastive_generate_vllm(cfg, model_base,
                              data_positive, data_negative,
                              steering_training="steering",
                              split="train",
                              entity_type=None,
                              task_name_test: str = "entity"):
    # # steer the known dataset
    print("Steering the positive dataset")

    generate_vllm(
                 cfg,
                 model_base,
                 data_positive,
                 contrastive_type=cfg.contrastive_type[0],
                 steering_training=steering_training,
                 split=split,
                 entity_type=entity_type,
                 task_name_test=task_name_test
                 )
    
    print("Steering the negative dataset")
    generate_vllm(
                  cfg, 
                  model_base,
                  data_negative,
                  contrastive_type=cfg.contrastive_type[1],
                  steering_training=steering_training,
                  split=split,
                  entity_type=entity_type,
                  task_name_test=task_name_test)


    # Evaluate the generation before and after steering
    from EVAL.eval_pipeline import eval_task
    eval_task(cfg,
             split=split,
             steering_training=steering_training,
             entity_type=entity_type,
             task_name_test=task_name_test
            )
    

def generation_and_evaluation(cfg, model_base, 
                              data_positive, data_negative,
                              steering_training="training",
                              split="train", entity_type=None,
                              task_name_test: str = "entity"):

    # 2. Generate 
    # if using vllm for fast inference
    if cfg.post_vllm:
        print("Generation with vllm started")
        contrastive_generate_vllm(
                                  cfg, model_base,
                                  data_positive, data_negative,
                                  steering_training=steering_training,
                                  split=split,
                                  entity_type=entity_type,
                                  task_name_test=task_name_test
                                 )
    else:
        print("Generation with torch started")
        
        # PROCESS DATA
        dataset_positive, dataset_negative= prepare_dataset(data_positive, data_negative)
        dataloader_positive, dataloader_negative =  prepare_dataloader(cfg, model_base, 
                                                                    dataset_positive, dataset_negative)

        if cfg.pca:
            save = False
        else:
            save = True
        contrastive_generate_and_cache(
                                        cfg, model_base,
                                        data_positive, data_negative,
                                        dataloader_positive, dataloader_negative,
                                        target_layer=None,
                                        steering_training=steering_training,
                                        split=split,
                                        entity_type=entity_type,
                                        task_name_test=task_name_test,
                                        save=save,
                                        )
        # pca vsualization
        # if cfg.pca:
        #     activation_pca_before_after_training(cfg, split=split,)
    
    print("Generation done")
    # # #------------------------------------------------------------------------------------------------


def contrastive_generate_and_cache(cfg, model_base,
                                   data_positive, data_negative,
                                   dataloader_positive, dataloader_negative,
                                   target_layer=None, 
                                   steering_training="steering",
                                   split="train",
                                   entity_type=None,
                                   task_name_test: str = "entity",
                                   save=True):
    # # steer the known dataset
    print("Steering the positive dataset")

    activations_positive= generate_and_cache(
                       cfg,
                       model_base,
                       data_positive, dataloader_positive,
                       target_layer=target_layer, 
                       contrastive_type=cfg.contrastive_type[0],
                       steering_training=steering_training,
                       split=split,
                       entity_type=entity_type)
    print("Steering the negative dataset")
    activations_negative = generate_and_cache(
                       cfg, 
                       model_base, 
                       data_negative, dataloader_negative,
                       target_layer=target_layer,  
                       contrastive_type=cfg.contrastive_type[1],
                       steering_training=steering_training,
                       split=split,
                       entity_type=entity_type)
    

    # save activation
    # if "training" in steering_training:
    if save:
        from DATA.save_dataset_utils import save_activations_train_test
        save_activations_train_test(cfg, 
                        activations_positive, activations_negative,
                        split=split,
                        steering_training=steering_training,
                        task_name_test=task_name_test,

        )


    # Evaluate the generation before and after steering
    from EVAL.eval_pipeline import eval_task
    eval_task(cfg,
            split=split,
            steering_training=steering_training,
            entity_type=entity_type,
            task_name_test=task_name_test
            )

def generate_and_steer(cfg, model_base, 
                       data, dataloader,
                       steering_vector,
                       target_layer, steering_strength=1,
                       contrastive_type="unknown",
                       split="train",
                       save_completions=False,
                       max_new_tokens=100,
                       steer_module="block", pre_post_hook="post"):

    print("steering generation")
    activations_steer, outputs_steer, message_steer = activation_steering_and_generation(
            cfg,
            model_base,
            dataloader, 
            steering_vector,
            target_layer,
            max_new_tokens=max_new_tokens,
            steering_strength=steering_strength,
            steer_module=steer_module, pre_post_hook=pre_post_hook)
        

    print("baseline generation")
    activations_baseline, outputs_baseline, message_baseline = activation_steering_and_generation(
            cfg,
            model_base,
            dataloader, 
            [],
            target_layer,
            max_new_tokens=max_new_tokens,
            steer_module=steer_module, pre_post_hook=pre_post_hook)
        
    if save_completions:
        from DATA.save_dataset_utils import save_completions_steering
        save_completions_steering(cfg, data,
            outputs_baseline, outputs_steer, 
            message_baseline, message_steer,
            contrastive_type=contrastive_type,
            split=split,
            )
    return activations_baseline, activations_steer

def contrastive_generate_and_steer(cfg, model_base,
                                   data_positive, data_negative,
                                   dataloader_positive, dataloader_negative,
                                   steering_vector_positive, steering_vector_negative,
                                   target_layer, steering_strength=1,
                                   split="train",
                                   max_new_tokens=100,
                                   save_completions=False,
                                   steer_module="block", pre_post_hook="post"):
    #steer the known dataset
    print("Steering the positive dataset")
    activations_baseline_positive, activations_steer_positive = generate_and_steer(
                       cfg,
                       model_base, 
                       data_positive, dataloader_positive, 
                       steering_vector=steering_vector_positive,
                       target_layer=target_layer,  steering_strength=steering_strength,
                       contrastive_type=cfg.contrastive_type[0],
                       split=split,
                       save_completions=save_completions,
                       max_new_tokens=max_new_tokens,
                       steer_module=steer_module, pre_post_hook=pre_post_hook)

    print("Steering the negative dataset")
    activations_baseline_negative, activations_steer_negative = generate_and_steer(
                       cfg, 
                       model_base, 
                       data_negative, dataloader_negative,
                       steering_vector=steering_vector_negative,
                       target_layer=target_layer,  steering_strength=steering_strength,
                       contrastive_type=cfg.contrastive_type[1],
                       split=split,
                       save_completions=save_completions,
                       max_new_tokens=max_new_tokens,
                       steer_module=steer_module, pre_post_hook=pre_post_hook)
    # Evaluate the model generation before and after steering
    if save_completions:
        from EVAL.eval_pipeline import eval_task
        eval_task(cfg,
                split=split,
                steering_training="steering",
                )
    
    # save activation
    from DATA.save_dataset_utils import save_activations_steering
    save_activations_steering(
                    cfg, 
                    activations_baseline_positive, activations_steer_positive,
                    activations_baseline_negative, activations_steer_negative,
                    split="train",
                    )
    return  activations_steer_positive[target_layer], activations_steer_negative[target_layer]
