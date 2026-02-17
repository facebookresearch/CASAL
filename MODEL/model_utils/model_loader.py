# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from MODEL.model_utils.llama3_model import Llama3Model
# from MODEL.model_utils.llama_vision_model import Llama3VisionModel

from MODEL.model_utils.gemma_model import GemmaModel
from MODEL.model_utils.gemma3_model import Gemma3Model
from MODEL.model_utils.gemma3_base_model import Gemma3BaseModel

from MODEL.model_utils.qwen3_model import Qwen3Model
from MODEL.model_utils.qwen25_VL_model import Qwen25VLModel
from MODEL.model_utils.olmoe_model import OlMoEModel
from MODEL.model_utils.qwen25_model import Qwen25Model
from MODEL.model_utils.gpt_oss_model import GptOssModel

def load_model(model_path, device, post_train=False, 
               model_name_og="",
               load_in_4bit=False, eval_mode=True):

    if "Llama-3.1" in model_path:
        model_path_og = "meta-llama/" + model_name_og
        model_base = Llama3Model(model_path, 
                                 post_train=post_train, 
                                 model_path_og=model_path_og,
                                 load_in_4bit=load_in_4bit,
                                 eval_mode=eval_mode)
    elif "gemma-2" in model_path:
        model_path_og = "google/" + model_name_og
        model_base = GemmaModel(model_path, 
                                post_train=post_train, 
                                model_path_og=model_path_og,
                                load_in_4bit=load_in_4bit,
                                eval_mode=eval_mode)
    elif "gemma-3" in model_path and "-it" in model_path:
        model_path_og = "google/" + model_name_og
        model_base = Gemma3Model(model_path, 
                                post_train=post_train, 
                                model_path_og=model_path_og,
                                load_in_4bit=load_in_4bit,
                                eval_mode=eval_mode)
    elif "gemma-3" in model_path and "-pt" in model_path:
        model_path_og = "google/" + model_name_og
        model_base = Gemma3BaseModel(model_path, 
                                post_train=post_train, 
                                model_path_og=model_path_og,
                                load_in_4bit=load_in_4bit,
                                eval_mode=eval_mode)
    elif "Qwen3" in model_path:
        model_path_og = "Qwen/" + model_name_og
        model_base = Qwen3Model(model_path, 
                                post_train=post_train, 
                                model_path_og=model_path_og,
                                load_in_4bit=load_in_4bit,
                                eval_mode=eval_mode)
    elif "Qwen2.5-VL" in model_path:
        model_path_og = "Qwen/" + model_name_og
        model_base = Qwen25VLModel(model_path, 
                                post_train=post_train, 
                                model_path_og=model_path_og,
                                load_in_4bit=load_in_4bit,
                                eval_mode=eval_mode)
    elif "Qwen2.5" in model_path:
        model_path_og = "Qwen/" + model_name_og
        model_base = Qwen25Model(model_path, 
                                post_train=post_train, 
                                model_path_og=model_path_og,
                                load_in_4bit=load_in_4bit,
                                eval_mode=eval_mode)
    elif "OLMoE" in model_path:
        model_path_og = "allenai/" + model_name_og
        model_base = OlMoEModel(model_path, 
                                post_train=post_train, 
                                model_path_og=model_path_og,
                                load_in_4bit=load_in_4bit,
                                eval_mode=eval_mode)
        
    elif "gpt-oss" in model_path:
        model_path_og = "gpt-oss/" + model_name_og
        model_base = GptOssModel(model_path, 
                                post_train=post_train, 
                                model_path_og=model_path_og,
                                load_in_4bit=load_in_4bit,
                                eval_mode=eval_mode)    
    else:
        raise ValueError(f"Unknown model family: {model_path}")
    # model_base = model_base._to(device)
    return model_base
