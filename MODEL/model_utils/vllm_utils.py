# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from qwen_vl_utils import process_vision_info
    
def construct_prompt(cfg, model_base, question):
        message = [
            {
                    "role": "user",
                    "content": question,
                }
            ]
            
        # Preparation for inference
        message_formated = model_base.processor.apply_chat_template(
            message, tokenize=False, add_generation_prompt=True
        )
        return message_formated
def construct_prompt_visual(cfg, model_base, question, image):
    if "llama" in cfg.model_path.lower():
        messages = [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                        },
                        {"type": "text", 
                        "text": question},
                    ],
                }
            ]
    else:
        messages = [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "image": image,
                        },
                        {"type": "text", 
                        "text": question},
                    ],
                }
            ]
    text_inputs = model_base.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
    if "qwen" in cfg.model_path.lower():
        image_inputs, _ = process_vision_info(messages)
    else:
        image_inputs = image
    message_formated = {
            "prompt": text_inputs,
            "multi_modal_data": {"image": image_inputs},
        }
    return message_formated