# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import os
from dotenv import load_dotenv
from huggingface_hub import login
from transformers import AutoTokenizer

# Setup HF authentication from .env file
load_dotenv()
hf_token = os.getenv('HF_TOKEN')
if hf_token and hf_token != 'your_huggingface_token_here':
    login(token=hf_token)

# Initialize the tokenizer (replace 'bert-base-uncased' with your model of choice)
tokenizer = AutoTokenizer.from_pretrained("mistralai/Mistral-7B-Instruct-v0.2")

# Input text
text = "I"

# Tokenize with `return_offsets_mapping=True` to map tokens to word positions
tokens = tokenizer(text, return_offsets_mapping=True)

# Extract token IDs, offset mapping, and token strings
input_ids = tokens["input_ids"]
offset_mapping = tokens["offset_mapping"]
token_strings = tokenizer.convert_ids_to_tokens(input_ids)

# Display tokens with their corresponding words and token IDs
for token_id, token, offset in zip(input_ids, token_strings, offset_mapping):
    start, end = offset
    word = text[start:end]
    print(f"Token: {token} | Word: '{word}' | Token ID: {token_id}")
