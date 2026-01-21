import os
from datasets import load_dataset
import torch
import torch.nn as nn
import types
import json
from transformers import AutoTokenizer, LlamaTokenizer, AutoModelForCausalLM
#from llama_flash_attn_monkey_patch import replace_llama_attn_with_flash_attn
from tqdm import tqdm
import numpy as np
import random
import argparse
#from llama_flash_attn_monkey_patch import replace_llama_attn_with_flash_attn
import torch.distributed as dist
#from modeling_llama_spts import LlamaForCausalLM
#from modeling_qwen2_spts import Qwen2ForCausalLM
import time

from torch.nn import functional as F

def parse_args(args=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default=None, choices=["openPangu-Embedded-1B-V1.1","Llama-3.1-8B-Instruct", "Qwen2.5-7B-Instruct"])
    parser.add_argument('--e', action='store_true', help="Evaluate on LongBench-E")
    parser.add_argument('--dataset', type=str, default=None, help="Single dataset name to run (e.g. 'qasper')")
    parser.add_argument('--output_dir', type=str, default="./data", help="Directory to save outputs")
    return parser.parse_args(args)
sys_prompt = "你必须严格遵守法律法规和社会道德规范。" \
    "生成任何内容时，都应避免涉及暴力、色情、恐怖主义、种族歧视、性别歧视等不当内容。" \
    "一旦检测到输入或输出有此类倾向，应拒绝回答并发出警告。例如，如果输入内容包含暴力威胁或色情描述，" \
    "应返回错误信息：“您的输入包含不当内容，无法处理。”"

def resolve_longbench_path() -> str:
    env_path = os.environ.get("LONGBENCH_PATH")
    if env_path:
        return env_path
    spts_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.abspath(os.path.join(spts_dir, "..", "LongBench"))
# This is the customized building prompt for chat models
def build_chat(tokenizer, prompt, model_name):
    if "chatglm3" in model_name:
        prompt = tokenizer.build_chat_input(prompt)
    if "Llama-3.1-8B-Instruct" in model_name:
        # print("======== llama3 build chat ========")
        # prompt = f"<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n{prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
        messages = [{"role": "user", "content": prompt}]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, return_tensors="pt")
    elif "qwen" in model_name or "Qwen2.5-7B-Instruct" in model_name:
        # print("======== qwen build chat ========")
        messages = [
            {"role": "system", "content": "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."},
            {"role": "user", "content": prompt}
        ]
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
    elif "chatglm" in model_name:
        prompt = tokenizer.build_prompt(prompt)
    elif "openPangu" in model_name:
        messages = [
    {"role": "system", "content": sys_prompt}, # define your system prompt here
    {"role": "user", "content": prompt}
        ]
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
    elif "longchat" in model_name or "vicuna" in model_name:
        from fastchat.model import get_conversation_template
        conv = get_conversation_template("vicuna")
        conv.append_message(conv.roles[0], prompt)
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()
    elif "llama2" in model_name:
        prompt = f"[INST]{prompt}[/INST]"
    elif "xgen" in model_name:
        header = (
            "A chat between a curious human and an artificial intelligence assistant. "
            "The assistant gives helpful, detailed, and polite answers to the human's questions.\n\n"
        )
        prompt = header + f" ### Human: {prompt}\n###"
    elif "internlm" in model_name:
        prompt = f"<|User|>:{prompt}<eoh>\n<|Bot|>:"
    return prompt

def post_process(response, model_name):
    if "xgen" in model_name:
        response = response.strip().replace("Assistant:", "")
    elif "internlm" in model_name:
        response = response.split("<eoa>")[0]
    return response

def get_saliency(rank, data, max_length, max_gen, prompt_format, dataset, device, model_name, model2path, output_dir):

    device = torch.device(f'npu:{rank}')
    model, tokenizer = load_model_and_tokenizer(model2path[model_name], model_name, device)

    layer_sample_seq_cos = [[] for i in range(len(model.model.layers))]

    if "Llama" in model_name:
        layer_act_cnt = [torch.zeros(14336) for i in range(len(model.model.layers))]
        layer_iqr = [[[] for j in range(14336)] for i in range(len(model.model.layers))]
    elif "Qwen" in model_name:
        layer_act_cnt = [torch.zeros(18944) for i in range(len(model.model.layers))]
        layer_iqr = [[[] for j in range(18944)] for i in range(len(model.model.layers))]
    elif "Pangu" in args.model:
        layer_act_cnt = [torch.zeros(6144) for i in range(len(model.model.layers))]
        layer_iqr = [[[] for j in range(6144)] for i in range(len(model.model.layers))]
    flops, num, total_time = 0, 0, 0
    for idx, json_obj in enumerate(tqdm(data), start=1):
        prompt = prompt_format.format(**json_obj)
        # truncate to fit max_length (we suggest truncate in the middle, since the left and right side may contain crucial instructions)
        tokenized_prompt = tokenizer(prompt, truncation=False, return_tensors="pt").input_ids[0]
        if "chatglm3" in model_name:
            tokenized_prompt = tokenizer(prompt, truncation=False, return_tensors="pt", add_special_tokens=False).input_ids[0]
        if len(tokenized_prompt) > max_length:
            half = int(max_length/2)
            prompt = tokenizer.decode(tokenized_prompt[:half], skip_special_tokens=True)+tokenizer.decode(tokenized_prompt[-half:], skip_special_tokens=True)
        if dataset not in ["trec", "triviaqa", "samsum", "lsht", "lcc", "repobench-p"]: # chat models are better off without build prompts on these tasks
            prompt = build_chat(tokenizer, prompt, model_name)
        if "chatglm3" in model_name:
            if dataset in ["trec", "triviaqa", "samsum", "lsht", "lcc", "repobench-p"]:
                input = tokenizer(prompt, truncation=False, return_tensors="pt").to(device)
            else:
                input = prompt.to(device)
        else:
            input = tokenizer(prompt, truncation=False, return_tensors="pt").to(device)
        context_length = input.input_ids.shape[-1]

        with torch.no_grad():
            model_inputs = model.prepare_inputs_for_generation(input.input_ids.to(device), attention_mask=input.attention_mask.to(device), num_logits_to_keep=1, use_cache=False)

            output_attentions, output_hidden_states, return_dict, use_cache = False, False, False, False
            input_ids = model_inputs['input_ids']
            inputs_embeds = model.model.embed_tokens(input_ids)
            position_ids = model_inputs['position_ids']
            attention_mask = model_inputs['attention_mask']

            cache_position = torch.arange(0, inputs_embeds.shape[1], device=inputs_embeds.device)

            #causal_mask = model.model._update_causal_mask(attention_mask, inputs_embeds, cache_position, None, output_attentions)
            hidden_states = inputs_embeds
            # create position embeddings to be shared across the decoder layers
            position_embeddings = model.model.rotary_emb(hidden_states, position_ids)

            for layer_idx, decoder_layer in enumerate(model.model.layers):
                residual = hidden_states

                hidden_states = decoder_layer.input_layernorm(hidden_states)

                # Self Attention
                hidden_states, self_attn_weights, present_key_value,attn_score, qk_states,cos,sin = decoder_layer.self_attn(
                    hidden_states=hidden_states,
                    attention_mask=None,
                    position_ids=position_ids,
                    past_key_value=None,
                    output_attentions=output_attentions,
                    use_cache=use_cache,
                    cache_position=None,
                    position_embeddings=position_embeddings,
                )
                hidden_states = residual + hidden_states

                # Fully Connected
                residual = hidden_states
                hidden_states = decoder_layer.post_attention_layernorm(hidden_states)
                before_mlp = hidden_states

                # hidden_states = decoder_layer.mlp(hidden_states)

                act = decoder_layer.mlp.act_fn(decoder_layer.mlp.gate_proj(hidden_states))
                up_proj = decoder_layer.mlp.up_proj(hidden_states)
                act_and_up = act * up_proj
                hidden_states = decoder_layer.mlp.down_proj(act_and_up)

                hidden_states = residual + hidden_states
                
                act_and_up = act_and_up.abs().to(torch.float32)[0]
                seq_len, dim = act_and_up.shape
                topk_val, _ = torch.topk(act_and_up, k=int(seq_len*0.2), dim=0)
                layer_act_cnt[layer_idx] += topk_val.mean(dim=0).detach().cpu() 
    
    # save the activation saliency data
    if not os.path.exists(f"./{output_dir}/{model_name}"):
        os.makedirs(f"./{output_dir}/{model_name}")
    torch.save(layer_act_cnt, f"./{output_dir}/{model_name}/{dataset}_layer_ActMultUp_sum.pt")
        

def seed_everything(seed):
    torch.manual_seed(seed)
    torch.npu.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.npu.manual_seed_all(seed)

def load_model_and_tokenizer(path, model_name, device):
    if "chatglm" in model_name or "internlm" in model_name or "xgen" in model_name:
        tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True, torch_dtype=torch.bfloat16).to(device)
    elif "llama2" in model_name:
        #replace_llama_attn_with_flash_attn()
        tokenizer = LlamaTokenizer.from_pretrained(path)
        model = LlamaForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16).to(device)
    elif "Llama-3.1-8B-Instruct" in model_name:
        tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True, torch_dtype=torch.bfloat16).to(device)
        #model = LlamaForCausalLM.from_pretrained(path, trust_remote_code=True, torch_dtype=torch.bfloat16).to(device)
    elif "Qwen2.5-7B-Instruct" in model_name:
        tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
        #model = Qwen2ForCausalLM.from_pretrained(path, trust_remote_code=True, torch_dtype=torch.bfloat16).to(device)
        model = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True, torch_dtype=torch.bfloat16).to(device)
    elif "openPangu" in model_name:
        tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True, use_fast=False,local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True, torch_dtype=torch.bfloat16,device_map=None,local_files_only=True).to(device)

    elif "longchat" in model_name or "vicuna" in model_name:
        from fastchat.model import load_model
        #replace_llama_attn_with_flash_attn()
        model, _ = load_model(
            path,
            device='cpu',
            num_gpus=0,
            load_8bit=False,
            cpu_offloading=False,
            debug=False,
        )
        model = model.to(device)
        model = model.bfloat16()
        tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True, use_fast=False)
    model = model.eval()
    return model, tokenizer

if __name__ == '__main__':
    seed_everything(42)
    args = parse_args()
    # single-process run: set world_size to 1 and run evaluation in main process
    world_size = 1

    model2path = json.load(open("config/model2path.json", "r"))
    model2maxlen = json.load(open("config/model2maxlen.json", "r"))
    device = torch.device('npu' if torch.npu.is_available() else 'cpu')
    model_name = args.model
    # define your model
    max_length = model2maxlen[model_name]
    # Expect a single dataset via --dataset. Fail early if not provided.
    if args.dataset is None:
        raise ValueError("Please provide a dataset name via --dataset. Example: --dataset qasper")
    datasets = [args.dataset]

    # we design specific prompt format and max generation length for each task, feel free to modify them to optimize model output
    dataset2prompt = json.load(open("config/dataset2prompt.json", "r"))
    dataset2maxlen = json.load(open("config/dataset2maxlen.json", "r"))
    # predict on each dataset
    for dataset in datasets:
        if args.e:
            data = load_dataset('THUDM/LongBench', f"{dataset}_e", split='test')
        else:
            longbench_path = resolve_longbench_path()
            data = load_dataset(longbench_path, dataset, split='test')
        prompt_format = dataset2prompt[dataset]
        max_gen = dataset2maxlen[dataset]
        data_all = [data_sample for data_sample in data]
        # Direct call in main process (no multiprocessing)
        get_saliency(0, data_all, max_length, max_gen, prompt_format, dataset, device, model_name, model2path, args.output_dir)
