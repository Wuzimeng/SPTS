import os
from datasets import load_dataset
import torch
import torch.nn as nn
import types
import json

from transformers import AutoTokenizer, LlamaTokenizer, AutoModelForCausalLM
from modeling_openpangu_dense import PanguEmbeddedForCausalLM
from modeling_llama import LlamaForCausalLM
from modeling_qwen2 import Qwen2ForCausalLM
from tqdm import tqdm
import numpy as np
import random
import argparse
import torch.distributed as dist
import time

from tqdm import tqdm

def parse_args(args=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default=None, choices=["openPangu-Embedded-1B-V1.1","Llama-3.1-8B-Instruct","llama2-7b-chat-4k", "longchat-v1.5-7b-32k", "xgen-7b-8k", "internlm-7b-8k", "chatglm2-6b", "chatglm2-6b-32k", "chatglm3-6b-32k", "vicuna-v1.5-7b-16k", "Qwen2.5-7B-Instruct"])
    parser.add_argument('--e', action='store_true', help="Evaluate on LongBench-E")
    parser.add_argument('--dataset', type=str, default=None, help="Single dataset name to run (e.g. 'qasper')")

    # for ffn skipping
    parser.add_argument('--ffn_layers', type=int, nargs='+', default=[], help="Specify layers to apply ffn skip")
    parser.add_argument('--skipffn_retain_length', type=float, nargs='+', default=[], help="Retained length during ffn skipping at each layer. (>=1&int) for length, (<1) for ratio. Must have equal length with ffn_layers.")
    parser.add_argument('--ftp', action='store_true', help="Only use attention for skipping (baseline from FTP)")
    parser.add_argument('--low_rank', action='store_true', help="Use low-rank FFN approximation")
    parser.add_argument('--rank', type=int, default=128, help="Decomposition Rank for ffn.")
    parser.add_argument('--change_metric', type=str, default="mse", help="Metric to evaluate the influence for FFN for skipping.")
    parser.add_argument('--intermid_file', type=str, default=None, help="Path to intermediate dimension file for ffn skip")
    parser.add_argument('--use_attn', action='store_true', help="Use attention based selection for ffn skip")
    parser.add_argument('--attn_layers', type=int, nargs='+', default=[], help="Specify attention layers to use attention based selection")
    
    # for mha skipping
    parser.add_argument('--mha_layers', type=int, nargs='+', default=[], help="Specify MHA layers to apply KVCache pruning in prefilling")
    parser.add_argument('--skipmha_retain_length', type=int, nargs='+', default=[], help="Retained length during mha skipping at each layer.")
    
    # for pruning
    parser.add_argument('--static_prune_layers', type=int, nargs='+', default=[], help="Layers to apply static pruning")
    parser.add_argument('--static_lengths', type=int, nargs='+', default=[], help="Static lengths for prune layers")
    parser.add_argument('--multilayer_attn_static', action='store_true', help="Whether to use multi-layer attention for static token pruning.")

    return parser.parse_args(args)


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
    elif "openPangu" in model_name:
        sys_prompt = "你必须严格遵守法律法规和社会道德规范。" \
                    "生成任何内容时，都应避免涉及暴力、色情、恐怖主义、种族歧视、性别歧视等不当内容。" \
                    "一旦检测到输入或输出有此类倾向，应拒绝回答并发出警告。例如，如果输入内容包含暴力威胁或色情描述，" \
                    "应返回错误信息：“您的输入包含不当内容，无法处理。”"
        messages = [
    {"role": "system", "content": sys_prompt}, # define your system prompt here
    {"role": "user", "content": prompt}
        ]
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )  
    elif "chatglm" in model_name:
        prompt = tokenizer.build_prompt(prompt)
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


def prepare_ffn_lowrank(model, rank=128, dtype=torch.bfloat16, patterns=('mlp','ffn','gate_proj','up_proj','down_proj','c_fc','c_proj')):
    print(f"Constructing low-rank FFN with rank: {rank}, intermid file: {args.intermid_file}")
    device = next(model.parameters()).device
    if args.intermid_file is not None:
        with open(args.intermid_file, 'r') as f:
            intermid_data = json.load(f)

    def perform_svd(W, module, name):
        W = W.detach().to(torch.float32)
        out_dim, in_dim = W.shape
        U, S, Vh = torch.linalg.svd(W, full_matrices=False)
        r = min(rank, S.shape[0])
        U_r = U[:, :r]
        S_r = S[:r]
        Vh_r = Vh[:r, :]
        P_in = Vh_r.to(dtype).to(device)
        P_out = (U_r * S_r).to(dtype).to(device)

        in_linear = nn.Linear(in_dim, r, bias=False, dtype=dtype).to(device)
        out_linear = nn.Linear(r, out_dim, bias=False, dtype=dtype).to(device)
        in_linear.weight.data = P_in
        out_linear.weight.data = P_out
        setattr(module, f'{name}_lr_in', in_linear)
        setattr(module, f'{name}_lr_out', out_linear)
        return

    ffn_layer_idx = [idx for idx, _ in enumerate(model.model.layers)
                 if idx in model.config.ffn_layers]

    with tqdm(total=len(ffn_layer_idx),
              desc="FFN low-rank approximation") as pbar:
        for idx in ffn_layer_idx:
            layer = model.model.layers[idx]
            inter_indice = intermid_data[str(idx)]

            perform_svd(layer.mlp.gate_proj.weight[inter_indice, :],
                        layer.mlp, 'gate_proj')
            perform_svd(layer.mlp.up_proj.weight[inter_indice, :],
                        layer.mlp, 'up_proj')
            perform_svd(layer.mlp.down_proj.weight[:, inter_indice],
                        layer.mlp, 'down_proj')

            pbar.update(1)
        
    return model



def get_pred(rank, data, max_length, max_gen, prompt_format, dataset, device, model_name, model2path, out_path, args):

    if hasattr(torch, "npu") and torch.npu.is_available():
        device = torch.device(f"npu:{rank}")
    elif torch.cuda.is_available():
        device = torch.device(f"cuda:{rank}")
    
    model, tokenizer = load_model_and_tokenizer(model2path[model_name], model_name, device)

    # Must be setted with the highest priority
    model.config.ffn_layers = args.ffn_layers
    model.config.attn_layers = args.attn_layers

    model.config.mha_layers = args.mha_layers
    
    model.config.change_metric = args.change_metric

    
    if args.low_rank:
        prepare_ffn_lowrank(model, rank=args.rank, dtype=torch.bfloat16)
        model.config.low_rank = True

    if args.ftp:
        model.config.ftp = True

    if args.use_attn:
        model.config.use_attn = True

    if args.skipffn_retain_length != []:
        ffn_retain_len_dict = {}
        for k, v in zip(args.ffn_layers, args.skipffn_retain_length):
            ffn_retain_len_dict[k] = v
        model.config.ffn_retain_len_dict = ffn_retain_len_dict

    if args.static_prune_layers != []:
        if args.static_lengths != []:
            static_len_dict = {}
            for _layer, _len in zip(args.static_prune_layers, args.static_lengths):
                static_len_dict[_layer] = _len
            model.config.static_len_dict = static_len_dict
        else:
            raise NotImplementedError
    
    if args.mha_layers != []:
        if args.skipmha_retain_length != []:
            mha_retain_len_dict = {}
            for k, v in zip(args.mha_layers, args.skipmha_retain_length):
                mha_retain_len_dict[k] = v
            model.config.mha_retain_len_dict = mha_retain_len_dict
        else:
            raise NotImplementedError
        
    if args.multilayer_attn_static:
        model.config.multilayer_attn_static = True

    flops, prefill_time_sum, decode_time_sum, decode_token_num_sum, e2e_time_sum = 0, 0, 0, 0, 0
    for idx, json_obj in enumerate(tqdm(data), start=1):
        prompt = prompt_format.format(**json_obj)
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
        
        model.config.flops = 0
        if dataset == "samsum": # prevent illegal output on samsum (model endlessly repeat "\nDialogue"), might be a prompting issue
            with torch.no_grad():
                output = model.generate(
                    **input,
                    max_new_tokens=max_gen,
                    num_beams=1,
                    do_sample=False,
                    temperature=1.0,
                    min_length=context_length+1,
                    eos_token_id=[tokenizer.eos_token_id, tokenizer.encode("\n", add_special_tokens=False)[-1]],
                    pad_token_id=tokenizer.eos_token_id,
                    top_k=None,
                )[0]
        else:
            with torch.no_grad():
                output = model.generate(
                    **input,
                    max_new_tokens=max_gen,
                    num_beams=1,
                    do_sample=False,
                    temperature=1.0,
                    pad_token_id=tokenizer.eos_token_id,
                    top_k=None,
                )[0]
        prefill_time_sum += model.prefill_time_ms
        decode_time_sum += model.decode_time_ms
        decode_token_num_sum += model.decode_token_num
        e2e_time_sum += model.e2e_time_ms
        flops += model.config.flops
        model.config.flops = 0
        
        pred = tokenizer.decode(output[context_length:], skip_special_tokens=True)
        pred = post_process(pred, model_name)
        with open(out_path, "a", encoding="utf-8") as f:
            json.dump({"pred": pred, "answers": json_obj["answers"], "all_classes": json_obj["all_classes"], "length": json_obj["length"]}, f, ensure_ascii=False)
            f.write('\n')
    avg_prefill_time = round(prefill_time_sum / len(data), 3)
    avg_decode_time = round(decode_time_sum / decode_token_num_sum, 3) if decode_token_num_sum > 0 else 0
    avg_e2e_time = round(e2e_time_sum/len(data), 3)
    avg_flops = round(flops/len(data)/1e12, 3)

    print(f"{'='*10} Average prefill time (ms) for {dataset}: {prefill_time_sum/len(data)} {'='*10}")
    print(f"{'='*10} Average decode time (ms) for {dataset}: {decode_time_sum/decode_token_num_sum} {'='*10}")
    print(f"{'='*10} Average e2e time (ms) for {dataset}: {avg_e2e_time} {'='*10}")
    print(f"{'='*10} Average FLOPs for {dataset}: {avg_flops} TFLOPs {'='*10}")
    
    time_path = os.path.join(os.path.dirname(out_path), "time.json")
    with open(time_path, "a", encoding="utf-8") as f:
        json.dump({"dataset": dataset, "prefill_time": avg_prefill_time, "decode_time": avg_decode_time, "e2e_time": avg_e2e_time, "flops": avg_flops}, f, ensure_ascii=False)
        f.write('\n')
    

def seed_everything(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    
    # NPU
    if hasattr(torch, "npu") and torch.npu.is_available():
        torch.npu.manual_seed_all(seed)

    # CUDA
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def load_model_and_tokenizer(path, model_name, device):
    if "chatglm" in model_name or "internlm" in model_name or "xgen" in model_name:
        tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True, torch_dtype=torch.bfloat16).to(device)
    elif "llama2" in model_name:
        tokenizer = LlamaTokenizer.from_pretrained(path)
        model = LlamaForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16).to(device)
    elif "Llama-3.1-8B-Instruct" in model_name:
        tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
        model = LlamaForCausalLM.from_pretrained(path, trust_remote_code=True, torch_dtype=torch.bfloat16).to(device)
    elif "openPangu" in model_name:
        tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True, use_fast=False,local_files_only=True)
        #model = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True, torch_dtype=torch.bfloat16,device_map=None,local_files_only=True).to(device)
        model = PanguEmbeddedForCausalLM.from_pretrained(path, trust_remote_code=True, torch_dtype=torch.bfloat16).to(device)
    elif "Qwen2.5-7B-Instruct" in model_name:
        tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
        model = Qwen2ForCausalLM.from_pretrained(path, trust_remote_code=True, torch_dtype=torch.bfloat16).to(device)
        
    elif "longchat" in model_name or "vicuna" in model_name:
        from fastchat.model import load_model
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
    world_size = 1

    model2path = json.load(open("config/model2path.json", "r"))
    model2maxlen = json.load(open("config/model2maxlen.json", "r"))
    
    device = torch.device("npu" if hasattr(torch, "npu") and torch.npu.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    
    model_name = args.model
    
    max_length = model2maxlen[model_name]
    
    if args.dataset is None:
        raise ValueError("Please provide a dataset name via --dataset. Example: --dataset qasper")
    datasets = [args.dataset]

    
    dataset2prompt = json.load(open("config/dataset2prompt.json", "r"))
    dataset2maxlen = json.load(open("config/dataset2maxlen.json", "r"))
    
    if not os.path.exists("pred"):
        os.makedirs("pred")
    if not os.path.exists("pred_e"):
        os.makedirs("pred_e")
    for dataset in datasets:
        if args.e:
            data = load_dataset('THUDM/LongBench', f"{dataset}_e", split='test')
            if not os.path.exists(f"pred_e/{model_name}"):
                os.makedirs(f"pred_e/{model_name}")
            out_path = f"pred_e/{model_name}/{dataset}.jsonl"
        else:
            longbench_path = resolve_longbench_path()
            data = load_dataset(longbench_path, dataset, split='test')
            if not os.path.exists(f"pred/{model_name}"):
                os.makedirs(f"pred/{model_name}")
            out_path = f"pred/{model_name}/{dataset}.jsonl"
        prompt_format = dataset2prompt[dataset]
        max_gen = dataset2maxlen[dataset]
        data_all = [data_sample for data_sample in data]
        
        get_pred(0, data_all, max_length, max_gen, prompt_format, dataset, device, model_name, model2path, out_path, args)
