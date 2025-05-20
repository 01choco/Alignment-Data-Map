import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import json
from typing import List, Tuple
import os
import numpy as np
import torch.nn.functional as F
MACRO_INF = -1e100

def load_processed_data(data_path: str) -> list:
    with open(data_path, 'r') as file:
        data = [json.loads(line) for line in file.readlines()]
    return data

def compute_response_probability(model, tokenizer, prompt: str, response: str) -> float:

    with torch.no_grad():
        if len(response) == 0:
            return 0.0, MACRO_INF
        

        prompt_ids   = tokenizer(prompt,   return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
        response_ids = tokenizer(response, return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)


        input_ids = torch.cat([prompt_ids, response_ids], dim=1)


        labels = input_ids.clone()
        labels[:, :prompt_ids.shape[1]] = -100


        outputs = model(input_ids, labels=labels)

        ce_loss = outputs.loss  # shape: scalar


        avg_log_prob = -ce_loss
        per_token_prob = torch.exp(avg_log_prob).item()

    return per_token_prob, avg_log_prob.item()


def compute_response_probability_batch(
    model, 
    tokenizer, 
    prompts: list[str], 
    responses: list[str]
):


    device = next(model.parameters()).device


    prompt_tok = tokenizer(
        prompts, 
        add_special_tokens=True, 
        padding=True,  # 일단 개별로
        truncation=True,
        return_tensors='pt'
    )
    response_tok = tokenizer(
        responses, 
        add_special_tokens=True, 
        padding=True,
        truncation=True,
        return_tensors='pt'
    )

    input_ids_list = []
    prompt_lengths = []
    total_lengths = []

    batch_size = len(prompts)
    for i in range(batch_size):

        p_ids = prompt_tok.input_ids[i].tolist()
        r_ids = response_tok.input_ids[i].tolist()
        cat_ids = p_ids + r_ids  
        input_ids_list.append(cat_ids)
        
        prompt_lengths.append(len(p_ids))
        total_lengths.append(len(cat_ids))


    max_len = max(len(seq) for seq in input_ids_list)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    padded_input_ids = []
    for seq in input_ids_list:
        pad_len = max_len - len(seq)
        seq_padded = seq + [tokenizer.pad_token_id] * pad_len
        padded_input_ids.append(seq_padded)

    input_ids_pt = torch.tensor(padded_input_ids, dtype=torch.long, device=device)
    attention_mask = (input_ids_pt != tokenizer.pad_token_id).long()


    with torch.no_grad():
        outputs = model(input_ids_pt, attention_mask=attention_mask)
        # shape: (batch_size, max_len, vocab_size)
        logits = outputs.logits


    probs, log_probs = [], []

    for i in range(batch_size):
        p_len = prompt_lengths[i]
        t_len = total_lengths[i]
        r_len = t_len - p_len  

        if r_len <= 0:
            probs.append(0.0)
            log_probs.append(float('-inf'))
            continue


        sum_log_p = 0.0
        for t in range(p_len, t_len):
            if t == 0:
                continue
            
            token_id = input_ids_pt[i, t].item()
            log_probs_t = F.log_softmax(logits[i, t-1, :], dim=-1)
            sum_log_p += log_probs_t[token_id].item()

        avg_log_p = sum_log_p / r_len
        prob = np.exp(avg_log_p)

        probs.append(prob)
        log_probs.append(avg_log_p)

    return probs, log_probs


def proxy_probability_batch(cfg, dataset, batch_size=4):
    save_file = cfg.score_output_path

    model_name = cfg.model_name
    print(f"Loading model: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, device_map="auto")
    model.eval()
    
    start_idx = cfg.start_idx 
    count = 1

    data_slice = dataset[start_idx-1 :]

    for data in data_slice:

        count += 1

        golden_response = data["gpt_inference"]
        prompt = data["instruction"]
        scores = []

        prompts_batch = []
        responses_batch = []
        lengths = [] 
        
        model_responses = [resp["response"] for resp in data["completions"]]
        lengths.append(len(model_responses))


        for mr in model_responses:
            prompts_batch.append(prompt)
            responses_batch.append(mr)

        model_probs, model_logprobs = compute_response_probability_batch(
            model, tokenizer, prompts_batch, responses_batch
        )

        data["scores"] = model_probs

        with open(f"{save_file}", 'a', encoding='utf-8') as file:
            json.dump(data, file, ensure_ascii=False)
            file.write('\n')
            print(f"Response #{count} probabilities appended.")



def proxy_probability(cfg, dataset):

    save_file = cfg.score_output_path
    if os.path.exists(save_file):
        os.remove(save_file)


    model_name = cfg.model_name
    print(f"Loading model: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, device_map="auto")
    model.eval()
    count = 1
    
    for data in dataset:

        if count < cfg.start_idx - 1:
            count += 1
            continue
        elif count > cfg.end_idx:
            break
        count += 1

        golden_response = data["gpt_inference"]
        prompt = data["instruction"]
        scores = []


        gold_prob, gold_logprob = compute_response_probability(model, tokenizer, prompt, golden_response)
        data['gold prob'] = gold_prob


        for model_idx, model_alias in enumerate(data["models"]):
            completions = data["completions"]
            generated_response = completions[model_idx]["response"]
            prob, logprob = compute_response_probability(model, tokenizer, prompt, generated_response)
            scores.append(prob)
        
        data['scores'] = scores

        with open(save_file, 'a', encoding='utf-8') as file:
            json.dump(data, file, ensure_ascii=False)
            file.write('\n')
            print(f"Response #{count} probabilities appended.")
