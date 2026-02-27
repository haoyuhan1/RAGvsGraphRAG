import json
import torch
from utils import rm_file,save_list_to_json
from tqdm import tqdm
import transformers
import argparse
from vllm import LLM, SamplingParams


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--rerank', action='store_true', default=False)
    parser.add_argument('--topk', type=int, default=10)
    parser.add_argument('--embed_model', type=str, default='text-embedding-ada-002')
    parser.add_argument('--dataset', type=str, default='news')
    parser.add_argument('--graphrag', action='store_true', default=False)
    parser.add_argument('--graphragm', action='store_true', default=False)
    parser.add_argument('--withtext', action='store_true', default=True)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--model_size', type=str, default='8B')
    parser.add_argument('--subdocs', action='store_true', default=False)
    parser.add_argument('--num_gpus', type=int, default=1)
    parser.add_argument('--global_search', action='store_true', default=False)
    parser.add_argument('--ircot', action='store_true', default=False)
    parser.add_argument('--rag', action='store_true', default=False)
    parser.add_argument('--hippo_rag', action='store_true', default=False)
    parser.add_argument('--raptor_rag', action='store_true', default=False)
    parser.add_argument('--graphrag_local', action='store_true', default=False)
    return parser.parse_args()

args = parse_args()
if args.raptor_rag:
    method = 'raptor_rag'
elif args.hippo_rag:
    method = 'hippo_rag'
elif args.graphrag_local:
    method = 'graphrag_local'
else:
    method = 'rag'    
text = 'withtext' if method == 'raptor_rag' or method == 'hippo_rag' or method == 'graphrag_local' or method == 'rag' else 'notext'
rerank = 'rerank' if args.rerank else 'norerank'
subdocs = 'subdocs' if args.subdocs else 'alldocs'
ircot = 'ircot' if args.ircot else 'noircot'
import re
import ast

def remove_keys_from_dict_str(dict_str, keys_to_remove=None):
    """
    Safely parse a Python dictionary string, remove certain keys, and return
    a cleaned string representation of the dictionary.
    """
    if keys_to_remove is None:
        keys_to_remove = []
    
    # Parse the dictionary string into a Python dict
    try:
        data = ast.literal_eval(dict_str)
        if not isinstance(data, dict):
            # If parsed object isn't a dict, just return original
            return dict_str
    except (SyntaxError, ValueError):
        # If something fails while parsing, return the original
        return dict_str
    
    # Remove the specified keys if they exist
    for key in keys_to_remove:
        data.pop(key, None)
    
    # Return the dictionary in the same format (dict-like). 
    # This will produce something like {'some_key': 'some_value'}.
    return str(data)

def remove_title_and_triplet_source_id(text):
    """
    Find all dictionary substrings in the text, remove 'title' and 
    'triplet_source_id' if they exist, and reconstruct the text.
    """

    # This regex will capture braces with content that *looks like* a Python dict
    # including single-quoted keys and values, possibly separated by commas.
    pattern = r"\{[^{}]*\}" 

    # Function called for each regex match to transform it
    def replace_dict(match):
        dict_str = match.group(0)
        return remove_keys_from_dict_str(dict_str, 
                                         keys_to_remove=['title', 'triplet_source_id'])

    # Substitute every dict-like substring in the text
    cleaned_text = re.sub(pattern, replace_dict, text)
    return cleaned_text

def extract_entities_and_relationships(text):
    # Extract content starting from -----Entities----- and ending at -----Sources----- (if present)
    match = re.search(r'-----Entities-----(.*?)-----Relationships-----(.*?)(-----|$)', text, re.DOTALL)
    
    if match:
        entities_content = match.group(1).strip()
        relationships_content = match.group(2).strip()
        
        extracted_content = f"-----Entities-----\n{entities_content}\n\n-----Relationships-----\n{relationships_content}"
        return extracted_content
    else:
        return text

if args.global_search:
    retrieved_file = f'output/{args.dataset}_{method}_{args.embed_model}_{rerank}_{text}_{subdocs}_retrieval_global_test.json'
    save_file = f'output/{args.dataset}_{method}_{args.embed_model}_{rerank}_{text}_{subdocs}_qa_result_global_{args.model_size}_batch.json'
elif args.ircot:
    if method == 'hippo_rag' or method == 'rag':
        retrieved_file = f'output/{args.dataset}_{method}_{args.embed_model}_{rerank}_{text}_{subdocs}_retrieval_{args.model_size}_{ircot}.json'
        save_file = f'output/{args.dataset}_{method}_{args.embed_model}_{rerank}_{text}_{subdocs}_qa_result_{args.model_size}_batch_{ircot}.json'
    elif method == 'raptor_rag':    
        retrieved_file = f'output/{args.dataset}_{method}_{args.embed_model}_{rerank}_{text}_{subdocs}_retrieval_{args.model_size}_newchunk-4o-{ircot}.json'
        save_file = f'output/{args.dataset}_{method}_{args.embed_model}_{rerank}_{text}_{subdocs}_qa_result_{args.model_size}_batch_newchunk-4o-{ircot}.json'
    elif method == 'graphrag_local':
        retrieved_file = f'../output/ircot/{args.dataset}_{method}_{args.embed_model}_{rerank}_{text}_{subdocs}_retrieval_{args.model_size}_{ircot}.json'
        save_file = f'../output/ircot/{args.dataset}_{method}_{args.embed_model}_{rerank}_{text}_{subdocs}_qa_result_{args.model_size}_batch_{ircot}.json'
else:
    if args.rerank:
        if method == 'graphrag_local':
            retrieved_file = f'../output/rerank/{args.dataset}_{method}_{args.embed_model}_{rerank}_{text}_{subdocs}_retrieval_top{args.topk}.json'
            save_file = f'../output/rerank/{args.dataset}_{method}_{args.embed_model}_{rerank}_{text}_{subdocs}_qa_result_{args.model_size}_top{args.topk}.json'
        else:
            retrieved_file = f'output/{args.dataset}_{method}_{args.embed_model}_{rerank}_{text}_{subdocs}_retrieval_top{args.topk}.json'
            save_file = f'output/{args.dataset}_{method}_{args.embed_model}_{rerank}_{text}_{subdocs}_qa_result_{args.model_size}_top{args.topk}.json'  
    else:
        retrieved_file = f'output/{args.dataset}_{method}_{args.embed_model}_{rerank}_{text}_{subdocs}_retrieval.json'
        save_file = f'output/{args.dataset}_{method}_{args.embed_model}_{rerank}_{text}_{subdocs}_qa_result_{args.model_size}.json'

print('retrieved_file :', retrieved_file)
print('save_file:', save_file)
model_id = f"meta-llama/Meta-Llama-3.1-{args.model_size}-Instruct"

if args.num_gpus == 2:
    llm = LLM(model=model_id, tensor_parallel_size=2, gpu_memory_utilization=0.95, enable_prefix_caching=False, max_model_len=100000, max_num_seqs=args.batch_size)
else:
    llm = LLM(model=model_id, tensor_parallel_size=1, gpu_memory_utilization=0.45, enable_prefix_caching=False, max_model_len=100000, max_num_seqs=args.batch_size)
MySamplingParams = SamplingParams(temperature=0.7, max_tokens=1000, top_p=0.95, presence_penalty=1.0,
    frequency_penalty=0.0)

if args.dataset == 'Story' or args.dataset == 'SQU':
    prefix = 'You are a helpful assistant that gives long answer to question based on a long story. Write an answer based on the following question and the story.'
elif args.dataset == 'Meeting' or args.dataset == 'QM':
    prefix = 'You are a helpful assistant that gives long answer to question based on a long meeting. Write an answer based on the following question and the given context. Try to answer thoroughly and do not leave out useful information.'
else:
    raise ValueError('Dataset not found')
print(f"Loading retrieved data from {retrieved_file}")


i = 0
doc_data = []
if False:
    retrieved_file = f'output/{args.dataset}_{method}_{args.embed_model}_{rerank}_{text}_{subdocs}_retrieval_test_single.json'
    with open(retrieved_file) as f:
        for line in f:
            doc_data.append(json.loads(line))
            i += 1

    print(len(doc_data))
else:
    with open(retrieved_file, 'r', encoding='utf-8') as file:
        doc_data = json.load(file)


def create_batch_prompts(batch):
    batched_prompts = []
    for d in batch:
        retrieval_list = d['retrieval_list']
        if isinstance(retrieval_list, list):
            context = '--------------'.join(e['text'] for e in retrieval_list)
        else:
            context = retrieval_list
        if args.dataset == 'Story' or args.dataset == 'Meeting' or args.dataset == 'SQU' or args.dataset == 'QM':
            prompt = f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>{prefix}\n<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nContext:\n{context}\n\nQuestion:\n{d['query']}?\n\n\n\nAnswer:\n<|eot_id|><|start_header_id|>assistant<|end_header_id|>"
        else:
            prompt = f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>{prefix}\n<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nContext:\n{context}\n\nQuestion:\n{d['query']}? \n\nAnswer:\n<|eot_id|><|start_header_id|>assistant<|end_header_id|>"
        batched_prompts.append(prompt)
    return batched_prompts

rm_file(save_file)
save_list = []
batch_size = args.batch_size
if args.dataset == 'NovelQA':
    answer_key = 'text_answer'
elif args.dataset == 'NQ' and args.graphrag:
    answer_key = 'anser'
else:
    answer_key = 'answer'
import time
start = time.time()
for i in tqdm(range(0, len(doc_data), batch_size), total=(len(doc_data) + batch_size - 1) // batch_size):
    batch = doc_data[i:i + batch_size]  # Slice the data into batches
    batched_prompts = create_batch_prompts(batch)
    # Assuming `query` supports batch input
    responses = llm.generate(batched_prompts, MySamplingParams)
    # Save results for each question in the batch
    for d, response in zip(batch, responses):
        save = {
            'query': d['query'],
            'prompt': response.prompt,
            'model_answer': response.outputs[0].text,
            'gold_answer': d[answer_key]
        }
        # print(response.outputs[0].text)
        save_list.append(save)
    print('current batch:', i)
    with open('temp1.json', 'w') as f:
        json.dump(save_list, f)

end = time.time()
print('time:', end-start)
with open('summarization_time.txt', 'a') as f:
    f.write(f'{save_file} {end-start}\n')
save_list_to_json(save_list, save_file)
