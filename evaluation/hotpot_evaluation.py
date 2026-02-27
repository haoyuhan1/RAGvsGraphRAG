import json
from tqdm import tqdm
import re
from collections import Counter
import argparse
from utils import calculate_metrics

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--rerank', action='store_true', default=False)
    parser.add_argument('--topk', type=int, default=10)
    parser.add_argument('--embed_model', type=str, default='text-embedding-ada-002')
    parser.add_argument('--dataset', type=str, default='news')
    parser.add_argument('--graphrag', action='store_true', default=False)
    parser.add_argument('--graphragm', action='store_true', default=False)
    parser.add_argument('--withtext', action='store_true', default=True)
    parser.add_argument('--model_size', type=str, default='8B')
    parser.add_argument('--subdocs', action='store_true', default=False)
    parser.add_argument('--global_search', action='store_true', default=False)
    parser.add_argument('--ircot', action='store_true', default=False)
    parser.add_argument('--rag', action='store_true', default=False)
    parser.add_argument('--graphrag_local', action='store_true', default=False)
    parser.add_argument('--hippo_rag', action='store_true', default=False)
    parser.add_argument('--raptor_rag', action='store_true', default=False)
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


# Read files
if args.global_search:
    result_file = f'output/{args.dataset}_{method}_{args.embed_model}_{rerank}_{text}_{subdocs}_qa_result_global_{args.model_size}_batch.json'
elif args.ircot:
    if method == 'hippo_rag' or method == 'rag':
        result_file = f'output/{args.dataset}_{method}_{args.embed_model}_{rerank}_{text}_{subdocs}_qa_result_{args.model_size}_batch_{ircot}.json' 
    elif method == 'raptor_rag':
        result_file = f'output/{args.dataset}_{method}_{args.embed_model}_{rerank}_{text}_{subdocs}_qa_result_{args.model_size}_batch_newchunk-4o-{ircot}.json' 
    elif method == 'graphrag_local':
        result_file = f'../output/ircot/{args.dataset}_{method}_{args.embed_model}_{rerank}_{text}_{subdocs}_qa_result_{args.model_size}_batch_{ircot}.json' 
else:
    if args.rerank:
        if method == 'graphrag_local':
            result_file = f'../output/rerank/{args.dataset}_{method}_{args.embed_model}_{rerank}_{text}_{subdocs}_qa_result_{args.model_size}_top{args.topk}.json'
        else:
            result_file = f'output/{args.dataset}_{method}_{args.embed_model}_{rerank}_{text}_{subdocs}_qa_result_{args.model_size}_top{args.topk}.json'

print(f'loading result file:', result_file)

with open(result_file, 'r') as file:
    doc_data = json.load(file)

if args.dataset == 'hotpot' or args.dataset == 'hotpotqa':
    with open('dataset/hotpot_qa.json', 'r') as file:
        query_data = json.load(file)
else:
    query_data = None

overall_pred_list = []
overall_gold_list = []

# Function to get the correct answer
def get_gold(query):
    for q in query_data:
        if q['query'] == query:
            return q['answer']
    return ''

# Function to extract the answer
def extract_answer(input_string):
    match = re.search(r'The answer to the question is "(.*?)"', input_string)
    return match.group(1) if match else input_string

# Main loop, iterate through document data
all_f1 = []
all_precision = []
all_recall = []
i = 0
retrieval_accuracy = []
correct_ids = []
wrong_ids = []
for id, d in enumerate(tqdm(doc_data)):
    if isinstance(d['model_answer'], dict):
        model_answer = d['model_answer']['content']
    else:
        model_answer = d['model_answer'].strip()
    if 'The answer' in model_answer:
        model_answer = extract_answer(model_answer)
    if args.dataset == 'hotpot':
        gold = get_gold(d['query'])
    else:
        gold = d['gold_answer']
    if gold in d['prompt']:
        retrieval_accuracy.append(1)
    else:
        retrieval_accuracy.append(0)
    if gold:
        f1, precision, recall = calculate_metrics(model_answer, gold)
        all_f1.append(f1)
        all_precision.append(precision)
        all_recall.append(recall)
        if recall == 1:
            correct_ids.append(id)
        else:
            wrong_ids.append(id)

print(f"Average F1: {sum(all_f1)/len(all_f1)}")
print(f"Average Precision: {sum(all_precision)/len(all_precision)}")
print(f"Average Recall: {sum(all_recall)/len(all_recall)}")
print('Retrieval Accuracy:', sum(retrieval_accuracy)/len(retrieval_accuracy))
