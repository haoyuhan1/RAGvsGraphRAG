import json
from tqdm import tqdm
import re
from collections import Counter
import argparse

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--rerank', action='store_true', default=False)
    parser.add_argument('--topk', type=int, default=10)
    parser.add_argument('--embed_model', type=str, default='text-embedding-ada-002')
    parser.add_argument('--dataset', type=str, default='news')
    parser.add_argument('--graphrag', action='store_true', default=False)
    parser.add_argument('--graphragm', action='store_true', default=False)
    parser.add_argument('--withtext', action='store_true', default=False)
    parser.add_argument('--model_size', type=str, default='8B')
    parser.add_argument('--subdocs', action='store_true', default=False)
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
    else:
        result_file = f'output/{args.dataset}_{method}_{args.embed_model}_{rerank}_{text}_{subdocs}_qa_result_{args.model_size}_batch.json'

print(result_file)

with open(result_file, 'r') as file:
    doc_data = json.load(file)

with open('dataset/MultiHopRAG.json', 'r') as file:
    query_data = json.load(file)

# Initialize dictionary to save lists of predictions and gold standards for each question_type
type_data = {}
overall_pred_list = []
overall_gold_list = []

# Function to get the correct answer
def get_gold(query):
    for q in query_data:
        if q['query'] == query:
            return q['answer']
    return ''

# Function to check if there is an intersection of words between two strings
def has_intersection(a, b):
    a_words = set(a.split())
    b_words = set(b.split())
    return len(a_words.intersection(b_words)) > 0

# Function to extract the answer
def extract_answer(input_string):
    match = re.search(r'The answer to the question is "(.*?)"', input_string)
    return match.group(1) if match else input_string

# Main loop, iterate through document data
i = 0
for d, q in tqdm(zip(doc_data, query_data), total=len(doc_data)):
    model_answer = d['model_answer']
    if 'The answer' in model_answer:
        model_answer = extract_answer(model_answer)
    gold = get_gold(d['query'])
    if gold:
        question_type = q['question_type']
        if question_type not in type_data:
            type_data[question_type] = {'pred_list': [], 'gold_list': [], 'id_list': []}
        type_data[question_type]['pred_list'].append(model_answer)
        type_data[question_type]['gold_list'].append(gold)
        type_data[question_type]['id_list'].append(i)
        overall_pred_list.append(model_answer)
        overall_gold_list.append(gold)
        i += 1

# Function to calculate evaluation metrics
def calculate_metrics(pred_list, gold_list, id_list):
    if isinstance(pred_list[0], dict):
        pred_list = [pred['content'].strip().replace(".", "") for pred in pred_list]
    else:
        pred_list = [pred.strip().replace(".", "") for pred in pred_list]
    correct_ids = [id for id, pred, gold in zip(id_list, pred_list, gold_list) if has_intersection(pred.lower(), gold.lower())]
    wrong_ids = [id for id, pred, gold in zip(id_list, pred_list, gold_list) if not has_intersection(pred.lower(), gold.lower())]
    tp = sum(1 for pred, gold in zip(pred_list, gold_list) if has_intersection(pred.lower(), gold.lower()))
    fp = sum(1 for pred, gold in zip(pred_list, gold_list) if not has_intersection(pred.lower(), gold.lower()))
    fn = len(gold_list) - tp

    precision = tp / (tp + fp) if tp + fp > 0 else 0
    recall = tp / (tp + fn) if tp + fn > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if precision + recall > 0 else 0
    return precision*100, recall*100, f1*100, correct_ids, wrong_ids

for question_type, data in type_data.items():
    precision, recall, f1, correct_ids, wrong_ids = calculate_metrics(data['pred_list'], data['gold_list'], data['id_list'])
    json.dump({'correct_ids': correct_ids, 'wrong_ids': wrong_ids}, open(f'results/{args.dataset}/{question_type}_{method}_{args.model_size}.json', 'w'))
    print(f"Question Type: {question_type}")
    print(f" Precision: {precision:.2f}")
    print(f" Recall: {recall:.2f}")
    print(f" F1 Score: {f1:.2f}")
    print()

# Calculate overall evaluation metrics
overall_precision, overall_recall, overall_f1, correct_ids, wrong_ids = calculate_metrics(overall_pred_list, overall_gold_list, list(range(len(overall_pred_list))))
print(f"Overall Metrics:")
print(f" Precision: {overall_precision:.2f}")
print(f" Recall: {overall_recall:.2f}")
print(f" F1 Score: {overall_f1:.2f}")
