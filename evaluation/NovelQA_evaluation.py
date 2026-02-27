import json
from tqdm import tqdm
import re
from collections import Counter
import argparse
from utils import calculate_metrics
import numpy as np
import pandas as pd

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--rerank', action='store_true', default=False)
    parser.add_argument('--embed_model', type=str, default='text-embedding-ada-002')
    parser.add_argument('--dataset', type=str, default='news')
    parser.add_argument('--graphrag', action='store_true', default=False)
    parser.add_argument('--graphragm', action='store_true', default=False)
    parser.add_argument('--withtext', action='store_true', default=False)
    parser.add_argument('--model_size', type=str, default='8B')
    parser.add_argument('--subdocs', action='store_true', default=False)
    parser.add_argument('--global_search', action='store_true', default=False)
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
else:
    result_file = f'output/{args.dataset}_{method}_{args.embed_model}_{rerank}_{text}_{subdocs}_qa_result_{args.model_size}_batch_newchunk-4o.json'
query_file = f'output/{args.dataset}_{method}_{args.embed_model}_{rerank}_{text}_{subdocs}_retrieval_newchunk-4o.json'
print(f'loading result file:', result_file)
with open(result_file, 'r') as file:
    doc_data = json.load(file)

with open(query_file, 'r') as file:
    query_data = json.load(file)

# import ipdb; ipdb.set_trace()
overall_pred_list = []
overall_gold_list = []


# Function to extract the answer
def extract_answer(input_string):
    return input_string.strip().strip("'").lower()[0]

def get_gold(query):
    for q in query_data:
        if q['query'] == query:
            return q['option_answer'], q['aspect'], q['complexity']
    return ''

# Main loop, iterate through document data
all_accuracy = []
i = 0
retrieval_accuracy = []
correct_ids = []
wrong_ids = []
all_data = []
all_aspect = set()
for id, d in enumerate(tqdm(doc_data)):
    if isinstance(d['model_answer'], dict):
        model_answer = d['model_answer']['content']
    else:
        model_answer = d['model_answer'].strip()
    model_answer = extract_answer(model_answer)
    gold, aspect, compelxity = get_gold(d['query'])
    gold = gold.strip().lower()
    all_aspect.add(aspect)
    # print(f"Model Answer: {model_answer}, Gold: {gold}")
    if gold in d['prompt']:
        retrieval_accuracy.append(1)
    else:
        retrieval_accuracy.append(0)
    
    if gold:
        accuracy = 1 if model_answer == gold else 0
        all_data.append({'id': id, 'query': d['query'], 'model_answer': model_answer, 'gold': gold, 'aspect': aspect, 'complexity': compelxity, 'accuracy': accuracy})
        all_accuracy.append(accuracy)
        if accuracy == 1:
            correct_ids.append(id)
        else:
            wrong_ids.append(id)

print(f"Average ACC: {sum(all_accuracy)/len(all_accuracy)}")
print('Retrieval Accuracy:', sum(retrieval_accuracy)/len(retrieval_accuracy))
# json.dump({'correct_ids': correct_ids, 'wrong_ids': wrong_ids}, open(f'results/{args.dataset}_{method}_{text}_{subdocs}.json', 'w'))
json.dump({'correct_ids': correct_ids, 'wrong_ids': wrong_ids}, open(f'results/{args.dataset}/{args.dataset}_{method}_{args.model_size}.json', 'w'))

print(all_aspect)
aspects = ['character', 'meaning', 'plot', 'relat', 'settg', 'span', 'times']
complexities = ['mh', 'sh', 'dtl']
result = {complexity: {aspect: np.nan for aspect in aspects} for complexity in complexities}

df = pd.DataFrame(all_data)
# Calculate mean accuracy for each (aspect, complexity) pair
for complexity in complexities:
    for aspect in aspects:
        subset = df[(df['aspect'] == aspect) & (df['complexity'] == complexity)]
        if not subset.empty:
            result[complexity][aspect] = subset['accuracy'].mean() * 100  # Convert to percentage
result_df = pd.DataFrame(result).T

for c in complexities:
    # Mean of all samples for complexity c
    avg_c = df[df['complexity'] == c]['accuracy'].mean() * 100
    result_df.loc[c, 'avg'] = avg_c

# 2B) Column averages by aspect:
#     For column=aspect a, take *all samples* in df where df['aspect']=a
#     and compute the mean.
for a in aspects:
    # Mean of all samples for aspect a
    avg_a = df[df['aspect'] == a]['accuracy'].mean() * 100
    # Put it on the special row (say "col_avg") for that aspect
    result_df.loc['avg', a] = avg_a

# 2C) Overall average across *all* samples:
overall_avg = df['accuracy'].mean() * 100

#   You could place this in the intersection of 'col_avg' and 'row_avg':
result_df.loc['avg', 'avg'] = overall_avg

# Optional: fill missing with a dash or leave as NaN
result_df = result_df.fillna('-')

def format_two_decimals(x):
    # If it's a number, format with two decimal places
    if isinstance(x, (float, int)):
        return f"{x:.2f}"
    # Otherwise (e.g. string or '-'), leave as is
    return x

result_df = result_df.applymap(format_two_decimals)
print(result_df.to_csv(sep='\t', index=True))
