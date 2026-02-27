import json
from tqdm import tqdm
import re
from collections import Counter
import argparse
from rouge_score import rouge_scorer
from bert_score import score

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--rerank', action='store_true', default=False)
    parser.add_argument('--topk', type=int, default=10)
    parser.add_argument('--embed_model', type=str, default='text-embedding-ada-002')
    parser.add_argument('--dataset', type=str, default='news')
    parser.add_argument('--graphragm', action='store_true', default=False)
    parser.add_argument('--withtext', action='store_true', default=True)
    parser.add_argument('--model_size', type=str, default='8B')
    parser.add_argument('--subdocs', action='store_true', default=False)
    parser.add_argument('--global_search', action='store_true', default=False)
    parser.add_argument('--ircot', action='store_true', default=False)
    parser.add_argument('--rag', action='store_true', default=False)
    parser.add_argument('--hippo_rag', action='store_true', default=False)
    parser.add_argument('--raptor_rag', action='store_true', default=False)
    parser.add_argument('--graphrag_local', action='store_true', default=False)

    return parser.parse_args()


def calculate_rouge_2(prediction, references):
    metric = 'rouge2'
    scorer = rouge_scorer.RougeScorer([metric], use_stemmer=True)

    # Compute ROUGE-2 scores for each reference
    max_precision, max_recall, max_f1 = 0.0, 0.0, 0.0
    if isinstance(references, str):
        references = [references]
    for ref in references:
        if len(ref) == 1 and isinstance(ref, list):
            ref = ref[0]
        scores = scorer.score(prediction, ref)
        precision = scores[metric].precision
        recall = scores[metric].recall
        f1 = scores[metric].fmeasure

        # Track the best (max) scores across all references
        max_precision = max(max_precision, precision)
        max_recall = max(max_recall, recall)
        max_f1 = max(max_f1, f1)

    return [max_precision, max_recall, max_f1]

def calculate_bert_score(prediction, references):
    if len(references) == 4 and isinstance(references, list):
        references = [ref[0] for ref in references]
    P, R, F1 = score([prediction], [references], lang='en', verbose=True)
    return [P.item(), R.item(), F1.item()]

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

print(result_file)

with open(result_file, 'r') as file:
    doc_data = json.load(file)


# Initialize dictionary to save lists of predictions and gold standards for each question_type
type_data = {}
overall_pred_list = []
overall_gold_list = []

if args.dataset == 'Story':
    references = []
    for data_item in doc_data:
        reference = []
        for d in data_item['gold_answer']:
            reference.append([d['response_text']])
        references.append(reference)
elif args.dataset == 'Meeting':
    references = [[d['gold_answer']] for d in doc_data]
elif args.dataset == 'SQU' or args.dataset == 'QM':
    references = [d['gold_answer'] for d in doc_data]
# Main loop, iterate through document data
precisions, recalls, f1s = [], [], []
bert_precisions, bert_recalls, bert_f1s = [], [], []
length = []
for i, d in tqdm(enumerate(doc_data)):
    model_answer = d['model_answer']
    length.append(len(model_answer.split()))
    gold = references[i]
    precision, recall, f1 = calculate_rouge_2(model_answer, gold)
    precisions.append(precision)
    recalls.append(recall)
    f1s.append(f1)
    bert_precision, bert_recall, bert_f1 = calculate_bert_score(model_answer, gold)
    bert_precisions.append(bert_precision)
    bert_recalls.append(bert_recall)
    bert_f1s.append(bert_f1)
print(f'Average ROUGE-2 Precision: {sum(precisions) / len(precisions)}')
print(f'Average ROUGE-2 Recall: {sum(recalls) / len(recalls)}')
print(f'Average ROUGE-2 F1: {sum(f1s) / len(f1s)}')

print(f'Average BERT Precision: {sum(bert_precisions) / len(bert_precisions)}')
print(f'Average BERT Recall: {sum(bert_recalls) / len(bert_recalls)}')
print(f'Average BERT F1: {sum(bert_f1s) / len(bert_f1s)}')

print(f'Average Length: {sum(length) / len(length)}')

