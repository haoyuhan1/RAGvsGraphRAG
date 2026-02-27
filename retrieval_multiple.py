from dataset import get_dataset_index
import argparse
from llama_index.core.postprocessor import LLMRerank
from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.core import QueryBundle
import json
from tqdm import tqdm
from llama_index.llms.openai import OpenAI
from llama_index.core import Settings
from llama_index.core.postprocessor import SentenceTransformerRerank
from collections import defaultdict
import numpy as np
from typing import List, Tuple, Dict
from llama_index.core.schema import NodeWithScore, TextNode
from vllm import LLM, SamplingParams
import re
import hashlib


Settings.llm = OpenAI(temperature=0, model="gpt-3.5-turbo")
Settings.chunk_size = 512

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='news')
    parser.add_argument('--embed_model', type=str, default='text-embedding-ada-002')
    parser.add_argument('--chunk_size', type=int, default=256)
    parser.add_argument('--chunk_overlap', type=int, default=20)
    parser.add_argument('--topk', type=int, default=10)
    parser.add_argument('--rerank_topk', type=int, default=10)
    parser.add_argument('--rerank', action='store_true', default=False)
    parser.add_argument('--model_size', type=str, default='8B')    
    parser.add_argument('--subdocs', action='store_true', default=False)
    parser.add_argument('--max_steps', type=int, default=2)
    parser.add_argument('--ircot', action='store_true', default=False)
    return parser.parse_args()


system_prompt = (
    "You serve as an intelligent assistant, adept at facilitating users through complex, multi-hop reasoning "
    "across multiple documents. This task is illustrated through demonstrations, each consisting of a document "
    "set paired with a relevant question and its multi-hop reasoning thoughts. Your task is to generate one thought "
    "for current step, DON'T generate the whole thoughts at once! If you reach what you believe to be the final step, "
    "start with \"So the answer is:\"."
)
doc_prompt = "{content}\n"
question_prompt = "Question: {question}\nThought: "

def build_input_prompt(question: str, retrieved_nodes=None, thoughts=None):

    doc_chunks = []
    for text in retrieved_nodes:
        doc_chunks.append(doc_prompt.format(content=text.get_content()))
    doc_context = "\n".join(doc_chunks)

    q = question_prompt.format(question=question)
    if thoughts is not None:
        q += " ".join(thoughts)

    prompt = (
        f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
        f"{system_prompt}<|eot_id|>"
        f"<|start_header_id|>user<|end_header_id|>\n\n"
        f"Context:\n{doc_context}\n\n{q}<|eot_id|>"
        f"<|start_header_id|>assistant<|end_header_id|>\n\n"
    )

    return prompt


def _norm_text(t: str) -> str:
    return re.sub(r"\s+", " ", t.strip())

def _doc_key(t: str) -> str:
    return hashlib.sha1(_norm_text(t).encode("utf-8")).hexdigest()

def merge_docs_scores_keep_topk(
    docs_a: List[str],
    scores_a,
    docs_b: List[str],
    scores_b,
    topk: int,
    score_merge: str = "max",   
) -> Tuple[List[str], np.ndarray]:
    """
    Merge two retrieval results:
    - dedup by normalized doc text
    - merge score by max/sum/avg
    - sort desc by score
    - keep topk
    """
    scores_a = np.asarray(scores_a, dtype=np.float64)
    scores_b = np.asarray(scores_b, dtype=np.float64)
    assert len(docs_a) == len(scores_a)
    assert len(docs_b) == len(scores_b)

    # key -> (doc_text, merged_score, count_for_avg)
    merged: Dict[str, Tuple[str, float, int]] = {}

    def add_batch(docs, scores):
        for d, s in zip(docs, scores):
            if d is None:
                continue
            k = _doc_key(d)
            s = float(s)
            if k not in merged:
                merged[k] = (d, s, 1)
            else:
                old_d, old_s, cnt = merged[k]
                if score_merge == "max":
                    new_s = max(old_s, s)
                    merged[k] = (old_d, new_s, cnt)
                elif score_merge == "sum":
                    merged[k] = (old_d, old_s + s, cnt + 1)
                elif score_merge == "avg":
                    merged[k] = (old_d, old_s + s, cnt + 1)
                else:
                    raise ValueError(f"Unknown score_merge={score_merge}")

    add_batch(docs_a, scores_a)
    add_batch(docs_b, scores_b)

    items = []
    for d, s, cnt in merged.values():
        if score_merge == "avg":
            s = s / cnt
        items.append((d, s))

    items.sort(key=lambda x: x[1], reverse=True)
    items = items[:topk]

    out_docs = [d for d, _ in items]
    out_scores = np.asarray([s for _, s in items], dtype=np.float64)
    return out_docs, out_scores


def merge_query_solutions_keep_topk(
    qs1: List[NodeWithScore],
    qs2: List[NodeWithScore],
    topk: int,
    score_merge: str = "max",
) -> List[NodeWithScore]:
    """
    Merge two List[NodeWithScore], dedup by text content, merge scores, keep topk.
    """
    # key -> (NodeWithScore, merged_score, count)
    merged: Dict[str, Tuple[NodeWithScore, float, int]] = {}

    def add_batch(nodes_with_scores):
        for nws in nodes_with_scores:
            k = _doc_key(nws.get_content())
            s = float(nws.get_score())
            if k not in merged:
                merged[k] = (nws, s, 1)
            else:
                old_nws, old_s, cnt = merged[k]
                if score_merge == "max":
                    if s > old_s:
                        merged[k] = (nws, s, cnt)
                elif score_merge == "sum":
                    merged[k] = (old_nws, old_s + s, cnt + 1)
                elif score_merge == "avg":
                    merged[k] = (old_nws, old_s + s, cnt + 1)
                else:
                    raise ValueError(f"Unknown score_merge={score_merge}")

    add_batch(qs1)
    add_batch(qs2)

    items = []
    for nws, s, cnt in merged.values():
        if score_merge == "avg":
            s = s / cnt
        nws.score = s
        items.append(nws)

    items.sort(key=lambda x: x.get_score(), reverse=True)
    return items[:topk]


from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(
    "meta-llama/Meta-Llama-3.1-70B-Instruct",
    use_fast=True
)


MAX_LEN = 5000
SAFE_MARGIN = 300   
def count_prompt_tokens(messages):
    """
    messages: 你传给 llm.generate 的 message
    - 如果是 str：直接算
    - 如果是 list[dict]（chat 格式）：拼成文本再算
    """
    if isinstance(messages, str):
        text = messages
    elif isinstance(messages, list):
        
        parts = []
        for m in messages:
            role = m.get("role", "")
            content = m.get("content", "")
            parts.append(f"{role}: {content}")
        text = "\n".join(parts)
    else:
        raise TypeError(f"Unsupported message type: {type(messages)}")

    return len(tokenizer.encode(text))


def agent_reasoning(query_str, retriever, args, llm, MySamplingParams, reranker=None):
    step = 1
    current_query = query_str
    thoughts: list[str] = []

    retrieved_docs = get_retrieved_nodes(query_str, retriever, args, reranker=reranker)
    while step <= args.max_steps:
        message = build_input_prompt(current_query, retrieved_docs, thoughts)
        responses = llm.generate(message, MySamplingParams)
        response = responses[0].outputs[0].text

        prompt_tokens = count_prompt_tokens(message)
        budget_for_gen = MAX_LEN - prompt_tokens

        print(f"[TOK] prompt={prompt_tokens}, budget_for_gen={budget_for_gen}")

        if budget_for_gen < SAFE_MARGIN:
            print(f"[WARN] prompt near max_model_len! ({prompt_tokens}/{MAX_LEN})")

        if isinstance(response, Exception):
            raise response from None

        thoughts.append(response)

        if "So the answer is:" in response:
            break

        step += 1

        retrieval_query = response
        new_ret_docs = get_retrieved_nodes(retrieval_query, retriever, args, reranker=reranker)
        # Union: concatenate new docs, dedup by content, keep all
        seen = {_doc_key(n.get_content()) for n in retrieved_docs}
        for n in new_ret_docs:
            k = _doc_key(n.get_content())
            if k not in seen:
                seen.add(k)
                retrieved_docs.append(n)

    return retrieved_docs


def get_retrieved_nodes(query_str, retriever, args, reranker=None):
    query_bundle = QueryBundle(query_str)
    retrieved_nodes = retriever.retrieve(query_bundle)
    if args.rerank:
        retrieved_nodes = reranker.postprocess_nodes(
            retrieved_nodes, query_bundle
        )
    return retrieved_nodes


if __name__ == "__main__":
    args = parse_args()
    index = get_dataset_index(args)
    method = 'rag'
    text = 'withtext'
    rerank = 'rerank' if args.rerank else 'norerank'
    subdocs = 'subdocs' if args.subdocs else 'alldocs'
    if args.ircot:
        save_file = f'output/{args.dataset}_{method}_{args.embed_model}_{rerank}_{text}_{subdocs}_retrieval_{args.model_size}_ircot.json'
    else:
        save_file = f'output/{args.dataset}_{method}_{args.embed_model}_{rerank}_{text}_{subdocs}_retrieval_top{args.topk}.json'        
    print(save_file)
    # import ipdb; ipdb.set_trace()
    if not args.subdocs:
        retriever = VectorIndexRetriever(index, similarity_top_k=args.topk)
    else:
        retriever = None
    if args.dataset == 'news':
        with open('dataset/MultiHopRAG.json', 'r') as file:
            query_data = json.load(file)
    elif args.dataset == 'hotpot':
        with open('dataset/hotpot_qa.json', 'r') as file:
            query_data = json.load(file)
    elif args.dataset == 'NovelQA':
        with open('dataset/NovelQA_qa.json', 'r') as file:
            query_data = json.load(file)
    elif args.dataset == 'NQ':
        original_data = json.load(open(f'dataset/NQ.json'))
        query_data = defaultdict(dict)
        for i, d in enumerate(original_data):
            for qid, (q, a) in enumerate(zip(d['questions'], d['answer'])):
                query_data[i][f'{i}_{qid}'] = {'Question': q, 'Answer': a}
    elif args.dataset == 'SQU':
        original_data = json.load(open(f'dataset/SQU_query.json'))
        query_data = defaultdict(dict)
        for i, d in enumerate(original_data):
            for qid, query in enumerate(d):
                assert int(i) == int(query['doc_id'])
                query_data[i][f'{i}_{qid}'] = {'Question': query['query'], 'Answer': query['answer']}
    elif args.dataset == 'QM':
        original_data = json.load(open(f'dataset/QM_query.json'))
        query_data = defaultdict(dict)
        for i, d in enumerate(original_data):
            for qid, query in enumerate(d):
                assert int(i) == int(query['doc_id'])
                query_data[i][f'{i}_{qid}'] = {'Question': query['query'], 'Answer': query['answer']}
    retrieval_save_list = []

    if args.ircot:
        model_id = f"meta-llama/Meta-Llama-3.1-{args.model_size}-Instruct"
        llm = LLM(model=model_id, tensor_parallel_size=1, gpu_memory_utilization=0.9, enable_prefix_caching=False, max_model_len=100000)
        MySamplingParams = SamplingParams(temperature=0.7, max_tokens=1000, top_p=0.95, presence_penalty=1.0, frequency_penalty=0.0)
    
    if args.rerank:
        reranker = SentenceTransformerRerank(
            model="BAAI/bge-reranker-large",
            top_n=10,
        )

    for doc_id, data in tqdm(query_data.items()):
        print(doc_id)
        doc_id = str(doc_id)
        retriever = VectorIndexRetriever(index[doc_id], similarity_top_k=args.topk)
        for qid, d in data.items():
            query = d['Question']
            print(query)
            try:
                if args.ircot:
                    nodes_score = agent_reasoning(query, retriever, args, llm, MySamplingParams, reranker=reranker if args.rerank else None)
                else:
                    nodes_score = get_retrieved_nodes(query, retriever, args, reranker=reranker if args.rerank else None)
                retrieval_list = []
                # print(len(nodes_score))
                print('query:', query)
                for ns in nodes_score:
                    dic = {}
                    dic['text'] = ns.get_content()
                    dic['score'] = float(ns.get_score())
                    retrieval_list.append(dic)
            except:
                retrieval_list = []
                print(f'error {qid}')
            save = {}
            save['qid'] = qid
            save['query'] = query
            if args.dataset == 'NQ' or args.dataset == 'SQU' or args.dataset == 'QM':
                save['answer'] = d['Answer']
            elif args.dataset == 'NovelQA':
                save['option_answer'] = d['Gold']
                save['text_answer'] = d['Answer']
                save['options'] = d['Options']
                save['aspect'] = d['Aspect']
                save['complexity'] = d['Complexity']
            save['retrieval_list'] = retrieval_list
            retrieval_save_list.append(save)
    
    with open(save_file, 'w') as json_file:
        json.dump(retrieval_save_list, json_file)