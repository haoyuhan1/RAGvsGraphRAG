from hippo_dataset import get_dataset_index
import argparse
import json
from tqdm import tqdm
from hipporag import HippoRAG
from collections import defaultdict
from vllm import LLM, SamplingParams
import re
import hashlib
import numpy as np
from typing import List, Tuple, Dict
from llama_index.core.postprocessor import SentenceTransformerRerank
from llama_index.core import QueryBundle
from llama_index.core.schema import NodeWithScore, TextNode

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='news')
    parser.add_argument('--embed_model', type=str, default='text-embedding-ada-002')
    parser.add_argument('--chunk_size', type=int, default=256)
    parser.add_argument('--chunk_overlap', type=int, default=20)
    parser.add_argument('--topk', type=int, default=10)
    parser.add_argument('--rerank_topk', type=int, default=10)
    parser.add_argument('--rerank', action='store_true', default=False)
    parser.add_argument('--subdocs', action='store_true', default=False)
    parser.add_argument('--model_size', type=str, default='8B')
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

    retrieved_nodes = retrieved_nodes[0] if isinstance(retrieved_nodes, list) else retrieved_nodes

    doc_chunks = []
    for text in retrieved_nodes.docs:
        doc_chunks.append(doc_prompt.format(content=text))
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


def merge_query_solutions_keep_topk(qs1, qs2, topk: int, score_merge: str = "max"):
    qs1 = qs1[0] if isinstance(qs1, list) else qs1
    qs2 = qs2[0] if isinstance(qs2, list) else qs2

    merged_docs, merged_scores = merge_docs_scores_keep_topk(
        qs1.docs, qs1.doc_scores,
        qs2.docs, qs2.doc_scores,
        topk=topk,
        score_merge=score_merge,
    )

    return qs1.__class__(
        question=qs1.question,
        docs=merged_docs,
        doc_scores=merged_scores,
        answer=getattr(qs1, "answer", None),
        gold_answers=getattr(qs1, "gold_answers", None),
        gold_docs=getattr(qs1, "gold_docs", None),
    )
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(
    "meta-llama/Meta-Llama-3.1-70B-Instruct",
    use_fast=True
)


MAX_LEN = 5000
SAFE_MARGIN = 300   

def count_prompt_tokens(messages):

    if isinstance(messages, str):
        text = messages
    elif isinstance(messages, list):
        # 兼容 chat message 格式
        parts = []
        for m in messages:
            role = m.get("role", "")
            content = m.get("content", "")
            parts.append(f"{role}: {content}")
        text = "\n".join(parts)
    else:
        raise TypeError(f"Unsupported message type: {type(messages)}")

    return len(tokenizer.encode(text))


def agent_reasoning(query_str, retriever, args, llm, MySamplingParams):
    step = 1
    current_query = query_str
    thoughts: list[str] = []
    retrieved_docs = retriever.retrieve(queries=[current_query], num_to_retrieve=args.topk)
    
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
        new_ret_docs = retriever.retrieve(queries=[retrieval_query], num_to_retrieve=args.topk)
        # Union: concatenate new docs, dedup by content, keep all
        old = retrieved_docs[0] if isinstance(retrieved_docs, list) else retrieved_docs
        new = new_ret_docs[0] if isinstance(new_ret_docs, list) else new_ret_docs
        seen = {_doc_key(d) for d in old.docs}
        merged_docs = list(old.docs)
        merged_scores = list(old.doc_scores)
        for d, s in zip(new.docs, new.doc_scores):
            k = _doc_key(d)
            if k not in seen:
                seen.add(k)
                merged_docs.append(d)
                merged_scores.append(float(s))
        retrieved_docs = old.__class__(
            question=old.question,
            docs=merged_docs,
            doc_scores=np.asarray(merged_scores, dtype=np.float64),
            answer=getattr(old, "answer", None),
            gold_answers=getattr(old, "gold_answers", None),
            gold_docs=getattr(old, "gold_docs", None),
        )

    return retrieved_docs

if __name__ == "__main__":
    args = parse_args()
    hipporag = get_dataset_index(args)
    method = 'hippo_rag'
    text = 'withtext'
    rerank = 'rerank' if args.rerank else 'norerank'
    subdocs = 'subdocs' if args.subdocs else 'alldocs'
    if args.ircot:
        save_file = f'output/{args.dataset}_{method}_{args.embed_model}_{rerank}_{text}_{subdocs}_retrieval_{args.model_size}_ircot.json'
    else:
        save_file = f'output/{args.dataset}_{method}_{args.embed_model}_{rerank}_{text}_{subdocs}_retrieval_top{args.topk}.json'
    print(save_file)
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
        from collections import defaultdict
        query_data = defaultdict(dict)
        for i, d in enumerate(original_data):
            for qid, (q, a) in enumerate(zip(d['questions'], d['answer'])):
                query_data[i][f'{i}_{qid}'] = {'Question': q, 'answer': a}
    elif args.dataset == 'Story':
        with open('dataset/Story_query.json', 'r') as file:
            query_data = json.load(file)
    elif args.dataset == 'Meeting':
        with open('dataset/Meeting_query.json', 'r') as file:
            query_data = json.load(file)
    elif args.dataset == 'SQU':
        original_data = json.load(open(f'dataset/SQU_query.json'))
        query_data = defaultdict(dict)
        for i, d in enumerate(original_data):
            for qid, query in enumerate(d):
                assert int(i) == int(query['doc_id'])
                query_data[i][f'{i}_{qid}'] = {'Question': query['query'], 'answer': query['answer']}
    elif args.dataset == 'QM':
        original_data = json.load(open(f'dataset/QM_query.json'))
        query_data = defaultdict(dict)
        for i, d in enumerate(original_data):
            for qid, query in enumerate(d):
                assert int(i) == int(query['doc_id'])
                query_data[i][f'{i}_{qid}'] = {'Question': query['query'], 'answer': query['answer']}
    retrieval_save_list = []
    import time
    start = time.time()
    if args.ircot:
        model_id = f"meta-llama/Meta-Llama-3.1-{args.model_size}-Instruct"
        llm = LLM(model=model_id, tensor_parallel_size=1, gpu_memory_utilization=0.65, enable_prefix_caching=False, max_model_len=100000)
        MySamplingParams = SamplingParams(temperature=0.7, max_tokens=1000, top_p=0.95, presence_penalty=1.0, frequency_penalty=0.0)
    
    if args.rerank:
        reranker = SentenceTransformerRerank(
            model="BAAI/bge-reranker-large",
            top_n=10,
        )
    for i, data in enumerate(tqdm(query_data)):
        query = data['query']
        if args.ircot:
            retrieval_results = agent_reasoning(query_str=query, retriever=hipporag, args=args, llm=llm, MySamplingParams=MySamplingParams)
        else:
            retrieval_results = hipporag.retrieve(queries=[query], num_to_retrieve=args.topk)
            
        retrieval_results = retrieval_results[0] if isinstance(retrieval_results, list) else retrieval_results
        
        docs = retrieval_results.docs
        scores = retrieval_results.doc_scores.tolist()

        if (not args.ircot) and args.rerank:
            retrieved_nodes = [
                NodeWithScore(node=TextNode(text=t), score=float(s))
                for t, s in zip(docs, scores)
            ]
            query_bundle = QueryBundle(query_str=query)
            reranked_nodes = reranker.postprocess_nodes(retrieved_nodes, query_bundle)
            docs = [nws.node.text for nws in reranked_nodes]
            scores = [float(nws.score) if nws.score is not None else None for nws in reranked_nodes]
        
        retrieval_list = []
        for t, s in zip(docs, scores):
            retrieval_list.append({"text": t, "score": float(s) if s is not None else None})

        save = {}
        save['query'] = data['query']   
        save['answer'] = data['answer']   
        # save['question_type'] = data['question_type'] 
        save['retrieval_list'] = retrieval_list
        # save['gold_list'] = data['evidence_list']
        retrieval_save_list.append(save)
    end = time.time()
    print('time', end-start)
    
    with open(save_file, 'w') as json_file:
        json.dump(retrieval_save_list, json_file)
