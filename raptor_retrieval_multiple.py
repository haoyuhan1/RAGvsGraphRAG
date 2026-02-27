from raptor_dataset import get_dataset_index
import argparse
import json
from tqdm import tqdm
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
    q = question_prompt.format(question=question)
    if thoughts is not None:
        q += " ".join(thoughts)

    prompt = (
        f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
        f"{system_prompt}<|eot_id|>"
        f"<|start_header_id|>user<|end_header_id|>\n\n"
        f"Context:\n{retrieved_nodes}\n\n{q}<|eot_id|>"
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
    out_docs = "\n\n".join([d for d, _ in items])
    out_scores = np.asarray([s for _, s in items], dtype=np.float64)
    return out_docs, out_scores.tolist()


def merge_query_solutions_keep_topk(qs1, qs2, scores1, scores2, topk: int, score_merge: str = "max"):
    qs1 = qs1[0] if isinstance(qs1, list) else qs1
    qs2 = qs2[0] if isinstance(qs2, list) else qs2

    context1 = [seg.strip() for seg in re.split(r"\n\s*\n", qs1) if seg.strip()]
    context2 = [seg.strip() for seg in re.split(r"\n\s*\n", qs2) if seg.strip()]

    merged_docs, merged_scores = merge_docs_scores_keep_topk(
        context1, scores1,
        context2, scores2,
        topk=topk,
        score_merge=score_merge,
    )

    return merged_docs, merged_scores

def agent_reasoning(query_str, retriever, args, llm, MySamplingParams):
    step = 1

    current_query = query_str
    thoughts: list[str] = []
    retrieved_docs, scores = retriever.retrieve(query=query_str, return_scores=True, top_k=args.topk)

    while step <= args.max_steps:
        message = build_input_prompt(current_query, retrieved_docs, thoughts)
        responses = llm.generate(message, MySamplingParams)
        response = responses[0].outputs[0].text
        if isinstance(response, Exception):
            raise response from None

        thoughts.append(response)

        if "So the answer is:" in response:
            break

        step += 1

        retrieval_query = response
        new_ret_docs, new_scores = retriever.retrieve(query=retrieval_query, return_scores=True, top_k=args.topk)
        # Union: concatenate new docs, dedup by content, keep all
        existing_chunks = [seg.strip() for seg in re.split(r"\n\s*\n", retrieved_docs[0] if isinstance(retrieved_docs, list) else retrieved_docs) if seg.strip()]
        new_chunks = [seg.strip() for seg in re.split(r"\n\s*\n", new_ret_docs[0] if isinstance(new_ret_docs, list) else new_ret_docs) if seg.strip()]
        seen = {_doc_key(c) for c in existing_chunks}
        for c, s in zip(new_chunks, new_scores):
            k = _doc_key(c)
            if k not in seen:
                seen.add(k)
                existing_chunks.append(c)
                scores.append(s)
        retrieved_docs = "\n\n".join(existing_chunks)

    return retrieved_docs, scores


if __name__ == "__main__":
    args = parse_args()
    raptor_rags = get_dataset_index(args)
    method = 'raptor_rag'
    text = 'withtext'
    rerank = 'rerank' if args.rerank else 'norerank'
    subdocs = 'subdocs' if args.subdocs else 'alldocs'
    ircot = 'ircot' if args.ircot else 'noircot'
    save_file = f'output/{args.dataset}_{method}_{args.embed_model}_{rerank}_{text}_{subdocs}_retrieval_newchunk-4o.json'
    
    if args.ircot:
        save_file = f'output/{args.dataset}_{method}_{args.embed_model}_{rerank}_{text}_{subdocs}_retrieval_{args.model_size}_newchunk-4o-{ircot}.json'
    elif args.rerank:
        save_file = f'output/{args.dataset}_{method}_{args.embed_model}_{rerank}_{text}_{subdocs}_retrieval_top{args.topk}.json'
    else:
        save_file = f'output/{args.dataset}_{method}_{args.embed_model}_{rerank}_{text}_{subdocs}_retrieval_newchunk-4o.json'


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
                query_data[i][f'{i}_{qid}'] = {'Question': q, 'Answer': a}
    elif args.dataset == 'Story':
        with open('dataset/Story_query.json', 'r') as file:
            query_data = json.load(file)
    elif args.dataset == 'Meeting':
        with open('dataset/Meeting_query.json', 'r') as file:
            query_data = json.load(file)
    elif args.dataset == 'SQU':
        original_data = json.load(open(f'dataset/SQU_query.json'))
        query_data = defaultdict(dict)
        # import ipdb; ipdb.set_trace()
        for i, d in enumerate(original_data):
            for qid, query in enumerate(d):
                assert int(i) == int(query['doc_id'])
                query_data[i][f'{i}_{qid}'] = {'Question': query['query'], 'Answer': query['answer']}
    elif args.dataset == 'QM':
        original_data = json.load(open(f'dataset/QM_query.json'))
        query_data = defaultdict(dict)
        # import ipdb; ipdb.set_trace()
        for i, d in enumerate(original_data):
            for qid, query in enumerate(d):
                assert int(i) == int(query['doc_id'])
                query_data[i][f'{i}_{qid}'] = {'Question': query['query'], 'Answer': query['answer']}
    retrieval_save_list = []
    import time
    import re
    start = time.time()
    if args.ircot:
        model_id = f"meta-llama/Meta-Llama-3.1-{args.model_size}-Instruct"
        llm = LLM(model=model_id, tensor_parallel_size=1, gpu_memory_utilization=0.35, enable_prefix_caching=False, max_model_len=100000)
        MySamplingParams = SamplingParams(temperature=0.7, max_tokens=1000, top_p=0.95, presence_penalty=1.0, frequency_penalty=0.0)
    
    if args.rerank:
        reranker = SentenceTransformerRerank(
            model="BAAI/bge-reranker-large",
            top_n=10,
        )  

    for doc_id, data in tqdm(query_data.items()):
        # import ipdb;ipdb.set_trace()
        print(doc_id)
        raptor_rag = raptor_rags[str(doc_id)]
        for qid, d in data.items():
            query = d['Question']
            if args.ircot:
                retrieval_results, scores = agent_reasoning(query_str=query, retriever=raptor_rag.retriever, args=args, llm=llm, MySamplingParams=MySamplingParams)
            else:
                retrieval_results, scores = raptor_rag.retriever.retrieve(query=query, return_scores=True, top_k=args.topk)
            retrieval_results = retrieval_results[0] if isinstance(retrieval_results, list) else retrieval_results
            context_list = [seg.strip() for seg in re.split(r"\n\s*\n", retrieval_results) if seg.strip()]
            
            docs = context_list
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

            for text, score in zip(docs, scores):
                dic = {}
                dic['text'] = text
                dic['score'] = float(score)
                retrieval_list.append(dic)            
            save['retrieval_list'] = retrieval_list
            retrieval_save_list.append(save)
    end = time.time()
    print('time', end-start)
    
    with open(save_file, 'w') as json_file:
        json.dump(retrieval_save_list, json_file)
