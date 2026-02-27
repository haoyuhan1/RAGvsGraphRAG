from dataset import get_dataset_index, get_dataset_KG
import argparse
from llama_index.core.postprocessor import LLMRerank
from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.core import QueryBundle
import json
from tqdm import tqdm
from llama_index.llms.openai import OpenAI
from llama_index.core import Settings
from llama_index.core.postprocessor import SentenceTransformerRerank
from llama_index.core.indices.property_graph import PGRetriever, VectorContextRetriever, LLMSynonymRetriever
from llama_index.embeddings.openai import OpenAIEmbedding
import os

Settings.llm = OpenAI(temperature=0, model="gpt-3.5-turbo")
Settings.embed_model = OpenAIEmbedding(model_name="text-embedding-ada-002")
Settings.chunk_size = 512

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='news')
    parser.add_argument('--embed_model', type=str, default='text-embedding-ada-002')
    parser.add_argument('--chunk_size', type=int, default=256)
    parser.add_argument('--chunk_overlap', type=int, default=20)
    parser.add_argument('--topk', type=int, default=20)
    parser.add_argument('--rerank_topk', type=int, default=10)
    parser.add_argument('--rerank', action='store_true', default=False)
    parser.add_argument('--withtext', action='store_true', default=False)
    parser.add_argument('--subdocs', action='store_true', default=False)
    parser.add_argument('--model', type=str, default='gpt-4o-mini')
    return parser.parse_args()



def get_retrieved_nodes(query_str, retriever, args):

    retrieved_nodes = retriever.retrieve(query_str)
    if args.rerank:
        query_bundle = QueryBundle(query_str)
        reranker = SentenceTransformerRerank(
            model = "BAAI/bge-reranker-large",
            top_n=args.rerank_topk,
        )
        retrieved_nodes = reranker.postprocess_nodes(
            retrieved_nodes, query_bundle
        )
    return retrieved_nodes


if __name__ == "__main__":
    args = parse_args()
    index = get_dataset_KG(args)
    method = 'graphrag'
    text = 'withtext' if args.withtext else 'notext'
    rerank = 'rerank' if args.rerank else 'norerank'
    sub_docs = 'subdocs' if args.subdocs else 'alldocs'
    save_file = f'output/{args.dataset}_{method}_{args.embed_model}_{rerank}_{text}_{sub_docs}_retrieval_test.json'
    print(save_file)
    embed_model=OpenAIEmbedding(model_name="text-embedding-ada-002")
    llm = OpenAI(temperature=0.3, model="gpt-3.5-turbo")
    llm = OpenAI(temperature=0.3, model="gpt-4o-mini")
    if not args.subdocs:
        sub_retrievers = [LLMSynonymRetriever(index.property_graph_store, llm=llm, path_depth=2, include_text=args.withtext, include_properties=True, limit=200), 
                        VectorContextRetriever(index.property_graph_store, similarity_top_k=100, include_text=args.withtext, path_depth=2, embed_model=embed_model, vector_store=index.storage_context.vector_store), 
                        ]
        sub_retrievers = [VectorContextRetriever(index.property_graph_store, similarity_top_k=100, include_text=args.withtext, path_depth=2, embed_model=embed_model, vector_store=index.storage_context.vector_store)]
        retriever = PGRetriever(sub_retrievers=sub_retrievers)

    if args.dataset == 'news':
        with open('dataset/MultiHopRAG.json', 'r') as file:
            query_data = json.load(file)
    elif args.dataset == 'hotpot':
        with open('dataset/hotpot_qa.json', 'r') as file:
            query_data = json.load(file)
    elif args.dataset == 'novelqa':
        with open('dataset/NovelQA.json', 'r') as file:
            query_data = json.load(file)
    elif args.dataset == 'Story':
        with open('dataset/Story_query.json', 'r') as file:
            query_data = json.load(file)
    elif args.dataset == 'Meeting':
        with open('dataset/Meeting_query.json', 'r') as file:
            query_data = json.load(file)
    else:
        raise ValueError('Dataset not found')
    retrieval_save_list = []

    import time
    start = time.time()
    with open(f'{save_file[:-5]}_single.json', 'a') as f:
        for i, data in enumerate(tqdm(query_data)):
            print(i)
            query = data['query']
            if args.subdocs:
                sub_retrievers = [LLMSynonymRetriever(index[i].property_graph_store, llm=llm, path_depth=2, include_text=args.withtext, include_properties=True, limit=200), 
                            VectorContextRetriever(index[i].property_graph_store, similarity_top_k=100, include_text=args.withtext, path_depth=2, embed_model=embed_model, vector_store=index[i].storage_context.vector_store), 
                            ]
                retriever = PGRetriever(sub_retrievers=sub_retrievers)
            try:
                nodes_score = get_retrieved_nodes(query, retriever, args)
                retrieval_list = []
                print(len(nodes_score))
                print('query:', query)
                for ns in nodes_score:
                    dic = {}
                    dic['text'] = ns.get_content()
                    dic['score'] = float(ns.get_score())
                    retrieval_list.append(dic)
            except:
                retrieval_list = []
                print(f'error {i}')
            save = {}
            save['query'] = data['query']   
            save['answer'] = data['answer']   
            # save['question_type'] = data['question_type'] 
            save['retrieval_list'] = retrieval_list
            # save['gold_list'] = data['evidence_list']   
            retrieval_save_list.append(save)
            json.dump(save, f)
            f.write('\n')
    end = time.time()
    print('time', end-start)
