'''
https://microsoft.github.io/graphrag/examples_notebooks/local_search/
'''

import os

import pandas as pd
import tiktoken
import asyncio
from collections import defaultdict

from graphrag.query.context_builder.entity_extraction import EntityVectorStoreKey
from graphrag.query.indexer_adapters import (
    read_indexer_covariates,
    read_indexer_entities,
    read_indexer_relationships,
    read_indexer_reports,
    read_indexer_text_units,
)
from graphrag.query.indexer_adapters import (
    read_indexer_communities,
    read_indexer_entities,
    read_indexer_reports,
)
from graphrag.query.llm.oai.chat_openai import ChatOpenAI
from graphrag.query.llm.oai.embedding import OpenAIEmbedding
from graphrag.query.llm.oai.typing import OpenaiApiType
from graphrag.query.question_gen.local_gen import LocalQuestionGen
from graphrag.query.structured_search.local_search.mixed_context import (
    LocalSearchMixedContext,
)
from graphrag.query.structured_search.global_search.community_context import (
    GlobalCommunityContext,
)
from graphrag.query.structured_search.local_search.search import LocalSearch
from graphrag.query.structured_search.global_search.search import GlobalSearch
from graphrag.vector_stores.lancedb import LanceDBVectorStore
import json
from tqdm import tqdm

dataset = 'news'
dataset = 'hotpot'
dataset = 'Story'
dataset = 'SQU'
dataset = 'QM'
dataset = 'NQ'
# dataset = 'NovelQA_RAG_new'
def load_search_engine(subdir):
    INPUT_DIR = f"./{dataset}/{subdir}/output"
    LANCEDB_URI = f"{INPUT_DIR}/lancedb"

    COMMUNITY_REPORT_TABLE = "create_final_community_reports"
    ENTITY_TABLE = "create_final_nodes"
    ENTITY_EMBEDDING_TABLE = "create_final_entities"
    RELATIONSHIP_TABLE = "create_final_relationships"
    COVARIATE_TABLE = "create_final_covariates"
    TEXT_UNIT_TABLE = "create_final_text_units"
    COMMUNITY_LEVEL = 3

    # parquet files generated from indexing pipeline

    COMMUNITY_TABLE = "create_final_communities"



    # read nodes table to get community and degree data
    entity_df = pd.read_parquet(f"{INPUT_DIR}/{ENTITY_TABLE}.parquet")
    entity_embedding_df = pd.read_parquet(f"{INPUT_DIR}/{ENTITY_EMBEDDING_TABLE}.parquet")

    entities = read_indexer_entities(entity_df, entity_embedding_df, COMMUNITY_LEVEL)

    community_df = pd.read_parquet(f"{INPUT_DIR}/{COMMUNITY_TABLE}.parquet")
    entity_df = pd.read_parquet(f"{INPUT_DIR}/{ENTITY_TABLE}.parquet")
    report_df = pd.read_parquet(f"{INPUT_DIR}/{COMMUNITY_REPORT_TABLE}.parquet")
    entity_embedding_df = pd.read_parquet(f"{INPUT_DIR}/{ENTITY_EMBEDDING_TABLE}.parquet")

    communities = read_indexer_communities(community_df, entity_df, report_df)
    reports = read_indexer_reports(report_df, entity_df, COMMUNITY_LEVEL)
    entities = read_indexer_entities(entity_df, entity_embedding_df, COMMUNITY_LEVEL)

    print(f"Total report count: {len(report_df)}")
    print(
        f"Report count after filtering by community level {COMMUNITY_LEVEL}: {len(reports)}"
    )


    api_key = ''
    llm_model = 'gpt-4o-mini'
    embedding_model = 'text-embedding-ada-002'

    llm = ChatOpenAI(
        api_key=api_key,
        model=llm_model,
        api_type=OpenaiApiType.OpenAI,  # OpenaiApiType.OpenAI or OpenaiApiType.AzureOpenAI
        max_retries=20,
    )

    # token_encoder = tiktoken.get_encoding("cl100k_base")
    token_encoder = tiktoken.encoding_for_model(llm_model)

    text_embedder = OpenAIEmbedding(
        api_key=api_key,
        api_base=None,
        api_type=OpenaiApiType.OpenAI,
        model=embedding_model,
        deployment_name=embedding_model,
        max_retries=20,
    )


    context_builder = GlobalCommunityContext(
        community_reports=reports,
        communities=communities,
        entities=entities,  # default to None if you don't want to use community weights for ranking
        token_encoder=token_encoder,
    )

    context_builder_params = {
        "use_community_summary": False,  # False means using full community reports. True means using community short summaries.
        "shuffle_data": True,
        "include_community_rank": True,
        "min_community_rank": 0,
        "community_rank_name": "rank",
        "include_community_weight": True,
        "community_weight_name": "occurrence weight",
        "normalize_community_weight": True,
        "max_tokens": 12_000,  # change this based on the token limit you have on your model (if you are using a model with 8k limit, a good setting could be 5000)
        "context_name": "Reports",
    }

    map_llm_params = {
        "max_tokens": 2000,
        "temperature": 0.0,
        "response_format": {"type": "json_object"},
    }

    reduce_llm_params = {
        "max_tokens": 2000,  # change this based on the token limit you have on your model (if you are using a model with 8k limit, a good setting could be 1000-1500)
        "temperature": 0.0,
    }

    search_engine = GlobalSearch(
        llm=llm,
        context_builder=context_builder,
        token_encoder=token_encoder,
        max_data_tokens=50_000,  # change this based on the token limit you have on your model (if you are using a model with 8k limit, a good setting could be 5000)
        map_llm_params=map_llm_params,
        reduce_llm_params=reduce_llm_params,
        allow_general_knowledge=False,  # set this to True will add instruction to encourage the LLM to incorporate general knowledge in the response, which may increase hallucinations, but could be useful in some use cases.
        json_mode=True,  # set this to False if your LLM model does not support JSON mode.
        context_builder_params=context_builder_params,
        concurrent_coroutines=32,
        response_type="multiple paragraphs",  # free form text describing the response type and format, can be anything, e.g. prioritized list, single paragraph, multiple paragraphs, multiple-page report
    )
    return search_engine

if dataset == 'news':
    data = json.load(open('./GraphRAG/dataset/MultiHopRAG.json'))
elif dataset == 'hotpot':
    data = json.load(open('./GraphRAG/dataset/hotpot_qa.json'))
elif dataset == 'Story':
    data = json.load(open(f'./GraphRAG/dataset/Story_query.json'))

if dataset == 'NovelQA_RAG_new':
    data = json.load(open(f'GraphRAG/dataset/NovelQA_qa.json'))
elif dataset == 'NQ':
    original_data = json.load(open(f'GraphRAG/dataset/NQ.json'))
    data = defaultdict(dict)
    for i, d in enumerate(original_data):
        for qid, (q, a) in enumerate(zip(d['questions'], d['answer'])):
            data[i][f'{i}_{qid}'] = {'Question': q, 'Answer': a}
elif dataset == 'SQU':
    original_data = json.load(open(f'GraphRAG/dataset/SQU_query.json'))
    data = defaultdict(dict)
    for i, d in enumerate(original_data):
        for qid, query in enumerate(d):
            assert int(i) == int(query['doc_id'])
            data[i][f'{i}_{qid}'] = {'Question': query['query'], 'Answer': query['answer']}
elif dataset == 'QM':
    original_data = json.load(open(f'GraphRAG/dataset/QM_query.json'))
    data = defaultdict(dict)
    for i, d in enumerate(original_data):
        for qid, query in enumerate(d):
            assert int(i) == int(query['doc_id'])
            data[i][f'{i}_{qid}'] = {'Question': query['query'], 'Answer': query['answer']}

async def run_search(search_engine, queries):
    retrieval_save_list = []
    for qid, d in tqdm(queries.items()):
        query = d['Question']
        print(query)
        result = await search_engine.asearch(query)  # Ensure async call
        save = {
            "query": d["Question"],
            "answer": d["Answer"],
            "retrieval_list": result.reduce_context_data,
            "result": result.response,
        }
        retrieval_save_list.append(save)

    return retrieval_save_list

if __name__ == "__main__":
    all_retrieval_save_list = []
    for data_dir, queries in data.items():
        print(f"Processing {data_dir}")
        search_engine = load_search_engine(data_dir)
        retrieval_save_list = asyncio.run(run_search(search_engine, queries))
        all_retrieval_save_list.extend(retrieval_save_list)
        json.dump(retrieval_save_list, open(f'temp/{dataset}_retrieval_{data_dir}.json', 'w'))
    json.dump(all_retrieval_save_list, open(f'{dataset}_retrieval_global1.json', 'w'))
