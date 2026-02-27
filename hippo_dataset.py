from llama_index.core import Document, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter, TokenTextSplitter
from llama_index.core.ingestion import IngestionPipeline
import json, os
from utils import JSONReader
from llama_index.embeddings.openai import OpenAIEmbedding
from extractors import NewsExtractor, HotpotExtractor
from llama_index.core import StorageContext, load_index_from_storage
from llama_index.core.indices.property_graph import SimpleLLMPathExtractor, DynamicLLMPathExtractor
from llama_index.core import Settings
from llama_index.llms.openai import OpenAI
from llama_index.core import PropertyGraphIndex
from llama_index.core.graph_stores import SimplePropertyGraphStore

from llama_index.core.indices.property_graph import ImplicitPathExtractor
from tqdm import tqdm
import gc
from hipporag import HippoRAG


def get_dataset_index(args):
    save_dir = f'hippo_output/{args.dataset}' # Define save directory for HippoRAG objects (each LLM/Embedding model combination will create a new subdirectory)
    llm_model_name = 'gpt-4o-mini' # Any OpenAI model name
    embedding_model_name = 'text-embedding-ada-002'
    if not args.subdocs:
        if os.path.exists(save_dir):
            print(f"Loading existing HippoRAG index from {save_dir}")
            hipporag = HippoRAG(save_dir=save_dir, 
                        llm_model_name=llm_model_name,
                        embedding_model_name=embedding_model_name) 
            return hipporag
        hipporag = HippoRAG(save_dir=save_dir, 
                        llm_model_name=llm_model_name,
                        embedding_model_name=embedding_model_name)
    if args.dataset == 'news':
        reader = JSONReader()
        data = reader.load_data('dataset/corpus.json')
        text_splitter = SentenceSplitter(chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap)
        transformations = [text_splitter, NewsExtractor()]
    elif args.dataset == 'hotpot':
        reader = JSONReader(dataset_name='hotpot')
        if args.subdocs:
            data = reader.load_data('dataset/hotpot_sub_contexts.json', subdocs=True)
        else:
            data = reader.load_data('dataset/hotpot_contexts.json')
        text_splitter = SentenceSplitter(chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap)
        transformations = [text_splitter, HotpotExtractor()]
    elif args.dataset == 'NovelQA':
        reader = JSONReader(dataset_name='NovelQA')
        data = reader.load_data('dataset/NovelQA_contexts.json', subdocs=True)
        text_splitter = SentenceSplitter(chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap)
        transformations = [text_splitter, HotpotExtractor()]
    elif args.dataset == 'NQ':
        reader = JSONReader(dataset_name='NQ')
        data = reader.load_data('dataset/NQ.json', subdocs=True)
        text_splitter = SentenceSplitter(chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap)
        transformations = [text_splitter]
    elif args.dataset == 'Story':
        reader = JSONReader(dataset_name='Story')
        data = reader.load_data('dataset/Story_content.json')
        text_splitter = SentenceSplitter(chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap)
        transformations = [text_splitter, HotpotExtractor()]
    elif args.dataset == 'Meeting':
        reader = JSONReader(dataset_name='Meeting')
        data = reader.load_data('dataset/Meeting_content.json')
        text_splitter = SentenceSplitter(chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap)
        transformations = [text_splitter, HotpotExtractor()]
    elif args.dataset == 'SQU':
        reader = JSONReader(dataset_name='SQU')
        data = reader.load_data('dataset/SQU_contexts.json', subdocs=True)
        text_splitter = SentenceSplitter(chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap)
        transformations = [text_splitter]
    elif args.dataset == 'QM':
        reader = JSONReader(dataset_name='QM')
        data = reader.load_data('dataset/QM_contexts.json', subdocs=True)
        text_splitter = SentenceSplitter(chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap)
        transformations = [text_splitter]
    else:
        raise ValueError(f"Unknown dataset: {args.dataset}")
    # transformations.append(embed_model)
    pipeline = IngestionPipeline(transformations=transformations)
    if args.subdocs:
        index = {} 
        for i, d in enumerate(tqdm(data)):
            if args.dataset == 'NovelQA':
                if isinstance(d, list):
                    i = d[0][0].split('.')[0]
                    d = [d[0][1]]
            nodes = pipeline.run(documents=d)
            docs = []
            for node in nodes:
                docs.append(f"{node.text}")
            save_dir = f'hippo_output/{args.dataset}/{i}' # Define save directory for HippoRAG objects (each LLM/Embedding model combination will create a new subdirectory)
            llm_model_name = 'gpt-4o-mini' # Any OpenAI model name
            embedding_model_name = 'text-embedding-ada-002'
            if not os.path.exists(save_dir):
                hipporag = HippoRAG(save_dir=save_dir, 
                        llm_model_name=llm_model_name,
                        embedding_model_name=embedding_model_name)
                hipporag.index(docs=docs)
            else:
                hipporag = HippoRAG(save_dir=save_dir, 
                        llm_model_name=llm_model_name,
                        embedding_model_name=embedding_model_name)
            print('Indexed subdoc:', i)
            index[i] = hipporag
    else:
        nodes = pipeline.run(documents=data)
        docs = []
        for node in nodes:
            docs.append(f"{node.metadata['title']}\n{node.text}")
        hipporag.index(docs=docs)
        index = hipporag
    return index


if __name__ == "__main__":
    class Args:
        # dataset = 'Meeting'
        # dataset = 'hotpot'
        #dataset = 'NovelQA'
        dataset = 'QM'
        model = 'gpt-4o-mini'
        chunk_size = 256
        # chunk_size = 128
        chunk_overlap = 20
        # chunk_overlap = 50
        # embed_model = 'text-embedding-3-small'
        # embed_model = 'BAAI/bge-small-en-v1.5'
        embed_model = "text-embedding-ada-002"
        subdocs = True
    args = Args()
    import time
    start = time.time()
    index = get_dataset_index(args)
    end = time.time()
    print('time:', end-start)
    import ipdb; ipdb.set_trace()
