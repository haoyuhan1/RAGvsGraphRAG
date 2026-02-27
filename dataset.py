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
from llama_index.vector_stores.chroma import ChromaVectorStore
import chromadb

from llama_index.core.indices.property_graph import ImplicitPathExtractor
from tqdm import tqdm
import gc


def get_dataset_index(args):

    if args.subdocs:
        persist_dir = f'./data/{args.dataset}_{args.embed_model}_subdocs'
    else:
        persist_dir = f'./data/{args.dataset}_{args.embed_model}'
    if os.path.exists(persist_dir):
        if args.subdocs:
            print(f"Loading index from {persist_dir}")
            indexs = {}
            for file_name in os.listdir(persist_dir):
                print('loading', file_name)
                storage_context = StorageContext.from_defaults(persist_dir=f"{persist_dir}/{file_name}")
                sub_index = load_index_from_storage(storage_context)
                indexs[file_name] = sub_index
            return indexs
        print(f"Loading index from {persist_dir}")
        storage_context = StorageContext.from_defaults(persist_dir=persist_dir)
        index = load_index_from_storage(storage_context)
        return index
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
    if 'text' in args.embed_model:
        embed_model = OpenAIEmbedding(model = args.embed_model)
    else:
        raise ValueError(f"Unknown embed model: {args.embed_model}")
    # transformations.append(embed_model)
    pipeline = IngestionPipeline(transformations=transformations)
    if args.subdocs:
        index = []
        for i, d in enumerate(tqdm(data)):
            if args.dataset == 'NovelQA':
                if isinstance(d, list):
                    i = d[0][0].split('.')[0]
                    d = [d[0][1]]
            nodes = pipeline.run(documents=d)
            sub_index = VectorStoreIndex(nodes, show_progress=True, embed_model=embed_model)
            sub_index.storage_context.persist(persist_dir=f"{persist_dir}/{i}")
            index.append(sub_index)
    else:
        nodes = pipeline.run(documents=data)
        index = VectorStoreIndex(nodes, show_progress=True, embed_model=embed_model)
        index.storage_context.persist(persist_dir=persist_dir)
        print('Saved index to', persist_dir)
    return index
    

def get_dataset_KG(args):
    llm = OpenAI(temperature=0.3, model=args.model)
    if args.dataset == 'news':
        reader = JSONReader()
        data = reader.load_data('dataset/corpus.json')
        extractor = NewsExtractor()
        extractor = None  
    elif args.dataset == 'hotpot':
        reader = JSONReader(dataset_name='hotpot')
        if args.subdocs:
            data = reader.load_data('dataset/hotpot_sub_contexts.json', subdocs=True)
        else:
            data = reader.load_data('dataset/hotpot_contexts.json')
        extractor = HotpotExtractor()
    elif args.dataset == 'NovelQA':
        reader = JSONReader(dataset_name='NovelQA')
        data = reader.load_data('dataset/NovelQA_contexts.json', subdocs=True)
        extractor = HotpotExtractor()
        extractor = None 
    elif args.dataset == 'NQ':
        reader = JSONReader(dataset_name='NQ')
        data = reader.load_data('dataset/NQ.json', subdocs=True)
        extractor = None 
    elif args.dataset == 'Story':
        reader = JSONReader(dataset_name='Story')
        data = reader.load_data('dataset/Story_content.json')
        extractor = HotpotExtractor()
    elif args.dataset == 'Meeting':
        reader = JSONReader(dataset_name='Meeting')
        data = reader.load_data('dataset/Meeting_content.json')
        extractor = HotpotExtractor()
    elif args.dataset == 'SQU':
        reader = JSONReader(dataset_name='SQU')
        data = reader.load_data('dataset/SQU_contexts.json', subdocs=True)
        extractor = None
    elif args.dataset == 'QM':
        reader = JSONReader(dataset_name='QM')
        data = reader.load_data('dataset/QM_contexts.json', subdocs=True)
        extractor = None
    else:
        raise ValueError(f"Unknown dataset: {args.dataset}")
    kg_extractor = DynamicLLMPathExtractor(
        llm=llm,
        max_triplets_per_chunk=50,
        num_workers=16,
        # Let the LLM infer entities and their labels (types) on the fly
        allowed_entity_types=None,
        # Let the LLM infer relationships on the fly
        allowed_relation_types=None,
        # LLM will generate any entity properties, set `None` to skip property generation (will be faster without)
        allowed_relation_props=[],
        # LLM will generate any relation properties, set `None` to skip property generation (will be faster without)
        allowed_entity_props=[],
    )
    text_splitter = SentenceSplitter(chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap)
    if extractor is not None:
        transformations = [text_splitter, extractor]
    else:
        transformations = [text_splitter]
    if not args.subdocs:
        client = chromadb.PersistentClient(f"./{args.dataset}_chroma_db_{args.model}")
        collection = client.get_or_create_collection(f"{args.dataset}_graph_vector_db")
        if not os.path.exists(f'./{args.dataset}_storage2'):
            index = PropertyGraphIndex.from_documents(
                data,
                llm=llm,
                embed_model=OpenAIEmbedding(model_name="text-embedding-ada-002"),
                embed_kg_nodes=True,
                kg_extractors=[ImplicitPathExtractor(), kg_extractor],
                # kg_extractors=[kg_extractor],
                graph_store=SimplePropertyGraphStore(),
                show_progress=True,
                vector_store=ChromaVectorStore(chroma_collection=collection),
                transformations=transformations,
                use_async=False,
            )
            index.storage_context.persist(persist_dir=f"./{args.dataset}_storage2_4o")
        else:
            print(f'Loading index from ./{args.dataset}_storage2')
            index = PropertyGraphIndex.from_existing(
                SimplePropertyGraphStore.from_persist_dir(f"./{args.dataset}_storage2"),
                vector_store=ChromaVectorStore(chroma_collection=collection),
                embed_model = OpenAIEmbedding(model_name="text-embedding-ada-002"),
                llm = llm,
            )
        return index
    else:
        if not os.path.exists(f'./{args.dataset}_storage2_subgraphs_{args.model}'):

            client = chromadb.PersistentClient(f"./{args.dataset}_chroma_db_subgraphs_{args.model}_4o")
            indexs = []
            for i, d in enumerate(tqdm(data)):

                collection = client.get_or_create_collection(f"{args.dataset}_graph_vector_db_{i}_4o")
                index = PropertyGraphIndex.from_documents(
                d,
                llm=llm,
                embed_model=OpenAIEmbedding(model_name="text-embedding-ada-002"),
                embed_kg_nodes=True,
                kg_extractors=[ImplicitPathExtractor(), kg_extractor],
                # kg_extractors=[kg_extractor],
                graph_store=SimplePropertyGraphStore(),
                show_progress=True,
                vector_store=ChromaVectorStore(chroma_collection=collection),
                transformations=transformations,
                use_async=True,
                )
                index.storage_context.persist(persist_dir=f"./{args.dataset}_storage2_subgraphs_{args.model}_4o/{i}")
                indexs.append(index)
                # print(i)
                del collection
                gc.collect()
            return indexs
        else:
            print(f'Loading index from ./{args.dataset}_storage2_subgraphs_{args.model}')
            indexs = {}
            client = chromadb.PersistentClient(f"./{args.dataset}_chroma_db_subgraphs_{args.model}")
            for file_name in os.listdir(f'./{args.dataset}_storage2_subgraphs_{args.model}'):
                collection = client.get_or_create_collection(f"{args.dataset}_graph_vector_db_{file_name}")
                index = PropertyGraphIndex.from_existing(
                    SimplePropertyGraphStore.from_persist_dir(f"./{args.dataset}_storage2_subgraphs_{args.model}/{file_name}"),
                    vector_store=ChromaVectorStore(chroma_collection=collection),
                    embed_model = OpenAIEmbedding(model_name="text-embedding-ada-002"),
                    llm = llm,
                )
                indexs[file_name] = index
            return indexs

if __name__ == "__main__":
    class Args:
        dataset = 'Story'
        # dataset = 'NovelQA'
        model = 'gpt-4o-mini'
        chunk_size = 256
        # chunk_size = 128
        chunk_overlap = 20
        # chunk_overlap = 50
        # embed_model = 'text-embedding-3-small'
        # embed_model = 'BAAI/bge-small-en-v1.5'
        embed_model = "text-embedding-ada-002"
        subdocs = False
    args = Args()
    import time
    start = time.time()
    #index = get_dataset_index(args)
    index = get_dataset_KG(args)
    end = time.time()
    print('time:', end-start)
    import ipdb; ipdb.set_trace()
