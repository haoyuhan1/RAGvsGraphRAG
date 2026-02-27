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

from raptor import RetrievalAugmentation


def get_dataset_index(args):
    if args.subdocs:
        persist_dir = f'./raptor_output/{args.dataset}_subdocs'
    else:
        persist_dir = f'./raptor_output/{args.dataset}'    
    # ---------- load ----------
    if os.path.exists(persist_dir):
        print(f"Loading index from {persist_dir}")
        if args.subdocs:
            indexes = {}
            for file_name in os.listdir(persist_dir):
                subdir = os.path.join(persist_dir, file_name)
                if not os.path.isdir(subdir):
                    continue
                tree_file = os.path.join(subdir, "raptor_tree.pkl")
                if not os.path.exists(tree_file):
                    continue
                print("loading", file_name)
                indexes[file_name] = RetrievalAugmentation(tree=tree_file)
            return indexes
        else:
            tree_file = os.path.join(persist_dir, "raptor_tree.pkl")
            return RetrievalAugmentation(tree=tree_file)
    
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
        for idx, d in enumerate(tqdm(data)):
            doc_id = idx
            save_dir = os.path.join(persist_dir, str(doc_id))
            os.makedirs(save_dir, exist_ok=True)
            tree_file = os.path.join(save_dir, "raptor_tree.pkl")

            if os.path.exists(tree_file):
                raptor_rag = RetrievalAugmentation(tree=tree_file)
            else:
                if args.dataset == 'NovelQA' and isinstance(d, list):
                    doc_id = d[0][0].split('.')[0]
                    d = [d[0][1]]  

                nodes = pipeline.run(documents=d)
                docs = []
                for node in nodes:
                    docs.append(f"{node.text}")            

                raptor_rag = RetrievalAugmentation()
                raptor_rag.add_documents(docs, already_chunked=True)
                raptor_rag.save(tree_file)

            print('Indexed subdoc:', doc_id)
            index[doc_id] = raptor_rag
        return index

    else:
        nodes = pipeline.run(documents=data)

        docs = []
        for node in nodes:
            docs.append(f"{node.metadata['title']}\n{node.text}")

        os.makedirs(persist_dir, exist_ok=True)
        tree_file = os.path.join(persist_dir, "raptor_tree.pkl")

        raptor_rag = RetrievalAugmentation()
        raptor_rag.add_documents(docs, already_chunked=True)
        raptor_rag.save(tree_file)
        return raptor_rag


if __name__ == "__main__":
    class Args:
        # full doc
        # dataset = 'news'
        # dataset = 'hotpot'
        dataset = 'Story'
        # dataset = 'Meeting'
        subdocs = False

        # sub doc
        # dataset = 'NovelQA'
        # dataset = 'NQ'
        # dataset = 'SQU'
        # dataset = 'QM'
        # subdocs = True

        model = 'gpt-4o-mini'
        chunk_size = 256
        chunk_overlap = 20
        # embed_model = 'text-embedding-3-small'
        # embed_model = 'BAAI/bge-small-en-v1.5'
        embed_model = "text-embedding-ada-002"
        
    args = Args()
    import time
    start = time.time()
    index = get_dataset_index(args)
    end = time.time()
    print('time:', end-start)
    import ipdb; ipdb.set_trace()
