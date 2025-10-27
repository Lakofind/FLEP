from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.document_loaders import JSONLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_experimental.text_splitter import SemanticChunker
# from langchain.chains import RetrievalQA
import os, time, re

import warnings
# 忽略所有警告
warnings.filterwarnings('ignore')


### 数据清洗函数
def data_cleaning(text):
    # 使用正则表达式清洗字符串
    cleaned_text = re.sub(r'\n', '', text).strip()
    # 将多个空格替换为一个空格
    cleaned_text = re.sub(r'\s+', ' ', cleaned_text)  
    return cleaned_text

### jsonloder 元数据摘取函数
def metadata_func(record: dict, metadata: dict) -> dict:
    metadata["title"] = record.get("title")
    return metadata

### 1. 配置 JSON 文本提取，使用 JSONLoader
def load_json(json_path):
    # 加载 JSON 文档
    loader = JSONLoader(
    file_path = json_path,
    jq_schema = '.[]',
    text_content = False,
    content_key="QA",
    metadata_func=metadata_func,
)
    '''
    documents是一个列表，里面每一个元素都是Document对象; 每一个Document对象里面包含metadata和page_content两个内容
    metadata包括source（文档来源）和page（pdf第几页）; page_content是字符串类型，装着page页的内容 
    ''' 
    documents = loader.load()
    return documents

### 1. 配置 PDF 文本提取，使用 PyPDFLoader
def load_pdf(pdf_path):
    # 加载 PDF 文档
    loader = PyPDFLoader(pdf_path)
    '''
    documents是一个列表，里面每一个元素都是Document对象; 每一个Document对象里面包含metadata和page_content两个内容
    metadata包括source（文档来源）和page（pdf第几页）; page_content是字符串类型，装着page页的内容 
    ''' 
    documents = loader.load()
    return documents

### 2. 配置文本分割器，使用 SemanticChunker
def split_text(documents,chunk_size,chunk_overlap):
    # SemanticChunker 可以根据字符、段落或句子递归地分割文本
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    # text_splitter = SemanticChunker(embedding_model)
    '''
    将文档分割为多个 chunk; split_docs和documents类似 都是Document对象的列表
    唯一不同的是 split_docs 中的元素可能来自同一页; documents 里每个元素都是来自不同页的
    若想要查看列表元素的内容，使用 XX.page_content即可查看
    '''
    split_docs = text_splitter.split_documents(documents)
    return split_docs

### 3. 使用 Chroma 作为向量数据库
def create_vectorstore(split_docs, embedding_function, persist_directory):
    vectorstore = Chroma(persist_directory=persist_directory, embedding_function=embedding_function)
    vectorstore.add_documents(split_docs)
    return vectorstore


# ### 4.开始处理并存储数据
# folder_path1 = r'./data/knowledge/pdf'
# files1 = os.listdir(folder_path1)
### 4.开始处理并存储数据
folder_path2 = r'/knowledge'
files2 = os.listdir(folder_path2)


embedding_function = HuggingFaceEmbeddings(model_name=r"D:\multiagent\m3e-base")
print(f"文本嵌入模型m3e-base加载成功！开始处理QA Pairs数据.......")


for file in files2:
    try:
        file_path = os.path.join(folder_path2,file)
        # 第一步：加载 JSON 文档
        documents = load_json(file_path)
        # 第二步：定义文本分块器
        split_docs = split_text(documents,1500,200)
        # 第三步：定义 Hugging Face 的嵌入模型（m3e-base）
        # 第四步：创建 Chroma 向量存储
        # 定义持久化路径
        persist_directory = r"chroma_store"
        # 创建chromadb
        vector_store = create_vectorstore(split_docs,embedding_function,persist_directory)
        print(f"{file} 成功存储进chroma！")
    except Exception as e:
        print(f"处理文件{file}时出现错误：{e}")
        continue

