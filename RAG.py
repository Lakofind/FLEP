import os, time, torch, re
import numpy as np
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.pydantic_v1 import Field
from pydantic import BaseModel
from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate
from langchain.chains.llm import LLMChain
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


# 加载chroma数据库
def get_chromadb():
    # 定义 Embeddings
    embedding_function = HuggingFaceEmbeddings(model_name=r"D:/multiagent/m3e-base")
    # 向量数据库持久化路径
    persist_directory = r"chroma_store"
    # 加载数据库
    vectordb = Chroma(
        persist_directory=persist_directory,
        embedding_function=embedding_function
    )
    return vectordb
    
qa_db = get_chromadb()



# RAG检索相关信息
info_text = '国内其他新闻媒体记者：我们知道，科技创新由于前期的投入高、不确定性强且都不具备可以抵押的资产，导致金融机构不愿意为之投入。今后在推动金融机构支持科技创新方面将采取哪些措施？谢谢。'

# 定义检索器，用于从chroma检索context
retriever = qa_db.as_retriever(search_type="similarity", search_kwargs={"k": 1})

# 根据用户的问题进行知识增强
retrieved_docs = retriever.invoke(info_text)
print("初步检索到的doc：",retrieved_docs)

# 查询到的知识
info = [item.page_content for item in retrieved_docs]
# 将所有知识整合成一个字符串
info_text = f' [end][start] '.join(info)

if info_text != '':
    info_text += ' [end]'
else:
    info_text = 'no context info!'

print(info_text)
