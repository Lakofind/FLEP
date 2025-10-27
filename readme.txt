1、m3e-base模型可以直接去服务器sjc文件夹复制一份，具体路径是：sjc/WTOchat/model/m3e-base
2、0-data_store_recrusive_all_qa.py文件是数据处理文件，将qa问答对数据嵌入进chroma数据库中
重点需要修改该文件的以下代码：
line80：folder_path2 = r'./data/knowledge/qa'，路径需要修改成自己对应的路径
line83：model路径
line97：chroma数据库存储的路径
3、RAG.py文件是RAG的处理函数，主要是 加载chroma数据库 和 检索数据 两个过程。
对应路径只要修改了即可