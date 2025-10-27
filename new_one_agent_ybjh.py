import pandas as pd
from numpy.ma.core import shape
from swarm import Swarm, Agent
# 利用OpenAI的接口（安装swarm时会自动下载），建立与ollama服务连接的客户端
from openai import OpenAI
import numpy as np

#连接api
openai_client = OpenAI(
    api_key="",
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)

# 实例化Swarm客户端
client = Swarm(openai_client)

data = pd.read_excel('C:/Users/Admin/Desktop/ybjh.xlsx')


# def transfer_to_agent_fgw():
#     return agent_fgw
# def transfer_to_agent_yh():
#     return agent_yh
# def transfer_to_agent_swb():
#     return agent_swb
# def transfer_to_agent_czb():
#     return agent_czb
# def transfer_to_agent_ybjh():
#     return agent_ybjh

# agent_fgw = Agent(
#     name="Agent fgw",
#     model="qwen2.5-7b-instruct-ft-202510092219-dd90",
# )
# agent_yh = Agent(
#     name="Agent yh",
#     model="qwen2.5-7b-instruct-ft-202510011759-53f2",
# )
# agent_swb = Agent(
#     name="Agent swb",
#     model="qwen2.5-7b-instruct-ft-202510100017-9e07",
# )
# agent_czb = Agent(
#     name="Agent czb",
#     model="qwen2.5-7b-instruct-ft-202510012331-fe81",
# )
# agent_ybjh = Agent(
#     name="Agent ybjh",
#     model="qwen2.5-7b-instruct-ft-202510012219-15de",
# )

agent_bg = Agent(
    name="Agent bg",
    model="qwen2.5-7b-instruct-ft-202510012219-15de",
)

for i in range(data.index.size):
    Q = data.iloc[i,0]
    print(Q)

    response = client.run(
        agent=agent_bg,
        messages=[{"role": "user",
                   "content": Q}],
    )
    print("{}：{}".format(response.agent.name, response.messages[-1]["content"]))
    data.iloc[i, 1] = response.messages[-1]["content"]
    data.to_excel('C:/Users/Admin/Desktop/ybjh.xlsx', index=False)



