from langchain_groq import ChatGroq
import requests
from langchain_community.tools import DuckDuckGoSearchRun
from langchain.agents import create_agent
from langchain_classic.agents import create_react_agent,AgentExecutor
from langchain_classic import hub
from dotenv import load_dotenv

load_dotenv()

search_tool = DuckDuckGoSearchRun()

llm = ChatGroq(model='qwen/qwen3-32b')

prompt = hub.pull("hwchase17/react")  # pulls the standard ReAct agent prompt

agent = create_react_agent(
    llm=llm,
    tools=[search_tool],
    prompt=prompt
)

# Step 4: Wrap it with AgentExecutor
agent_executor = AgentExecutor(
    agent=agent,
    tools=[search_tool],
    verbose=True,
    max_iterations=5
)

# What is the release date of Dhadak 2?
# What is the current temp of gurgaon
# Identify the birthplace city of Kalpana Chawla (search) and give its current temperature.

# Step 5: Invoke
response = agent_executor.invoke({"input": "do you know realese date dom "})
print(response)

print(response['output'])