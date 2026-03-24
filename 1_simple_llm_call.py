from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq

load_dotenv()

prompt = PromptTemplate.from_template("{question}")

model = ChatGroq(model='moonshotai/kimi-k2-instruct-0905')
parser = StrOutputParser()

chain = prompt | model | parser

result = chain.invoke({"question": "What is the capital of Bangladesh?"})
print(result)

