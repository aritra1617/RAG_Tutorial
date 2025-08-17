
from re import I
from tempfile import template
from langchain_ollama.llms import OllamaLLM as Ollama
from langchain_core.prompts import ChatPromptTemplate
from vector import retriever

model = Ollama(model="llama3.2")

template = """You are a expert in answering questions based on the context provided for customers reviews.
    Given the context: {context}, 
    what is the answer for {question}?"""


prompt = ChatPromptTemplate.from_template(template)

chain = prompt | model

while True:
    inp = input("Enter your question (q for quit): ")
    if inp.lower() == "q":
        break
    context = retriever.invoke(inp)
    print(context)
    res = chain.invoke({
        "context": context,
        "question": inp
    })

    print(res)
