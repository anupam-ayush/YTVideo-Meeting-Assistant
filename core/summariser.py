from dotenv import load_dotenv
load_dotenv()

# from langchain_groq import ChatGroq
# from langchain_google_genai import ChatGoogleGenerativeAI

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_core.runnables import RunnableLambda, RunnablePassthrough

import os

# def get_llm():

#     return ChatGoogleGenerativeAI(model = "gemma-4-26b-a4b-it", temperature = 0.3)
#     # return ChatGroq(model = "openai/gpt-oss-120b", temperature = 0.3)

#################################

from core.llm import get_llm

##################################


#chunking
def split_transcript(transcript: str) -> list:

    splitter = RecursiveCharacterTextSplitter(
        chunk_size= 3000,
        chunk_overlap=200
    )

    return splitter.split_text(transcript)

#summary
def summarise(transcript: str) -> str:

    # llm = get_llm()
    ###################
    map_llm = get_llm("fast")
    ###################

    map_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "Summarise this portion of a meeting transcript concisely."),
            ("human", "{text}")
        ]
    )

    map_chain = map_prompt | map_llm | StrOutputParser()


    chunks = split_transcript(transcript)

    chunk_summaries = [map_chain.invoke({"text": chunk}) for chunk in chunks]

    combined = "\n\n".join(chunk_summaries)

    combined_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", 
                        "You are an expert meeting summariser. Combine these partial summaries"
                        " into one final professional meeting summary in bullet points."
            ),
            ("human", "{text}"),
        ]
    )

    ##################
    reduce_llm = get_llm("summarise")
    ##################

    # combined_chain = (
    #     RunnablePassthrough() | RunnableLambda(lambda x: {"text": x}) | combined_prompt | llm | StrOutputParser()
    # ) or
    combined_chain = {"text": RunnablePassthrough()} | combined_prompt | reduce_llm | StrOutputParser()

    return combined_chain.invoke(combined)



def generate_title(transcript: str) -> str:
    llm =get_llm("fast")

    title_chain = (
        RunnablePassthrough () | RunnableLambda(lambda x: {"text": x}) 
        | ChatPromptTemplate.from_messages([
            (
                "system",
                "Based on the meeting transcript, generate a short professional meeting title"
                " (max 10 words). Only return the title, nothing else."
            ),
            ("human", "{text}"),
        ])
        | llm
        | StrOutputParser()
    )

    return title_chain.invoke(transcript[:2000])