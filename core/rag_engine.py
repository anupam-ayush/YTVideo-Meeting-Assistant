#driver code for vector_store.py

import os 
from dotenv import load_dotenv
load_dotenv()

# from langchain_groq import ChatGroq
# from langchain_google_genai import ChatGoogleGenerativeAI

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from core.vector_store import build_vector_store, load_vector_store, get_retriever, make_collection_name


# def get_llm():

#     return ChatGoogleGenerativeAI(model = "gemma-4-26b-a4b-it", temperature = 0.3)
#     # return ChatGroq(model = "openai/gpt-oss-120b", temperature = 0.3)

#######################
from core.llm import get_llm
#######################

#format the docs 
def format_docs(docs):
    return "\n\n".join([doc.page_content for doc in docs])


###################################################

def _helper_build_chain_from_store(vector_store):

    #getting retriver
    retriever = get_retriever(vector_store, k=8)
    
    llm = get_llm("rag")
    ################
    rewrite_llm = get_llm("fast")

    # 1) rewrite follow-up questions into standalone search queries
    rewrite_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Given the conversation history and the latest user question, rewrite the "
            "question so it is completely standalone for searching a meeting transcript. "
            "If it is already standalone, return it unchanged. Return ONLY the question.",
        ),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question}"),
    ])

    rewrite_chain = rewrite_prompt | rewrite_llm | StrOutputParser()

    # 2) answer using retrieved context and structured message history
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """You are an expert meeting assistant. Answer the user's question 
                based ONLY on the meeting transcript context and chat history provided below.

                If the answer is not found in the context, say: 
                "I could not find this information in the meeting transcript."

                Always be concise and precise. If quoting someone, mention it clearly.

                Context from meeting transcript:
                {context}""",
        ),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question}"),
    ])

    def retrieve_with_history(inputs: dict) -> str:
        history = inputs.get("chat_history", [])
        search_query = (
            rewrite_chain.invoke({"chat_history": history, "question": inputs["question"]}).strip()
            if history
            else inputs["question"]
        )
        docs = retriever.invoke(search_query)
        return format_docs(docs)



    #LCEL rag pipeline
    rag_chain = (
        {
            # "context": retriever | RunnableLambda(format_docs),
            # "question": RunnablePassthrough()
            "context": RunnableLambda(retrieve_with_history),
            "question": lambda x: x["question"],
            "chat_history": lambda x: x.get("chat_history", ""),
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain


####################################################


#building rag chain
def build_rag_chain(transcript: str, title: str, summary: str):

    #building vector store
    collection_name = make_collection_name(title)
    vector_store = build_vector_store(transcript, title, summary, collection_name)
    return _helper_build_chain_from_store(vector_store)

    # #getting retriver
    # retriever = get_retriever(vector_store, k= 4)
    
    # llm = get_llm()

    # prompt = ChatPromptTemplate.from_messages([
    #     (
    #         "system",
    #         """You are an expert meeting assistant. Answer the user's question 
    #             based ONLY on the meeting transcript context provided below.

    #             If the answer is not found in the context, say: 
    #             "I could not find this information in the meeting transcript."

    #             Always be concise and precise. If quoting someone, mention it clearly.

    #             Context from meeting transcript:
    #             {context}""",
    #     ),
        
    #     ("human", "{question}"),
    # ])

    # #LCEL rag pipeline

    # rag_chain = (
    #     {"context": retriever | RunnableLambda(format_docs),
    #     "question": RunnablePassthrough()}
    #     | prompt
    #     | llm
    #     | StrOutputParser()
    # )

    # return rag_chain

#if user wants to query on old videos
def load_rag_chain(collection_name: str):
    vector_store = load_vector_store(collection_name)
    if vector_store._collection.count() == 0:
        raise RuntimeError(f"Collection '{collection_name}' is empty.")
    return _helper_build_chain_from_store(vector_store)
    
    # retriever =get_retriever(vector_store, k=4)

    # llm = get_llm()

    # prompt = ChatPromptTemplate.from_messages([
    #     (
    #         "system",
    #         """You are an expert meeting assistant. Answer the user's question 
    #             based ONLY on the meeting transcript context provided below.

    #             If the answer is not found in the context, say: 
    #             "I could not find this information in the meeting transcript."

    #             Always be concise and precise. If quoting someone, mention it clearly.

    #             Context from meeting transcript:
    #             {context}""",
    #     ),
        
    #     ("human", "{question}"),
    # ])


    # rag_chain = (
    #     {"context": retriever | RunnableLambda(format_docs),
    #     "question": RunnablePassthrough()}
    #     | prompt
    #     | llm
    #     | StrOutputParser()
    # )

    # return rag_chain

def ask_question(rag_chain, question: str, chat_history: list | None = None) -> str:

    # print("Question: ", question)
    answer = rag_chain.invoke({"question": question, "chat_history": chat_history or []})

    # print("Answer: ", answer)
    return answer
