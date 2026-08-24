# from dotenv import load_dotenv  # to load all the env variables (like api keys) into the program

# load_dotenv()

# just 4 steps: doc load, splitting, embedding (also for chatting purpose) and store in vector form in database (for data ingestion pipeline)
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
## databases: chromaDB, FAISS, InMamory(i used)
from langchain_community.vectorstores import InMemoryVectorStore

from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings

import streamlit as st
from time import sleep

llm = ChatGroq(model="openai/gpt-oss-120b")
# llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash")

if "vector_db" not in st.session_state:
    st.session_state.vector_db = None

if "messages" not in st.session_state:
    st.session_state.messages = []

def document_process(path):
    # document loading
    loader = PyPDFLoader(path)      # ".\resume.pdf"
    docs = loader.load()

    # print(len(docs))

    # splitting (chunking)
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    docs = splitter.split_documents(docs)

    print(len(docs))

    # embedding
    # embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2-preview")
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    # embeddings = HuggingFaceEmbeddings(model_name="./all-MiniLM-L6-v2") # offline version

    # vector stores
    vector_db = InMemoryVectorStore.from_documents(documents=docs, embedding=embeddings)

    vector_db.similarity_search
    st.session_state.vector_db = vector_db
    st.session_state.document_uploaded = True

# data retrieval pipeline
## user query

# query = "what is the email id of the candidate?"

# query = "what do you think that he will get a job as a data scientist or not? and justify your answer"

# documents = vector_db.similarity_search(query=query, k=2)  #similarity search do 2 things: embedds the query automatically & do similarity search

# # print(len(documents[0].page_content))

# context = ""
# for doc in documents:
#     context = context + doc.page_content + "\n\n"

# prompt = f"""
#     You are a helpful assistant and provide answer based on the provided context. context: {context}, question: {query}
# """


# answer = llm.invoke(prompt)

# print(answer.content[0]["text"])


# chat UI
st.subheader("RAG chatbot - Ask Anything")

if "document_uploaded" not in st.session_state:
    st.session_state.document_uploaded = False

# document upload
if not st.session_state.document_uploaded:
    file = st.file_uploader(label="select your pdf file", type="pdf")
    if file:
        with open("uploaded_document.pdf", "wb") as f:
            f.write(file.getvalue())
        st.markdown("Document uploaded successfully")

        with st.spinner("Processing..."):
            document_process("./uploaded_document.pdf")

        st.markdown("Document Processed Successfully...")
        #sleep(2)
        st.rerun()


if st.session_state.document_uploaded and st.session_state.vector_db:
    for oneMessage in st.session_state.messages:
        role = oneMessage["role"]
        content = oneMessage["content"]

        st.chat_message(role).markdown(content)


    query = st.chat_input("Ask Anything...")
    if query:

        st.session_state.messages.append({"role":"user", "content":query})

        st.chat_message("user").markdown(query)
        documents = st.session_state.vector_db.similarity_search(query, k=2)
        context = ""

        for doc in documents:
            context += doc.page_content + "\n\n"

        # prompt = f"""
        #     You are a Retrieval-Augmented Generation (RAG) assistant.

        #     Use only the retrieved document context to answer the user's question.

        #     Guidelines:
        #     - Never use external knowledge.
        #     - Never invent or assume facts.
        #     - If the answer is not found in the context, say:
        #     "I couldn't find that information in the retrieved document."
        #     - Quote important details exactly when appropriate.
        #     - Keep the answer concise unless the user requests a detailed explanation.
        #     - Format the response using bullet points when it improves readability.

        #     Retrieved Context:
        #     {context}

        #     User Question:
        #     {query}

        #     Answer:
        #     """

        prompt = f""" you are a helpful assistant and you provide answers for user questions based on the provided context. context: {context} and question: {query} """

        result = llm.invoke(prompt)

        print(result.content)
        st.session_state.messages.append({"role":"ai", "content":result.content})
        # print(result.content[0]["text"])
        st.chat_message("ai").markdown(result.content)
