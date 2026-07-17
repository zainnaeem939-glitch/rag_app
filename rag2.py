# ================== INSTALL FIRST ==================
# pip install langchain langchain-core langchain-classic langchain-groq \
# langchain-huggingface langchain-text-splitters langchain-community \
# faiss-cpu python-dotenv pypdf sentence-transformers \
# unstructured pandas openpyxl python-docx docx2txt


# ================== IMPORTS ==================
import os
from dotenv import load_dotenv

# Document Loaders
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    CSVLoader,
    UnstructuredExcelLoader,
    Docx2txtLoader,
)

# Text Splitter
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Embeddings
from langchain_huggingface import HuggingFaceEmbeddings

# Vector Store
from langchain_community.vectorstores import FAISS

# LLM
from langchain_groq import ChatGroq

# Chains
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain

# Prompt
from langchain_core.prompts import ChatPromptTemplate


# ================== LOAD API KEY ==================
# load_dotenv()

# GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# if GROQ_API_KEY is None:
#     raise ValueError("GROQ_API_KEY not found in .env file.")
# GROQ_API_KEY = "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"

# ================== DOCUMENT LOADER ==================
def load_document(aidocx):
    extension = os.path.splitext(file_path)[1].lower()

    if extension == ".pdf":
        loader = PyPDFLoader(file_path)

    elif extension == ".txt":
        loader = TextLoader(file_path, encoding="utf-8")

    elif extension == ".csv":
        loader = CSVLoader(file_path)

    elif extension in [".xlsx", ".xls"]:
        loader = UnstructuredExcelLoader(file_path)

    elif extension == ".docx":
        loader = Docx2txtLoader(file_path)

    else:
        return []

    docs = loader.load()

    for doc in docs:
        doc.metadata["source_file"] = os.path.basename(file_path)

    return docs


# ================== LOAD ALL FILES FROM FOLDER ==================
folder_path = "knowledge_base"

all_docs = []

print("\nLoading documents...\n")

for file in os.listdir(folder_path):

    file_path = os.path.join(folder_path, file)

    if os.path.isfile(file_path):

        try:
            docs = load_document(file_path)

            if docs:
                all_docs.extend(docs)
                print(f"Loaded: {file}")

        except Exception as e:
            print(f"Skipped {file} -> {e}")

print(f"\nTotal documents loaded: {len(all_docs)}")


# ================== TEXT SPLITTING ==================
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

split_docs = text_splitter.split_documents(all_docs)

print(f"Total chunks created: {len(split_docs)}")


# ================== EMBEDDINGS ==================
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# ================== VECTOR DATABASE ==================
vectorstore = FAISS.from_documents(
    documents=split_docs,
    embedding=embeddings
)

retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k":5}
)


# ================== LLM ==================
llm = ChatGroq(
    model="openai/gpt-oss-120b",
    api_key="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"
)


# ================== PROMPT ==================
system_prompt = """
You are a helpful AI assistant.

Answer the user's question using ONLY the provided context whenever possible.

If the answer cannot be found in the context, clearly say that it is not present in the uploaded documents and then provide your best general knowledge answer.

Context:
{context}
"""

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system_prompt),
        ("human", "{input}")
    ]
)


# ================== CREATE RAG ==================
question_answer_chain = create_stuff_documents_chain(
    llm,
    prompt
)

rag_chain = create_retrieval_chain(
    retriever,
    question_answer_chain
)


# ================== CHAT LOOP ==================
print("\n")
print("="*60)
print("      MULTI-DOCUMENT RAG CHATBOT")
print("="*60)
print("Supported formats:")
print(" PDF")
print(" DOCX")
print(" TXT")
print(" CSV")
print(" XLSX")
print("="*60)

while True:

    query = input("\nYou: ")

    if query.lower() in ["exit", "quit", "bye"]:
        print("\nGoodbye!")
        break

    response = rag_chain.invoke(
        {
            "input": query
        }
    )

    print("\nAssistant:")
    print(response["answer"])
    