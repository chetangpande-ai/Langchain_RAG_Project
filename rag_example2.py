from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters    import RecursiveCharacterTextSplitter


FILE_PATH="D:\\Chetan Pande\\AI-ML-2025\\agentic-ai-2.0\\Langchain_RAG_Project\\data\\llama2.pdf"
loader=PyPDFLoader(FILE_PATH)
pages=loader.load()
print(len(loader.load()))

#Text spliter
splitter=RecursiveCharacterTextSplitter(
    chunk_size=500, #hyper parameters
    chunk_overlap=50
)

split_docs=splitter.split_documents(pages)

