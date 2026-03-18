import uuid
import os
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

def load_and_split(txt_path):
    """
    Loads a text file, splits it into chunks, and returns a list of 
    LangChain Document objects with unique IDs for Chroma compatibility.
    """
    if not os.path.exists(txt_path):
        raise FileNotFoundError(f"The file {txt_path} was not found.")

    with open(txt_path, "r", encoding="utf-8") as f:
        text = f.read()

    # Initialize the splitter
    # 800 characters is standard for financial docs to keep context together
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800, 
        chunk_overlap=50,
        length_function=len,
        is_separator_regex=False,
    )

    # Split the raw text into string chunks
    chunks = splitter.split_text(text)

    documents = []
    for i, chunk in enumerate(chunks):
        # Create a proper LangChain Document object
        doc = Document(
            page_content=chunk,
            metadata={
                "source": txt_path,
                "chunk_index": i
            }
        )
        
        # CRITICAL FIX: Manually assign a UUID to the 'id' attribute.
        # Latest Chroma versions (0.4+) expect this attribute to exist 
        # when using from_documents().
        doc.id = str(uuid.uuid4())
        
        documents.append(doc)

    return documents

# Quick test block
if __name__ == "__main__":
    # Create a dummy file if it doesn't exist for testing
    test_path = "data/jpm_10k.txt"
    if os.path.exists(test_path):
        docs = load_and_split(test_path)
        print(f"Successfully created {len(docs)} document chunks.")
        print(f"Sample ID: {docs[0].id}")
        print(f"Sample Content Preview: {docs[0].page_content[:100]}...")
    else:
        print(f"Please ensure {test_path} exists to run the test.")

