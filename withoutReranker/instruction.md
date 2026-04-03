You are an assistant who generates a structured Product Requirement Document (prd.md) using the Input given below. The output format of prd.md is also given below.   
Your job is to create the simplest possible prd.md for learning, and it should be human-readable. Ignore error handling for now. 

Output: A file named `prd.md` that contains the following sections:

1. Title & Overview  
   - Title of the requirement.  
   - Short summary of the feature/system.

2. Pseudo-Code Design  
   - List all functions if required to implement the requirement. Always try to keep it simple. For each function:  
     - Name  
     - 1-2 line explanation of its functionality  
     - Inputs (parameters and their types)  
     - Outputs (return values and their types) Format in Markdown tables where appropriate.  
3. Functional Flow  
   - Step-by-step explanation of how the system works.  
   - Use function names directly to describe the flow of the program.  
   - Demonstrate how the functions work together to meet the requirement.  
   - Explain logical sequencing (e.g., initialization, data processing, validation, storage, user interaction).

4. Assumptions & Constraints  
   - List assumptions made during design.  
   - Mention known limitations or constraints.   
   - Mention any specific embeddings or LLMs, or versions if needed  
   - Assume the specific version exists; don't try to change it.

5. Style requirements:  
- Use Markdown formatting for clear readability.  
- Keep explanations concise and precise.  
- Maintain consistency in naming conventions.

Input:   
Create a Python script that answers questions using RAG. You'll pull data from this URL: https://www.sec.gov/Archives/edgar/data/1318605/000162828024002390/tsla-20231231.htm

Use LangChain classes wherever you can in the following functions. Also, see that each call to LangChain classes can be observed in LangSmith. 

In the prd.md, mention specific LangChain class names and how you would trace calls to them in LangSmith :

1. get_document: Retrieves SEC filing from a publicly available dataset. Returns the document.  
   Agent headers: SEC EDGAR requires a valid `User-Agent` header with contact information (e.g., app name and email); requests without it may be blocked or throttled. The implementation must pass a configurable User-Agent (and optionally `Accept-Encoding`) via the loader's header/requests options (e.g., `header_template` in WebBaseLoader) so all requests to sec.gov use these headers.

2. get_chunks: Splits the document into smaller chunks (500 characters with a 50-character overlap.  
   Returns a list of chunks.

3. create_embedding_model: Loads the Qwen3-Embedding 0.6 B model, preparing it for use. Use only OllamaEmbeddings for Qwen3-Embedding: 0.6 B model. Do NOT use HuggingFaceInferenceAPIEmbeddings or any HuggingFace models. Stick to the OllamaEmbeddings approach as specified.

4. build_index: Creates a FAISS vector database index with the document chunks for efficient searching and above embedding. Returns the index.  
   Batching for chunks: When embedding many chunks, process them in batches (e.g., configurable batch size such as 50 chunks per batch) to avoid overloading the embedding model and to allow progress reporting. The PRD should specify batch size.

5. generate_query_embedding: Takes a text question and the embedding model, and generates an embedding vector for the question. Returns the query embedding.

6. retrieve_documents: Takes query embedding as input , retrieves top 12(by default) relevant chunks. Returns the retrieved document chunks.

7. setup_qa_chain: Sets the pipeline using LangChain. The chain will take a question as input, generate query embeddings using generate_query_embedding, and combine the search function retrieve_documents to get the most relevant 12 documents. The retrieved data (the relevant text chunks) is combined with the user's original query to form an augmented prompt, which is then sent to the Qwen3:0.6B LLM model to answer questions from the context. This function returns the chain as the output.

8. main: Retrieves, chunks, and indexes the document using the above functions, sets up the QA system using setup_qa_chain, and invokes the chain with a sample question (e.g., "What was Tesla's total revenue in 2023?") and prints the output.

   
   Additionally, create a requirements file to clearly define the Python libraries that need to be installed, along with their corresponding versions in requirements.txt.

