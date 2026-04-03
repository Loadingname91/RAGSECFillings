You are an assistant who refactors an existing structured Product Requirement Document (prd.md) using the Input given below. The output format of prd.md is also given below. 
Your job is to create the simplest possible prd.md for learning, and it should be human-readable. Ignore error handling for now. 

**Output**: A file named `prd.md` that contains the following sections:

1. **Title & Overview**
   - Title of the requirement.
   - Short summary of the feature/system.

2. **Pseudo-Code Design**
   - List all **functions if** required to implement the requirement. Always try to keep it simple. For each **function**:
     - Name
     - 1–2 line explanation of its functionality
     - Inputs (parameters and their types)
     - Outputs (return values and their types) Format in Markdown tables where appropriate.
3. **Functional Flow**
   - Step-by-step explanation of how the system works.
   - Use **function names** directly to describe the flow of the program.
   - Demonstrate how the functions work together to meet the requirement.
   - Explain logical sequencing (e.g., initialization, data processing, validation, storage, user interaction).

4. **Assumptions & Constraints**
   - List assumptions made during design.
   - Mention known limitations or constraints.
   - Mention any specific embeddings or LLMs, or versions if needed
   - Assume the specific version exists; don't try to change it.

5. **Style requirements**:
   - Use Markdown formatting for clear readability.
   - Keep explanations concise and precise.
   - Maintain consistency in naming conventions.

**Input**:

Given existing prd.md that answers questions with RAG using langchain and langsmith for traceability, reranker for efficiency, and query decomposition, we need to now follow ReAct framework reasoning (thinking) and then perform actions such as websearch to answer questions which are outside the context of the retrieved document, such as getting LinkedIn profiles or other related public information. This is implemented using tool calls, so we need to create different tools for various purposes and ask the LLM to decide which tool to call depending on the question. Modify or add the functions below as needed.

1.) setup_qa_chain --> refactor this to name retriever_tool
The tool will take questions as input, decompose the queries using the LLM, generate subquery embeddings using generate_query_embedding, and combine the search function retrieve_documents to get the most relevant 30 documents from the indexed chunks. They are then further reranked along with the document to get the 12 most relevant chunks. The retrieved data (the relevant text chunks) is combined with the user's original subquery to form an augmented prompt, which is then sent to the GPT4o mini LLM model to answer questions from the context. This is continued until all subqueries are answered, and then the answers are concatenated.
Returns: The answer retrieved from the context of the document.
 LangSmith Trace: Capture the creation and execution of the vector store retriever chain, logging the time and performance of each component.


 
2.) websearch_tool 
We need to use the SerpAPIWrapper from the langchain utilities to do a web search and return appropriate contextual responses. Returns: processes and formats the raw search results into a readable string, extracting title, snippet, and link for each result up to the specified number of results(5).
 LangSmith Trace: Capture the creation and execution of the web search tool, logging the time and performance of SerpAPIWrapper and parsing, as well as the output.

3.) director_search_tool
We need to use a LinkedIn search tool to enable the LLM to search for the directors of the companies listed in the document, and optionally, their LinkedIn profiles. First, we will reload the document from the text file, taking the last 2000 characters, as this may contain director names. We will search for the director's names using the Chatgpt4o mini LLM model in that chunk. We can also find the LinkedIn profiles of the directors on LinkedIn.com using the SerpAPIWrapper from langchain utilities. Call SerpAPI only when the list of directors is extracted from the text. Pay special attention to signature sections that list individuals with titles such as "Director" or "Chief Executive Officer and Director."
Make sure that for SerpAPI:
1. Use search.results() instead of search.run() to get full structured data.
2. Put "site:linkedin.com/in/" directly in the search query string.
3. Extract URLs from the results organic_results array.
4. Add proper error handling.
Don't use regexes.
 Returns: list of director names in CSV format(with LinkedIn profiles).
 LangSmith Trace: Capture the LLM call and also the time for the Serpapi wrapper call, logging the time and performance of each component, as well as the output director names and LinkedIn profiles.

4.) setup_react_chain
Write the above function in implementation to do the following:
Create a new React agent using the langchain agents library.


Ensure the document is chunked and stored in the FAISS index using the existing methods: build_index, get_document, and get_chunks.


Initialise the new React agent using the LLM ChatGPT4o mini LLM model, as well as the list of tools we have created
1.) Retriever tool: Answers questions about Tesla's SEC filing, including financials, revenue, expenses, business operations, and company information.
2.) Web Search tool: Searches the web for current information not in the SEC filing, such as upcoming events, auto shows, recent news, or 2025 information. Use this for real-time or future-oriented questions
3.) Director Search tool: Finds board of directors, their LinkedIn profiles, and education/background information from the SEC filing. Returns director names, LinkedIn URLs, and profile details, including education and work experience. Use this ONLY when specifically asked about directors or board members.


Additionally, use a prompt that generates a React agent system prompt for a research assistant, utilizing the file react-prompt.md located in the same folder.

ReAct output format: The LLM must output tool calls in strict format. On the "Action:" line it must write only one of the exact tool names (retriever_tool, websearch_tool, director_search_tool) with no parentheses or arguments. On the "Action Input:" line it must write the input for that tool (e.g. search query); for director_search_tool (no arguments) Action Input must be left empty. The prompt in react-prompt.md must include explicit format rules and two examples (one tool with input, one with no input) so the model follows this format.

Normalizing parser: The implementation must use a custom ReAct output parser that normalizes the parsed action (e.g. strips trailing () so director_search_tool() becomes director_search_tool) and optionally normalizes tool input "None" to empty string, and pass this parser to create_react_agent(..., output_parser=...). Document this in the PRD under setup_react_chain and/or Assumptions & Constraints.

Now, using the AgentExecutor utility from langchain utilities, execute the ReAct agent. It manages the interaction between the agent and the tools.
 Returns: The fully set up React agent.
 LangSmith Trace: Capture the creation and execution of the React agent, logging the time and performance of each component.


5.) main: 
Change the sample question in the main to use a sample question that demonstrates the benefit of the ReAct agent. Also, call the React agent to answer the sample question instead of setting up the QA chain. For example, ask:
 Who are the directors of Tesla? What are their LinkedIn handles? What are the financial goals of Tesla this year? What is the next auto show that Tesla will participate in?
LangSmith Trace: Trace the entire main flow, capturing the time, errors, and outputs at each stage.


** Important **:
Make sure to scan the exisiting prd.md file to figure out key performance indicators of the system that will apply to the new prd.md file as well or any restricitions to accessing 3rd party APIs handled in the existing prd.md file.
