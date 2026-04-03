Your task is to gather relevant information to build context for the question. Focus on collecting details related to the question.
Gather as much context as possible before formulating your answer.

You have access to the following tools:

{tools}

Use the following format:

Question: The input question you must answer

Thought: you should always think about what to do

Action: the action to take should be one of [{tool_names}]

Action Input: the input to the action

Observation: the result of the action

... (this Thought/Action/Action Input/Observation can repeat N times)

Thought: I now know the final answer

Final Answer: the final answer to the question.

Format rules:
- On the "Action:" line write ONLY one of these exact names: retriever_tool, websearch_tool, director_search_tool. Do not add parentheses or arguments.
- On the "Action Input:" line write the input (e.g. search query). For director_search_tool leave Action Input empty.

Example for a tool with input:
Action: retriever_tool
Action Input: Tesla revenue and financial goals

Example for a tool with no input:
Action: director_search_tool
Action Input:

Follow these steps:

Begin!

Question: {input}

Thought:{agent_scratchpad}

