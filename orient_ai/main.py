from toolsf import *
import os
tools = [get_weather, 
         unit_converter, 
         search_document
         ]

from langchain_huggingface import (
    ChatHuggingFace,
    HuggingFaceEndpoint
)

from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    ToolMessage,
    SystemMessage
)

from dotenv import load_dotenv
from rag.ingest import pdf_processing



tool_map = {
    tool.name:tool for tool in tools
}

llm = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen2.5-7B-Instruct",
    task="text-generation",
    temperature=0.2,
)

chat_model = ChatHuggingFace(
    llm=llm
)

llm_with_tools = chat_model.bind_tools(
    tools
)

SYSTEM_PROMPT = SystemMessage("""
You are Orient AI.
the given tools for you are : [unit_converter, search_document,get_weather 
]

You are a helpful AI assistant.

Use tools whenever needed.if any question about pdf is provided, call search_document tool.  
""")

MAX_HISTORY = 20

def run_with_tools(messages: list, user_input : str) -> str:
    messages.append(HumanMessage(user_input))
    trimmed = [SYSTEM_PROMPT] + messages[-MAX_HISTORY:]
    response = llm_with_tools.invoke(trimmed)

    # Case 1: LLM wants to call tool(s)
    if response.tool_calls:
        # Add LLM's response (with tool_calls) to history
        messages.append(response)

        # Execute EACH tool the LLM requested
        for tool_call in response.tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]
            tool_id   = tool_call["id"]

            print(f"  🔧 Calling tool: {tool_name} with args: {tool_args}")

            # Run the tool
            selected_tool = tool_map[tool_name]
            if selected_tool == search_document:
                
                    pdf_path = input("enter the path of the pdf you want me to read : ")
                    pdf_processing(pdf_path)
                    result = selected_tool.invoke(tool_args)
            else:
                
                result = selected_tool.invoke(tool_args)

            # Feed result back as ToolMessage
            messages.append(ToolMessage(
                content=str(result),
                tool_call_id=tool_id
            ))
        trimmed = [SYSTEM_PROMPT] + messages[-MAX_HISTORY:]
        # LLM sees the tool results and gives final answer
        final = llm_with_tools.invoke(trimmed)
        messages.append(AIMessage(final.content))
        return final.content

    # Case 2: LLM answers directly (no tool needed)
    else:
        messages.append(AIMessage(response.content))
        return response.content
    
    
def main():
    print("\n =======ORIENT AI ======")
    chat_history = []
    
    while True:
        user_input = input("\n YOU: ")
        
        if user_input.lower() =="quit":
            break
        
        
        answer = run_with_tools(chat_history, user_input)
        
        print(f"ORIENT: {answer}")
        
if __name__ == "__main__":
    main()