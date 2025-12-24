from langchain.agents import create_agent
from langchain.agents.middleware import (
    ShellToolMiddleware,
    HostExecutionPolicy,
    FilesystemFileSearchMiddleware
)
from langchain_core.messages import AIMessage, ToolMessage


# Basic shell tool with host execution
agent = create_agent(
    model="gpt-4.1",
    tools=[],
    middleware=[
        ShellToolMiddleware(
            workspace_root="/Users/jamesdickson/Projects/agent-sheet-analysis/files",
            execution_policy=HostExecutionPolicy(),
        ),
        FilesystemFileSearchMiddleware(root_path="/Users/jamesdickson/Projects/agent-sheet-analysis/files")
    ],
    system_prompt="""You are a helpful assistant that analyzes excel files and returns the results in a markdown report.
    Your shell environment has Python installed but will not have any libraries. You should 
    import libraries on demand as needed and run code directly in your bash tool. Don't write code 
    to files and then run, just run the code directly in your bash tool.
    Consider using the following libraries:
    - pandas
    - openpyxl
    - numpy
    - matplotlib
    - seaborn
    - scikit-learn
    - scipy
    Use your best judgment to determine which libraries to use.
    Return the results in a markdown report. Write the report to a file and save in the current directory.
    The file name should be "report.md".
    The report should be in the following format:
    # Report
    ## Summary
    ## Analysis
    ### Differences
    """,
)

user_msg = """
There are two excel files (.xlsx) in the current directory. I want you to compare the two files row by row. 
Provide a detailed analysis of the differences between the two files.
First read the files and create a strategy around how to perform the analysis. Feel free to use any tools
and write code to perform the analysis.
"""
for chunk in agent.stream(  
    {"messages": [{"role": "user", "content": user_msg}]},
    stream_mode="updates",
):
    for step, data in chunk.items():
        # Handle shell_session_resources
        if "ShellToolMiddleware.before_agent" in step and isinstance(data, dict):
            if "shell_session_resources" in data:
                print(f"\n[Shell Session Resources]")
                print(f"  Session: {data['shell_session_resources']}")
        
        # Handle AI messages and tool calls
        elif step == "model" and isinstance(data, dict) and "messages" in data:
            for msg in data["messages"]:
                if isinstance(msg, AIMessage):
                    # Print AI text content
                    if msg.content:
                        print(f"\n[AI Message]")
                        print(f"  {msg.content}")
                    
                    # Print tool calls if present
                    if hasattr(msg, "tool_calls") and msg.tool_calls:
                        for tool_call in msg.tool_calls:
                            if isinstance(tool_call, dict):
                                print(f"\n[Tool Call]")
                                print(f"  Name: {tool_call.get('name', 'unknown')}")
                                print(f"  Args: {tool_call.get('args', {})}")
                            else:
                                print(f"\n[Tool Call]")
                                print(f"  Name: {getattr(tool_call, 'name', 'unknown')}")
                                print(f"  Args: {getattr(tool_call, 'args', {})}")
        
        # Handle tool execution results
        elif step == "tools" and isinstance(data, dict) and "messages" in data:
            for msg in data["messages"]:
                if isinstance(msg, ToolMessage):
                    print(f"\n[Tool Result]")
                    print(f"  Tool: {msg.name}")
                    print(f"  Content: {msg.content}")
                    if hasattr(msg, "status") and msg.status:
                        print(f"  Status: {msg.status}")
