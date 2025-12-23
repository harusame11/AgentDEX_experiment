import os
import json
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent
from langchain_core.prompts import ChatPromptTemplate

# --- 引入工具库 ---
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_community.tools import WikipediaQueryRun
from langchain_community.document_loaders import WikipediaLoader
from langchain_community.tools import ArxivQueryRun
from langchain_community.utilities import ArxivAPIWrapper
from langchain_experimental.tools import PythonREPLTool
from langchain_core.tools import tool
# --- 配置 ---
DEEPSEEK_API_KEY = "sk-20a882166b5041e4bc34af189d2b993a" # 请确保这是有效的 Key
DEEPSEEK_BASE_URL = "https://api.deepseek.com" # V3/R1 通用
DEEPSEEK_MODEL_CHAT = "deepseek-chat"

# --- 初始化工具 ---
search_tool = DuckDuckGoSearchRun()

@tool
def get_full_wiki_page(query: str) -> str:
    """
    Use this tool to get the FULL content of a Wikipedia page.
    Crucial for finding lists (like discographies, filmographies) that are often at the bottom of the page.
    Input should be the entity name (e.g. 'Mercedes Sosa').
    """
    try:
        # 实例化 Loader，注意这里 max_docs=1 表示只取最匹配的那一个页面
        # doc_content_chars_max 设大一点，确保能读到页面底部的列表
        loader = WikipediaLoader(query=query, load_max_docs=1, doc_content_chars_max=30000) 
        documents = loader.load()
        
        if not documents:
            return "No Wikipedia page found for this query."
            
        # Loader 返回的是 Document 对象列表，我们需要提取 page_content
        return documents[0].page_content
        
    except Exception as e:
        return f"Error fetching Wikipedia page: {str(e)}"


arxiv_wrapper = ArxivAPIWrapper(top_k_results=2, doc_content_chars_max=20000)
arxiv_tool = ArxivQueryRun(api_wrapper=arxiv_wrapper)

python_tool = PythonREPLTool()

# 定义工具集合
ALL_TOOLS_MAP = {
    "search": search_tool,
    "wiki": get_full_wiki_page,
    "arxiv": arxiv_tool,
    "code": python_tool
}

class WorkAgent:
    def __init__(self, agent_id, model_name, tools, desc, cost_rate, api_key, base_url=None):
        self.agent_id = agent_id
        self.cost_rate = cost_rate
        self.model_name = model_name
        self.desc = desc
        self.stats = {
            "usage_count": 0,
            "success_count": 0,
            "success_rate": 0.0,
            "total_cost": 0.0
        }
        self.load_stats()
        
        self.llm = ChatOpenAI(
            model=model_name,
            temperature=0.1,
            api_key=api_key,
            base_url=base_url
        )
        
       
        if tools:
            # state_modifier 相当于 System Prompt
            system_instruction = (
                "You are a helpful assistant designed to use tools to answer questions. "
                "You have access to the following tools. "
                "Process: \n"
                "1. Analyze the task.\n"
                "2. Call the appropriate tool.\n"
                "3. Observe and get the output.\n"
                "4. Repeat if necessary.\n"
                "5. When you have the answer, output it in the format: 'FINAL ANSWER: [YOUR ANSWER]'.\n\n"
            )
            self.app = create_react_agent(self.llm, tools, prompt=system_instruction)
        else:
            self.app = None

    def execute(self, task_input):
        try:
            # 1. 定义两个变量：当前捕捉到的答案，和最后的兜底答案
            final_output = ""
            last_valid_content = ""  # 关键：用于存储上一次不为空的内容
            
            if self.app:
                inputs = {"messages": [("user", task_input)]}
                
                print(f"\n🔵 [任务开始] Agent: {self.agent_id}")
                
                # 使用 stream 获取每一步的执行细节
                for event in self.app.stream(inputs, config={"recursion_limit": 50}):
                    
                    for node_name, state in event.items():
                        print(f"\n👉 [执行节点]: {node_name}")
                        
                        if "messages" in state and len(state["messages"]) > 0:
                            last_message = state["messages"][-1]
                            
                            # --- 安全获取内容 ---
                            content = ""
                            if hasattr(last_message, "content"):
                                content = last_message.content
                            elif isinstance(last_message, dict):
                                content = last_message.get("content", "")
                            else:
                                content = str(last_message)
                            
                            # --- 关键逻辑修改 ---
                            if content and content.strip():
                                # 只要内容不为空，就更新“兜底答案”
                                last_valid_content = content
                                
                                # 如果发现了 FINAL ANSWER 关键字，直接锁定
                                if "FINAL ANSWER" in content:
                                    final_output = content

                                # 打印日志
                                print(f"📝 [思考/回复]: {content[:200]}...")
                            
                            # 打印工具调用
                            if hasattr(last_message, "tool_calls") and last_message.tool_calls:
                                print(f"🛠️ [调用工具]: {last_message.tool_calls}")
                                
                            # 打印工具返回
                            msg_type = getattr(last_message, "type", "") if hasattr(last_message, "type") else last_message.get("type", "")
                            if msg_type == "tool":
                                print(f"✅ [工具返回结果]: {content[:200]}...")
                
                # --- 循环结束后，决定最终返回值 ---
                if final_output:
                    output = final_output
                elif last_valid_content:
                    # 如果没有标准格式的 Final Answer，就用最后一句“人话”
                    output = last_valid_content
                    # 可以在这里强行补一个 FINAL ANSWER 前缀，方便后续正则提取（可选）
                    if "FINAL ANSWER" not in output:
                        output = f"FINAL ANSWER: {output}"
                else:
                    output = "Error: Agent executed but returned no content."

            else:
                response = self.llm.invoke(task_input)
                output = response.content
            
            # 简单的成本估算
            estimated_cost = self.cost_rate * 0.001 
            return output, estimated_cost
            
        except Exception as e:
            print(f"❌ 发生错误: {e}")
            import traceback
            traceback.print_exc()
            return f"Execution Failed: {str(e)}", 0.0
        
    def update_metrics(self, is_success, cost):
        self.stats["usage_count"] += 1
        self.stats["total_cost"] += cost
        if is_success:
            self.stats["success_count"] += 1
        if self.stats["usage_count"] > 0:
            self.stats["success_rate"] = self.stats["success_count"] / self.stats["usage_count"]
        self.save_stats()

    def save_stats(self):
        filename = f"ledger/{self.agent_id}.json"
        os.makedirs("ledger", exist_ok=True)
        with open(filename, "w") as f:
            json.dump(self.stats, f)

    def load_stats(self):
        filename = f"ledger/{self.agent_id}.json"
        if os.path.exists(filename):
            with open(filename, "r") as f:
                self.stats = json.load(f)