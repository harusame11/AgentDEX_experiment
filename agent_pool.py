from work_agent import WorkAgent, DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, DEEPSEEK_MODEL_CHAT, ALL_TOOLS_MAP
from dotenv import load_dotenv
import os
load_dotenv()
# 构建 Agent 注册表
AGENT_REGISTRY = {
    "search_agent_1": WorkAgent(
        agent_id="1",
        model_name=os.getenv("DeepSeek_V3.2"),
        tools=[ALL_TOOLS_MAP["search"]],  
        desc="A web search expert. Useful for finding current events.",
        cost_rate=0.1,
        api_key=os.getenv("SILICONFLOW_API_KEY"),
        base_url=os.getenv("SILICONFLOW_BASE_URL")
    ),

    "calc_agent_1": WorkAgent(
        agent_id="2",
        model_name=os.getenv("DeepSeek_V3.2"),
        tools=[ALL_TOOLS_MAP["code"]],    
        desc="A mathematics and logic expert. Uses Python to perform calculations.",
        cost_rate=0.5,
        api_key=os.getenv("SILICONFLOW_API_KEY"),
        base_url=os.getenv("SILICONFLOW_BASE_URL")
    ),

    "wiki_agent": WorkAgent(
        agent_id="3",
        model_name=os.getenv("DeepSeek_V3.2"),
        tools=[ALL_TOOLS_MAP["wiki"]],    
        desc="An encyclopedia researcher.",
        cost_rate=0.1,
        api_key=os.getenv("SILICONFLOW_API_KEY"),
        base_url=os.getenv("SILICONFLOW_BASE_URL")
    ),

    "arxiva_agent": WorkAgent(
        agent_id="4",
        model_name=os.getenv("DeepSeek_V3.2"),
        tools=[ALL_TOOLS_MAP["arxiv"]],   
        desc="An academic research assistant.",
        cost_rate=0.2,
        api_key=os.getenv("SILICONFLOW_API_KEY"),
        base_url=os.getenv("SILICONFLOW_BASE_URL")
    ),

    "python_agent": WorkAgent(
        agent_id="5",
        model_name=os.getenv("DeepSeek_V3.2"),
        tools=[ALL_TOOLS_MAP["code"]],    
        desc="A Python programmer for data processing.",
        cost_rate=0.3,
        api_key=os.getenv("SILICONFLOW_API_KEY"),
        base_url=os.getenv("SILICONFLOW_BASE_URL")
    )
}