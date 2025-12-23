import json
import re
import os
from typing import TypedDict, List, Dict
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from dotenv import load_dotenv

load_dotenv()

# 从另外两个文件导入
from work_agent import DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL
from agent_pool import AGENT_REGISTRY

# --- 状态定义 ---
class PlanStep(TypedDict):
    step_id: int
    agent_id: str
    instruction: str
    dependency: List[int]

class CoAgentState(TypedDict):
    user_task: str
    plan: List[PlanStep]
    step_results: Dict[int, str]
    final_answer: str
    total_cost: float
    execution_log: List[str]

# --- 节点 1: Planner ---
def planner_node(state: CoAgentState):
    print("\n--- [1. Planning Phase] ---")
    task = state["user_task"]
    
    agent_descriptions = ""
    for key, agent in AGENT_REGISTRY.items():
        agent_descriptions += f"- Agent ID: {key}\n  Description: {agent.desc}\n  Cost: ${agent.cost_rate}/1M tokens\n\n"

    planner_llm = ChatOpenAI(
        model=os.getenv("DeepSeek_V3.2"), 
        api_key=os.getenv("SILICONFLOW_API_KEY"), 
        base_url=os.getenv("SILICONFLOW_BASE_URL"),
        temperature=0.1
    )

    system_prompt = f"""
    You are a Co-Agent Orchestrator. Your goal is to break down the user task into a logical sequence of sub-tasks.
    
    **Available Work-Agents:**
    {agent_descriptions}
    
    **Requirements:**
    1. Select the most suitable 'Agent ID' from the list above for each step.
    2. If a step depends on previous results, mention `{{step_N_result}}` in the instruction.
    3. Return ONLY a JSON object with a "steps" key.
    **JSON Format:**
    {{
        "steps": [
            {{
                "step_id": 1,
                "agent_id": "search_agent_1",
                "instruction": "Search for...",
                "dependency": []
            }},
            {{
                "step_id": 2,
                "agent_id": "calc_agent_1",
                "instruction": "Calculate... based on {{step_1_result}}",
                "dependency": [1]
            }}
        ]
    }}
    """

    messages = [SystemMessage(content=system_prompt), HumanMessage(content=task)]
    response = planner_llm.invoke(messages)
    # 清洗markdown标记
    content = response.content.replace("```json", "").replace("```", "").strip()
    
    try:
        plan_data = json.loads(content)
        print(f"Plan Generated: {json.dumps(plan_data, indent=2, ensure_ascii=False)}")
        return {"plan": plan_data["steps"]}
    except Exception as e:
        print(f"Planning Error: {e}")
        return {"plan": []}

# --- 节点 2: Executor ---
def executor_node(state: CoAgentState):
    execution_logs = []
    print("\n--- [2. Execution Phase] ---")
    plan = state["plan"]
    results = {}
    total_cost = 0.0
    
    for step in plan:
        step_id = step["step_id"]
        agent_id = str(step["agent_id"]) # 确保是字符串
        raw_instruction = step["instruction"]
        
        # 依赖注入
        instruction = raw_instruction
        if execution_logs:
            context_block = "\n\n=== PREVIOUS CONTEXT ===\n" + "\n".join(execution_logs) + "\n========================\n"
            # 重新组合指令：原始指令 + 历史数据背景
            instruction = (
                f"{raw_instruction}\n\n"
                f"--- PREVIOUS STEP RESULTS (Use these values if needed) ---\n"
                f"{context_block}\n"
                f"--------------------------------------------------------"
            )
        matches = re.findall(r"\{step_(\d+)_result\}", raw_instruction)
        for dep_id in matches:
            dep_id = int(dep_id)
            if dep_id in results:
                instruction = instruction.replace(f"{{step_{dep_id}_result}}", str(results[dep_id]))
        
        print(f"\n>> Executing Step {step_id} using [{agent_id}]")
        
        # 查找 Agent (处理可能的 key 不匹配问题)
        # 你的注册表 key 是 "search_agent_1", 但 LLM 可能只输出 "1"
        # 这里做一个简单的映射尝试
        worker = AGENT_REGISTRY.get(agent_id)
        if not worker:
            # 尝试通过 agent_id 属性查找
            for k, v in AGENT_REGISTRY.items():
                if v.agent_id == agent_id:
                    worker = v
                    break
        
        if not worker:
            print(f"   Error: Agent {agent_id} not found.")
            results[step_id] = "Error: Agent not found"
            continue

        # 执行
        output, cost = worker.execute(instruction)
        print(f"执行结果是：{output}\n花费{cost}")
        log_entry = f"[Step {step_id} Result]: {output}"
        execution_logs.append(log_entry)
        
        # 结算
        is_success = True if "Execution Failed" not in output else False
        worker.update_metrics(is_success, cost)
        
        results[step_id] = output
        total_cost += cost
        print(f"   Output: {output[:100]}...")

    final_ans = results[plan[-1]["step_id"]] if plan else "No plan executed."
    return {
        "step_results": results, 
        "execution_log": execution_logs,
        "final_answer": final_ans, 
        "total_cost": total_cost
    }

# --- 构建图 ---
def build_graph():
    workflow = StateGraph(CoAgentState)
    workflow.add_node("planner", planner_node)
    workflow.add_node("executor", executor_node)
    workflow.set_entry_point("planner")
    workflow.add_edge("planner", "executor")
    workflow.add_edge("executor", END)
    return workflow.compile()

if __name__ == "__main__":
    os.makedirs("ledger", exist_ok=True)
    app = build_graph()
    
    # 测试任务
    test_task = "How many studio albums were published by Mercedes Sosa between 2000 and 2009 (included)? You can use the latest 2022 version of english wikipedia."
    print(f"User Task: {test_task}")
    
    final_state = app.invoke({
        "user_task": test_task,
        "plan": [],
        "step_results": {},
        "execution_log": [],
        "final_answer": "",
        "total_cost": 0.0
    })
    
    print("\n" + "="*30)
    print(f"🏆 Final Answer: {final_state['final_answer']}")
    print("="*30)