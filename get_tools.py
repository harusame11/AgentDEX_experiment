import os
import json 

tools = []
# 读取文件
with open("gaia_level_2.json", "r", encoding="utf-8") as f:
    # 修改点1：读取文件对象用 json.load()，而不是 loads()
    data = json.load(f)

for example in data:
    meta = example.get("Annotator Metadata")
    
    # 修改点2：如果是字符串，先转成字典（防止 "string indices" 报错）
    if isinstance(meta, str):
        try:
            meta = json.loads(meta)
        except:
            continue # 如果解析失败跳过
            
    # 确保 meta 是字典且包含 Tools 字段
    if isinstance(meta, dict) and "Tools" in meta:
        tool = meta["Tools"]
        id = example['task_id']
        Task_entry = {
            "task_id":id,
            "tools":tool
        }
       
        tools.append(Task_entry)

# 写入结果
with open("tools_use.json", "w", encoding="utf-8") as f:
    json.dump(tools, f, ensure_ascii=False, indent=4)

print(f"提取完成，共提取 {len(tools)} 条 Tools 数据。")