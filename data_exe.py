import os
import json
from datasets import load_dataset
from huggingface_hub import snapshot_download

HF_TOKEN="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"

filtered_data = []
dataset = load_dataset(
        "gaia-benchmark/GAIA", 
        "2023_level1", 
        split="validation", 
        token=HF_TOKEN,
        trust_remote_code=True
    )
for example in dataset:
    file_path = example["file_path"]
    if file_path == "":
        #将file_path为空的条目写入gaia_level_2.json文件
        filtered_data.append(dict(example))

out_put_file = "gaia_level_2.json"
with open(out_put_file, "w", encoding="utf-8") as f:
    json.dump(filtered_data, f, ensure_ascii=False, indent=4)
        
