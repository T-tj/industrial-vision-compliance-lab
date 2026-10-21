import os
os.environ['HF_ENDPOINT'] = "https://hf-mirror.com"
from huggingface_hub import hf_hub_download
import shutil

#从 Hugging Face 下载 best.pt
ckpt_path = hf_hub_download(
    repo_id = "Hansung-Cho/yolov8-ppe-detection",
    filename = "best.pt"
)

#复制到项目根目录，并命名为 ppe.pt（方便后续代码调用）
shutil.copy(ckpt_path,'ppe.pt')
print("模型已下载并保存为 ppe.pt")