from ultralytics import YOLO

def main():
    # 加载刚下载的 PPE 专用模型
    model_path = 'ppe.pt'
    print(f"正在加载模型：{model_path}")
    model = YOLO(model_path) 

    # 1.打印模型认识的所有类别（确认是否有 helmet/no-helmet 等）
    # 不同的数据集命名不同，有的叫 helmet，有的叫 hardhat
    print(f"当前模型支持的类别字典：{model.names}")

    img_path = 'sandbox/data/unsafe_workers.jpg'
    out_path = 'sandbox/output/ppe_result.jpg'

    print("正在进行推理检测...")
    results = model(img_path,conf = 0.35,imgsz = 920)
    result = results[0]

    # 2.提取检测结果，统计有没有违规
    # 统计违规逻辑
    person_count= 0
    hardhat_count= 0
    violation_count = 0

    for box in result.boxes:
        class_id = int (box.cls[0])
        class_name = result.names[class_id]
        conf = float(box.conf[0])

        print(f"检测到：{class_name},置信度：{conf:.2f}")

        # 统计人数和安全帽数（注意：如果你用的 PPE 模型，类别名可能是 helmet / hardhat / hat)
        if class_name == 'Person':
            person_count += 1
        elif class_name == 'Hardhat':
            hardhat_count += 1
        elif class_name =='NO-Hardhat':
            violation_count +=1

    # 3.简单的违规判定逻辑
    print('-'*30)
    print(f"统计：共检测到 {person_count} 人，{hardhat_count} 个安全帽，{violation_count} 处未带帽违规")

    # if person_count > helmet_count:  (若安全帽在地上则会误判)
    if violation_count > 0 or person_count > hardhat_count :
        print("⚠️ 违规警告：存在未佩戴安全帽的人员！")
    else:
        print("✅ 合规：未发现违规佩戴情况。")

    # 保存结果
    result.save(filename = out_path)
    print(f"检测完成，结果已保存至：{out_path}")

if __name__ == "__main__":
    main()