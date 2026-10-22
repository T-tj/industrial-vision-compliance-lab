import cv2
import os
import time
from ultralytics import YOLO

def main():
    # 1.加载 PPE 专用模型
    model = YOLO('ppe.pt')

    # 动态提取类别ID
    # 无论大小写，还是其他，先提前找出ID
    person_id = -1
    no_hardhat_id = -1
    for idx,name in model.names.items():
        name_lower = name.lower() # 统一转小写方便匹配
        if name_lower == 'person' or name_lower == 'worker':
            person_id = idx
        elif 'no-hardhat' in name_lower or 'no_hardhat' in name_lower:
            no_hardhat_id = idx

    print(f"识别到类别映射 -> 人(ID):{person_id},未戴帽(ID):{no_hardhat_id}")
    
    input_video = 'sandbox/data/unsafe_behaviour.mp4'
    output_video = 'sandbox/output/compliance_result.mp4'
    CONF_THRESHOLD = 0.30
    INPUT_SIZE = 960

    # 2.建立专门存放违规截图的证据文件夹
    evidence_dir = 'sandbox/output/violations'
    os.makedirs(evidence_dir,exist_ok = True)

    # 新增：报告存储路径
    # 3.建立专门存放违规报告的文件夹
    report_dir = 'sandbox/output/reports'
    os.makedirs(report_dir,exist_ok = True)  # 确保文件夹存在
    report_path = os.path.join(report_dir,'compliance_report.md')

    # 新增：用于记录本次检测中所有违规事件的列表
    violation_events = []


    cap = cv2.VideoCapture(input_video)
    if not cap.isOpened():
        print("无法打开视频")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # 准备写出结果视频
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_video,fourcc,fps,(width,height),isColor =  True)

    print("开始进行视频合规检测...")
    count = 0
    last_capture_time = 0  # 记录上次截图的时间，防止1秒内截几百张图

    # 新增变量定义
    start_time_str = time.strftime("%Y-%m-%d %H:%M:%S")

    while True:
        ret,frame = cap.read()
        if not ret:
            break
        count += 1

        # 使用之前调好的 960 尺寸进行推理
        results = model(frame,imgsz = INPUT_SIZE,conf = CONF_THRESHOLD,verbose = False)
        result = results[0]

        # 统计当前帧
        person_count= 0
        violation_count= 0

        for box in result.boxes:
            class_id = int(box.cls[0])
            class_name = result.names[class_id]
            if class_name == person_id:
                person_count += 1
            elif class_name == no_hardhat_id:
                violation_count += 1

        # 获取画好框的图像
        annotated_frame = result.plot()


        # 核心逻辑：触发截图
        current_time = time.time()
        # 如果发现了违规，且距离上次截图超过2秒（降频昉冗余）
        if violation_count > 0 and (current_time - last_capture_time > 2.0):
            # 生成带时间戳的文件名，例如：violation_20231024_153012.jpg
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            img_name = f'violation_{timestamp}.jpg'
            img_path = os.path.join(evidence_dir,img_name)

            cv2.imwrite(img_path,annotated_frame)
            print(f"⚠️ 发现违规！已自动保存证据：{img_name}")

            # 新增：把违规信息存入列表
            violation_events.append({
                "frame":count,
                "time":timestamp,
                "type":"未佩戴安全帽",
                "image_path":img_name
            })

            last_capture_time = current_time  # 更新截图时间

        # 写入处理后的视频
        out.write(annotated_frame)
        if count % 30 == 0:
            print(f"处理进度：{count}/{total}")

    cap.release()
    out.release()
    print("检测完成！视频已保存，违规截图已存入 output/violations 目录。")

    # 新增：循环结束后，生成合规报告
    generate_report(report_path,start_time_str,total,violation_events)
    print("撰写完成！合规检测报告已保存。")

def generate_report(report_path,start_time,total_frames,events):
    """生成 Markdown 格式的合规检测报告"""
    print("正在生成合规报告...")
    with open(report_path,'w',encoding = 'utf-8') as f:
        f.write("# 🏭 工业视觉合规检测报告\n\n")
        f.write(f"**检测时间**: {start_time}\n")
        f.write(f"**视频总帧数**: {total_frames} 帧\n")
        f.write(f"**违规总次数**: {len(events)} 次\n\n")

        f.write("## 🚨 违规事件明细\n\n")
        if not events:
            f.write("✅ 本次检测未发现违规行为，工程作业完全合规。\n")
        else:
            f.write("| 序号 | 发生时间 | 违规类型 | 证据截图 |\n")
            f.write("| :--- | :---| :--- | :--- |\n")
            for idx,event in enumerate(events,start = 1):
                # 把类似 20261022_215706 的格式解析为 2026-10-22 21:57:06
                # 因为 event['time'] 格式是 %Y%m%d_%H%M%S
                time_str = event['time']
                formatted_time = f"{time_str[0:4]}-{time_str[4:6]}-{time_str[6:8]} {time_str[9:11]}:{time_str[11:13]}:{time_str[13:15]}"
                # 将图片路径写成 Markdown 的图片语法
                img_md = f"![截图](violations/{event['image_path']})"
                f.write(f"| {idx} | {formatted_time} | {event['type']} | [点击查看]({img_md}) |\n")

        f.write("\n---\n*报告由 鸢准工业视觉合规检测系统 自动生成*")
   

if __name__ == "__main__":
    main()
