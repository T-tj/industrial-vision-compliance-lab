from ultralytics import YOLO

def main():
    print("正在加载 YOLOv8 模型...")
    #加载官方最轻量的而模型 yolov8n ,首次运行会自动下载（约6MB) ，往后只需加载
    model = YOLO('yolov8n.pt')

    #图片路径
    img_path = 'sandbox/data/workers.jpg'
    out_path = 'sandbox/output/yolo_result.jpg'

    print("正在进行推理检测...")
    #进行推理，conf = 0.25 表示置信度大于25%才画框
    results = model(img_path,conf = 0.25)

    #提取结果
    result = results[0]

    #遍历检测到的所有目标
    for box in result.boxes:
        #获取类别 ID 和对应的名字（比如 person）
        class_id = int(box.cls[0])
        class_name = result.names[class_id]
        #获取位置信息
        conf = float(box.conf[0])

        print(f"检测到：{class_name}，置信度：{conf:.2f}")

    #保存带有边界框的图片
    result.save(filename = out_path)
    print(f"检测完成，结果已保存至：{out_path}")

if __name__ == "__main__":
    main()


