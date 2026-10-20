import cv2
from ultralytics import YOLO

def main():
    print("正在加载 YOLOv8 模型...")
    model = YOLO("yolov8n.pt")

    input_video = 'sandbox/data/unsafe_behaviour.mp4'
    output_video = 'sandbox/output/yolo_video_output.mp4'

    cap = cv2.VideoCapture(input_video)
    if not cap.isOpened():
        print(f"无法打开视频：{input_video}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    #准备写出视频（这次是彩色视频，isColor = True）
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_video,fourcc,fps,(width,height),isColor = True)

    print("开始逐帧推理，这可能需要一些时间...")
    count = 0
    while True:
        ret,frame = cap.read()
        if not ret:
            break
        count+=1

        #核心：用 YOLO 对当前这一帧进行推理
        # verbose = False 是为了防止终端被大量的推理日志刷频
        results = model(frame,verbose = False)
        result = results[0]

        #提取 YOLO 画好框的图像
        # result.plot() 会返回一个 Numpy 数组（BGR格式的图像）
        annotated_frame = result.plot()

        #将画好框的帧写入输出视频
        out.write(annotated_frame)

        if count%30 == 0:
            print(f"处理进度：{count}/{total}")
    cap.release()
    out.release()
    print(f"处理完成！共处理{count}帧。\n输出文件{output_video}")

if __name__ == "__main__":
    main()

