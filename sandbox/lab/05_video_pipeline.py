import cv2
import os

def process_video (input_path,output_path):
    """读取视频，逐帧灰度化+滤波，输出处理后的视屏"""
    cap = cv2.VideoCapture(input_path)
    print(f"视频是否成功打开：{cap.isOpened()}")
    if not cap.isOpened():
        print(f"错误：无法打开 {input_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"视频信息：{width}x{height},{fps}fps,共{total}帧")

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out =  cv2.VideoWriter(output_path,fourcc,fps,(width,height),isColor = False)
    count = 0
    while True:
        ret,frame = cap.read()
        if not ret:
            break
        count+=1
        #处理逻辑：灰度化 + 高斯模糊
        gray= cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray,(5,5),0) 
        out.write(blurred)

        #每30帧打印一次进度
        if count % 30 == 0:
            print(f"处理进度：{count}/{total}")

    cap.release()
    out.release()
    print(f"完成！共处理{count}帧，输出文件：{output_path}")

if __name__ == "__main__":
    input_video = "sandbox/data/unsafe_behaviour.mp4"
    output_video = "sandbox/output/output_processed.mp4"

    if not os.path.exists(input_video):
        print(f"找不到视频文件：{input_video}")
    else:
        process_video(input_video,output_video)