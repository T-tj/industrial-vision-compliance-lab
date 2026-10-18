import cv2
cap = cv2.VideoCapture("sandbox/data/unsafe_behaviour.mp4")
if not cap.isOpened():
    print("无法打开视频")
    exit()

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
print(f"视频信息：{width}x{height},{fps}fps,共{total}帧")

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter("sandbox/output/output_gray.mp4",fourcc,fps,(width,height),isColor = False)

count = 0
while True:
    ret,frame = cap.read()
    if not ret:
        break
    count += 1

    gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray,(5,5),0)
    out.write(blurred)

cap.release()
out.release()
print(f"完成，共处理{count}帧,输出 output_gray.mp4")