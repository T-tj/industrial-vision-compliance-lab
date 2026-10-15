import cv2

#注意路径：从根目录执行，指向sandbox/data/workers.jpg
img = cv2.imread('sandbox/data/workers.jpg')
if img is None:
    print("读取失败,请确认图片路径正确")
    exit()
print("彩色图形状：",img.shape)

#转为灰度图
gray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
print("灰度图形状：",gray.shape)

#图片缩放
resized = cv2.resize(gray,(337,227))
print("缩放后形状：",resized.shape)

#保存缩放结果至output
cv2.imwrite("sandbox/output/gray_output.jpg",gray)
cv2.imwrite("sandbox/output/resized_output.jpg",resized)
print("已保存gray_output.jpg和resized_output.jpg")