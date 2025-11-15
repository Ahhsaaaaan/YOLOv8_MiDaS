from ultralytics import YOLO
import cv2

model = YOLO("yolov8n.pt")
results = model.predict(source="bus.jpg", show=True)

result = results[0]
box = result.boxes.xyxy
confidence = result.boxes.conf
class_id = result.boxes.cls
names = model.names

for box , conf , cls in zip(box, confidence, class_id):
    label = names[int(cls)] 
    print(f"{label}: {conf:.2f} |  {box.tolist()} ")

frame = results[0].plot()
cv2.imshow("result", frame)
cv2.waitKey(0)
cv2.destroyAllWindows()






