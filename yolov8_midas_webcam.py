from ultralytics import YOLO
import cv2
import torch
import numpy as np


# YOLO model
yolo = YOLO("yolov8n.pt")
# Midas model
model_type = "MiDaS_small"
midas = torch.hub.load("intel-isl/MiDaS", model_type)
# Midas transforms
midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
transform = midas_transforms.small_transform
# Device
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
midas.to(device)
midas.eval()

depth_mode = 0;
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print(" Could not open webcam")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        print(" Could not read frame")
        break
    
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    #yolo detection
    results = yolo.predict(source=frame, verbose=False)
    boxes = results[0].boxes.xyxy
    confidences = results[0].boxes.conf
    class_ids = results[0].boxes.cls
    names = yolo.names

    input_batch = transform(img).to(device)
    with torch.no_grad():
        prediction = midas(input_batch)

        prediction = torch.nn.functional.interpolate(
        prediction.unsqueeze(1),
        size=img.shape[:2],
        mode="bicubic",
        align_corners=False,
        ).squeeze()
    depth_map = prediction.cpu().numpy()


    #calculate median depth
    for box , conf , cls in zip(boxes, confidences, class_ids):
        x1, y1, x2, y2 = map(int, box.tolist())
        cropped_depth = depth_map[y1:y2, x1:x2]
        if cropped_depth.size == 0:
            continue
        median_depth = np.median(cropped_depth)
        label = names[int(cls)]
    

        # draw bounding box and depth on image
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        text = f"{label}: {conf:.2f} | D:{median_depth:.2f}"
        cv2.putText(frame, text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    cv2.imshow("result", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
    