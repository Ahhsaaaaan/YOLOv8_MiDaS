from ultralytics import YOLO
import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt

# YOLO model
yolo = YOLO("yolov8n.pt")
# MiDaS model
model_type = "MiDaS_small"
midas = torch.hub.load("intel-isl/MiDaS", model_type)
# MiDaS transforms
midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
transform = midas_transforms.small_transform
# Device
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
midas.to(device)
midas.eval()
# Read image
img1 = cv2.imread("bus.jpg")
img = cv2.cvtColor(img1, cv2.COLOR_BGR2RGB)
# YOLO detection
results = yolo.predict(source=img, verbose=False)
boxes = results[0].boxes.xyxy
confidences = results[0].boxes.conf
class_ids = results[0].boxes.cls
names = yolo.names
#MiDaS depth prediction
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


# calculate median depth
for box , conf , cls in zip(boxes, confidences, class_ids):
    x1, y1, x2, y2 = map(int, box.tolist())
    cropped_depth = depth_map[y1:y2, x1:x2]
    if cropped_depth.size == 0:
            continue
    median_depth = np.median(cropped_depth)

    label = names[int(cls)]
    print(f"{label}: conf ={conf:.2f} |  depth ={median_depth:.2f} ")

    # draw bounding box and depth on image
    cv2.rectangle(img1, (x1, y1), (x2, y2), (0, 255, 0), 2)
    text = f"{label}: {conf:.2f} | D:{median_depth:.2f}"
    cv2.putText(img1, text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)



# display result
cv2.imshow("result", img1)
cv2.waitKey(0)
cv2.destroyAllWindows()




#if you want a side by side comparison of the depth map and the yolov8 image

# Convert depth map to a color image 
#depth_normalized = cv2.normalize(depth_map, None, 0, 255, cv2.NORM_MINMAX)
#depth_normalized = depth_normalized.astype(np.uint8)
#depth_color = cv2.applyColorMap(depth_normalized, cv2.COLORMAP_PLASMA)
# Match both image sizes if needed
#depth_color = cv2.resize(depth_color, (img.shape[1], img.shape[0]))
# Combine YOLO detection + depth map side by side
#combined = np.hstack((img, depth_color))
# Display both together in one window
#cv2.imshow("YOLO + Depth Map", combined)
#cv2.waitKey(0)
#cv2.destroyAllWindows()



