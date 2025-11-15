from ultralytics import YOLO
import cv2

#Load YOLOv8 model
model = YOLO("yolov8n.pt")

#Start webcam (0 = default camera)
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print(" Could not open webcam")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        print(" Could not read frame")
        break

    results = model.predict(source=frame, verbose=False)
    # Get annotated frame (with boxes and labels)
    annotated_frame = results[0].plot()
    cv2.imshow("YOLOv8 Live", annotated_frame)

    # Exit when 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()