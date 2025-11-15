import torch, torchvision
import ultralytics
import cv2
print("torch:", torch.__version__, "cuda:", torch.cuda.is_available(), "mps:", getattr(torch.backends, 'mps', None) is not None)
print("ultralytics:", ultralytics.__version__)
print("cv2:", cv2.__version__)