import cv2
from rfdetr import RFDETRNano

def load(weights=None):
    # No weights = demo mode with the COCO pretrained model
    return RFDETRNano(pretrain_weights=str(weights)) if weights else RFDETRNano()

def detect(model, bgr, threshold):
    det = model.predict(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), threshold=threshold)
    names = det.data.get("class_name")
    if names is None:
        names = [str(c) for c in det.class_id]
    return det, [str(n) for n in names]
