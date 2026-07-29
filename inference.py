from PIL import Image

import torch
import torchvision
from config import Configuration as cfg
from dtc.face_detect import FaceDetector
import cv2


weights = cfg.weights

transform = weights.transforms()

model = torch.load('train/mask_efficientnet_v2.pth', weights_only=False)


if __name__ == '__main__':
    FLAG = ''
    detector = FaceDetector()
    while True:
        res, frame = detector.detect(FLAG)
        if res is None:
            break
        if res is 0:
            print('No face detected')
        else:
            # print(res.shape)
            img = Image.fromarray(res)
            img = transform(img).unsqueeze(0).to(cfg.device)
            with torch.no_grad():
                output = model(img)
                pred_res = torch.argmax(output, 1)
                # change label dict k,v order
                label_dict = {v: k for k, v in cfg.label_dict.items()}
                pred_target = label_dict[pred_res.item()]

                FLAG = pred_target








