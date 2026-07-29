import cv2
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
proto = BASE_DIR / "weights_ssd" / "deploy.prototxt"
model = BASE_DIR / "weights_ssd" / "res10_300x300_ssd_iter_140000.caffemodel"


class FaceDetector:
    def __init__(self):

        self.model = cv2.dnn.readNetFromCaffe(
            str(proto),
            str(model),
        )

        self.cap = cv2.VideoCapture(0)
        # 设置摄像头分辨率
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        # 设置显示窗口大小
        cv2.namedWindow("Mask Detection", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Mask Detection", 800, 600)


    def detect(self, flag):
        face_img = 0
        ret, frame = self.cap.read()

        if not ret:
            return None

        height, width = frame.shape[:2]

        blob = cv2.dnn.blobFromImage(
            frame,
            scalefactor=1.0,
            size=(300, 300),
            mean=(104.0, 177.0, 123.0)
        )

        self.model.setInput(blob)
        detections = self.model.forward()

        for i in range(0, detections.shape[2]):
            confidences = detections[0, 0, :, 2]
            idx = np.argmax(confidences)
            max_confidence = confidences[idx]
            if max_confidence > 0.25:
                box = detections[0, 0, idx, 3:7] * np.array([width, height, width, height])
                x1, y1, x2, y2 = box.astype("int")
                cv2.rectangle(frame, (x1 - 40, y1 - 50), (x2 + 40, y2 + 130), (0, 255, 0), 3)
                cv2.putText(frame,
                            f"confidence: {max_confidence:.2f}",
                            (x1, y1 - 60),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (0, 255, 0),
                            2)
                if flag == 'with_mask':
                    cv2.putText(frame,
                                f"prediction result: {flag}",
                                (40, 50),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                1.2,
                                (0, 255, 0),
                                4)
                else:
                    cv2.putText(frame,
                                f"prediction result: {flag}",
                                (40, 50),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                1.2,
                                (0, 0, 255),
                                4)
                print(f"face position: (x1: {x1}, y1: {y1}, x2: {x2}, y2: {y2})")
                x1 -= 40
                y1 -= 50

                x2 += 40
                y2 += 130

                x1 = max(0, x1 - 40)
                y1 = max(0, y1 - 50)

                x2 = min(width, x2 + 40)
                y2 = min(height, y2 + 130)
                if x2 <= x1 or y2 <= y1:
                    return None
                face_img = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
            else:
                print('no face detected')

        cv2.imshow("Mask Detection", frame)

        if cv2.waitKey(1) == 27:  # ESC退出
            return None

        return face_img, frame

    def __del__(self):
        self.cap.release()
        cv2.destroyAllWindows()



if __name__ == '__main__':
    detector = FaceDetector()
    while True:
        res = detector.detect()
        if res is None:
            break
        if res is 0:
            print('--')
        else:
            print(res.shape)






