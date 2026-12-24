import sys
import cv2
import numpy as np
from app import predict_video
from pathlib import Path
import shutil
import gradio as gr

# We need a dummy video to test
test_vid = Path("test_video.mp4")

# Generate dummy video
print("Generating dummy video...")
out = cv2.VideoWriter(str(test_vid), cv2.VideoWriter_fourcc(*'mp4v'), 10, (640, 480))
for i in range(30):
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    # Draw a mock "face" using a circle to trigger Haar cascade
    # Haar cascade for frontal face detects light/dark regions, so we try to draw something resembling a face
    # or just use an image we know has a face.
    # Actually, Haar cascades are very picky. Let's load test.jpg and use it as frames.
    img = cv2.imread("test.jpg")
    if img is not None:
        img = cv2.resize(img, (640, 480))
        out.write(img)
    else:
        out.write(frame)
out.release()
print("Dummy video generated.")

class DummyProgress:
    def __call__(self, progress, desc=""):
        print(f"Progress: {progress*100:.1f}% - {desc}")

try:
    print("Testing predict_video with dummy video...")
    res = predict_video(str(test_vid), progress=DummyProgress())
    print("Verdict:", res[0])
    print("Confidence:", res[1])
    print("Gallery len:", len(res[2]))
    if len(res[2]) > 0:
        print("First gallery item type:", type(res[2][0][0]))
    print("Summary:", res[3])

except Exception as e:
    import traceback
    traceback.print_exc()
