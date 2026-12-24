from inference.pipeline import EnsembleInferencePipeline
from PIL import Image

pipeline = EnsembleInferencePipeline()

image = Image.open("test.jpg")

result = pipeline.predict(image)

# ✅ Print important info only
print("Prediction:", result["label"])
print("Probability:", result["probability"])
print("Per-model:", result["per_model_probabilities"])

# ✅ Save Grad-CAM output
cam_image = Image.fromarray(result["gradcam_visualization"])
cam_image.save("output.jpg")

print("Grad-CAM image saved as output.jpg")