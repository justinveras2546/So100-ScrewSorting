from ultralytics import YOLO
from pathlib import Path


model = YOLO('yolov8n-seg.pt')  # load a pretrained model
# Use the model
results = model('https://ultralytics.com/images/zidane.jpg')  # predict on an image
# Save the output image after segmentation
output_path = Path(__file__).resolve().parent / "output.jpg"

results[0].save(filename=str(output_path))

print("Saved to:", output_path)
print("File exists:", output_path.exists())