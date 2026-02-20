import numpy as np
import cv2
import tensorflow as tf

# Load TFLite model
model_path = "tflite_learn_908124_3.tflite"
interpreter = tf.lite.Interpreter(model_path=model_path)
interpreter.allocate_tensors()

# Get input & output details
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

print("Model loaded successfully")
print("Input type:", input_details[0]['dtype'])

# Load image
image_path = "test.jpg"   # Change this if needed
img = cv2.imread(image_path)

if img is None:
    print("Error: Image not found. Check file path.")
    exit()

img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# Resize to model input size
height = input_details[0]['shape'][1]
width = input_details[0]['shape'][2]
img = cv2.resize(img, (width, height))

# Expand dimensions
input_data = np.expand_dims(img, axis=0)

# Handle INT8 quantized model
if input_details[0]['dtype'] == np.int8:
    scale, zero_point = input_details[0]['quantization']
    input_data = input_data.astype(np.float32)
    input_data = input_data / 255.0
    input_data = input_data / scale + zero_point
    input_data = input_data.astype(np.int8)

elif input_details[0]['dtype'] == np.uint8:
    input_data = input_data.astype(np.uint8)

else:
    input_data = input_data.astype(np.float32) / 255.0

# Set tensor and run inference
interpreter.set_tensor(input_details[0]['index'], input_data)
interpreter.invoke()

# Get output
output_data = interpreter.get_tensor(output_details[0]['index'])

print("Raw Output:", output_data)
print("Predicted class index:", np.argmax(output_data))
