from flask import Flask, render_template, Response, jsonify
import numpy as np
import cv2
import tensorflow as tf
import requests
import threading
import time

app = Flask(__name__)

ESP32_IP = "http://192.168.1.50"  # CHANGE THIS

# Load model
interpreter = tf.lite.Interpreter(model_path="tflite_learn_908124_3.tflite")
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

labels = ["Clean", "Dust"]

latest_prediction = "Waiting..."
cleaning_status = "OFF"


def predict_image(img):
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    height = input_details[0]['shape'][1]
    width = input_details[0]['shape'][2]
    img = cv2.resize(img, (width, height))

    input_data = np.expand_dims(img, axis=0)

    scale, zero_point = input_details[0]['quantization']
    input_data = input_data.astype(np.float32)
    input_data = input_data / 255.0
    input_data = input_data / scale + zero_point
    input_data = input_data.astype(np.int8)

    interpreter.set_tensor(input_details[0]['index'], input_data)
    interpreter.invoke()

    output = interpreter.get_tensor(output_details[0]['index'])[0]
    pred_index = np.argmax(output)

    return labels[pred_index]


def auto_predict_loop():
    global latest_prediction, cleaning_status

    while True:
        try:
            img_resp = requests.get(f"{ESP32_IP}/capture", timeout=5)
            img_arr = np.frombuffer(img_resp.content, np.uint8)
            img = cv2.imdecode(img_arr, cv2.IMREAD_COLOR)

            prediction = predict_image(img)
            latest_prediction = prediction

            if prediction == "Dust":
                cleaning_status = "ON"
                requests.get(f"{ESP32_IP}/clean?state=on")
            else:
                cleaning_status = "OFF"
                requests.get(f"{ESP32_IP}/clean?state=off")

        except:
            latest_prediction = "Connection Error"

        time.sleep(3)


@app.route('/')
def index():
    return render_template("dashboard.html")


@app.route('/video_feed')
def video_feed():
    return Response(requests.get(f"{ESP32_IP}:81/stream", stream=True).raw,
                    mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/status')
def status():
    return jsonify({
        "prediction": latest_prediction,
        "cleaning": cleaning_status
    })


if __name__ == "__main__":
    threading.Thread(target=auto_predict_loop, daemon=True).start()
    app.run(host="0.0.0.0", port=5000)
