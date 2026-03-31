import cv2
import pyttsx3
import threading  
import time 
import socket
import struct
from queue import Queue, Empty      

# Файли моделі
path_to_model = 'frozen_inference_graph.pb'
path_to_config = 'ssd_mobilenet_v3_large_coco_2020_01_14.pbtxt'

net = cv2.dnn_DetectionModel(path_to_model, path_to_config)
net.setInputSize(300, 300)
net.setInputScale(1.0 / 127.5)
net.setInputMean((127.5, 127.5, 127.5))
net.setInputSwapRB(True)

target_classes = {1: "Human", 17: "Cat", 77: "Phone", 84: "Book"}
#Можна додати  собак......

HOST = 'localhost'
PORT = 5001
# STREAM_URL = "http://192.168.1.101:81/stream"
STREAM_URL = 0
JPEG_QUALITY = 20
CONF_THRESHOLD = 0.5
PERSON_CLASS_ID = 1
TARGET_FPS = 30

last_speech_time = 0
speech_delay = 5  # Пауза між фразами (5 секунд)




cap = cv2.VideoCapture(STREAM_URL)


def voice_output(speech_queue, stop_event):
    engine = pyttsx3.init()
    engine.setProperty('rate', 160)
    engine.startLoop(False)  # не блокирует
    
    while not stop_event.is_set():
        try:
            text = speech_queue.get(timeout=1.0)
            if text:
                engine.say(text)
                engine.iterate()  # один шаг цикла
        except Empty:
            engine.iterate()  # продолжаем цикл даже без текста
            continue
    
    engine.stop()

    


def capture_frames(cap,frame_queue, stop_event):
    """Захват кадров с камеры с контролем FPS"""
    interval = 1.0 / TARGET_FPS

    while not stop_event.is_set():
        start = time.time()
        ret, frame = cap.read()

        if not ret:
            time.sleep(0.05)
            continue

        # frame = cv2.flip(frame, 0)
        # frame = cv2.resize(frame, (320, 240))

        # Drop-стратегия
        if frame_queue.full():
            try:
                frame_queue.get_nowait()
            except Empty:
                pass
        frame_queue.put(frame)

        # Контроль FPS — ждём остаток времени
        elapsed = time.time() - start
        if elapsed < interval:
            time.sleep(interval - elapsed)




def detect_proc(frame_queue, proc_queue, speech_queue, stop_event): 
    last_speech_time = 0
    speech_delay = 5  # Пауза між фразами (5 секунд)
    phrase = ""
    frame = None
    while not stop_event.is_set():
        try:
            frame = frame_queue.get(timeout=3.0)
        except Empty:
            continue

        # Детекция
        classes, confidences, boxes = net.detect(frame, confThreshold=0.5)
        found_now = []

        if len(classes) != 0:
            for classId, confidence, box in zip(classes.flatten(), confidences.flatten(), boxes):
                if classId in target_classes:
                    label = target_classes[classId]
                    found_now.append(label)

                    cv2.rectangle(frame, box, color=(0, 255, 0), thickness=2)
                    cv2.putText(frame, label, (box[0] + 10, box[1] + 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            current_time = time.time()
            if found_now and (current_time - last_speech_time > speech_delay):
                unique_items = list(set(found_now))
                phrase = "I see " + " and ".join(unique_items)

                print(f"Голосове сповіщення: {phrase}")
           
                if speech_queue.empty():
                    speech_queue.put(phrase)


                last_speech_time = current_time
            # Drop-стратегия
            if proc_queue.full():
                try:
                    proc_queue.get_nowait()
                except Empty:
                    pass
            proc_queue.put(frame)



def encode_frames(proc_queue, encoded_queue, stop_event):
    while not stop_event.is_set():
        try:
            frame = proc_queue.get(timeout=3.0)
        except Empty:
            continue

        _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        encoded = buffer.tobytes()

        if encoded_queue.full():
            try:
                encoded_queue.get_nowait()
            except Empty:
                pass
        encoded_queue.put(encoded)


def handle_client(conn, addr):
    print(f"[+] Client connected: {addr}")

    frame_queue = Queue(maxsize=3)
    proc_queue = Queue(maxsize=3)
    encoded_queue = Queue(maxsize=3)
    speech_queue = Queue(maxsize=3)
    
    stop_event = threading.Event()

    t1 = threading.Thread(target=capture_frames, args=(cap, frame_queue, stop_event), daemon=True)
    t2 = threading.Thread(target=detect_proc, args=(frame_queue, proc_queue, speech_queue, stop_event), daemon=True)
    t3 = threading.Thread(target=encode_frames, args=(proc_queue, encoded_queue, stop_event), daemon=True)
    t4 = threading.Thread(target=voice_output, args=(speech_queue,stop_event), daemon=True)
    t1.start()
    t2.start()
    t3.start()
    t4.start()
    
    try:
        while not stop_event.is_set():
            try:
                data = encoded_queue.get(timeout=2.0)
            except Empty:
                continue

            size = struct.pack(">I", len(data))
            try:
                conn.sendall(size + data)
            except (BrokenPipeError, ConnectionResetError, OSError):
                print(f"[-] Client disconnected: {addr}")
                break
    finally:
        stop_event.set()   # сигнал остановить потоки
        conn.close()
        cap.release()
        print(f"[*] Threads for {addr} stopped.")


def main():
    server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server_socket.bind((HOST, PORT))
    server_socket.listen(5)
    server_socket.settimeout(1.0)
    print(f"[*] Server listening on port {PORT}...")

    try:
        while True:
            try:
                conn, addr = server_socket.accept()
            except socket.timeout:
                continue

            threading.Thread(target=handle_client, args=(conn, addr), daemon=True).start()

    except KeyboardInterrupt:
        print("\n[*] Shutting down...")
    finally:
        server_socket.close()


if __name__ == "__main__":
    main()