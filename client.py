import socket
import time
import cv2
import numpy as np
import struct
import pyttsx3
import threading  
from queue import Queue, Empty    

server_ip = "192.168.1.100"
# server_ip = "localhost"
speech_queue = Queue(maxsize=5)
stop_event = threading.Event()

while True:
    try:
        client_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        client_socket.connect((server_ip, 5001))
        print("Connected to server.")
        break
    except ConnectionRefusedError:
        print("Error: Could not connect to server. Retrying in 5 seconds...")
        time.sleep(5)

cv2.namedWindow("Stream", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Stream", 800, 600)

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


def recv_all(sock, length):
    """Чтение ровно length байт"""
    data = b''
    while len(data) < length:
        packet = sock.recv(length - len(data))
        if not packet:
            raise ConnectionError("Connection closed")
        data += packet
    return data


voice_thread = threading.Thread(target=voice_output, args=(speech_queue,stop_event), daemon=True)
voice_thread.start()    

while True:
    try:
        # читаем тип сообщения (3 байта)
        msg_type = recv_all(client_socket, 3)

        # читаем длину (4 байта big-endian)
        size_data = recv_all(client_socket, 4)
        size = struct.unpack(">I", size_data)[0]

        # читаем payload
        payload = recv_all(client_socket, size)

        if msg_type == b'IMG':
            frame = np.frombuffer(payload, dtype=np.uint8)
            img = cv2.imdecode(frame, cv2.IMREAD_COLOR)
            cv2.imshow("Stream", img)

        elif msg_type == b'TXT':
            text = payload.decode("utf-8")
            
            if speech_queue.full():
                try:
                    speech_queue.get_nowait()
                except Empty:
                    pass
            speech_queue.put(text)
            
            print(f"[TXT] {text}")

        if cv2.waitKey(1) == 27:  # ESC для выхода
            break

    except ConnectionError:
        print("Server disconnected.")
        stop_event.set()
        break

client_socket.close()
cv2.destroyAllWindows()