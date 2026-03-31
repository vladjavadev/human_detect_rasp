import socket
import time
import cv2
import numpy as np


server_ip = "192.168.1.100"
# server_ip = "localhost"
while True:
    try:
        client_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        client_socket.connect((server_ip, 5001))  # Replace with your Raspberry Pi's IP address
        print("Connected to server.")
        break
    except ConnectionRefusedError:
        print("Error: Could not connect to server. Retrying in 5 seconds...")
        time.sleep(5)


data = b""
payload_size = 4  # 4-byte length header

cv2.namedWindow("Stream", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Stream", 800, 600)  # задаём размер окна

while True:
    # Receive frame size
    while len(data) < payload_size:
        packet = client_socket.recv(4096)
        if not packet:
            break
        data += packet
    if not data:
        break
    frame_size = int.from_bytes(data[:payload_size], "big")
    data = data[payload_size:]

    # Receive frame data
    while len(data) < frame_size:
        data += client_socket.recv(4096)
    frame_data = data[:frame_size]
    data = data[frame_size:]

    # Decode JPEG to image
    frame = np.frombuffer(frame_data, dtype=np.uint8)
    img = cv2.imdecode(frame, cv2.IMREAD_COLOR)

    cv2.imshow("Stream", img)
    if cv2.waitKey(1) == 27:  # ESC to quit
        break

client_socket.close()
cv2.destroyAllWindows()