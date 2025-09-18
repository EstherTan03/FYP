# This program was developed in python 3.12.5
# Observe any bug during runtime
import socket
import threading
import time
import gc
from PyQt6.QtCore import QObject, pyqtSignal


class MyServer(QObject):
    messageSignal = pyqtSignal(str)

    def __init__(self, addr: str, port: int, parent=None):
        super().__init__(parent)
        self.addr = addr
        self.port = port
        self.conn = None

        thread = threading.Thread(target=self.CreateServer, daemon=True)
        thread.start()

    def CreateServer(self):
        # Create a TCP/IP socket
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server_socket:
            server_socket.bind((self.addr, self.port))  # Bind to address and port
            server_socket.listen()  # Listen for incoming connections
            print(f"Server listening on {self.addr}:{self.port}")

            # conn = None
            STEP = 0

            while True:
                match STEP:
                    case 0:
                        # This is a blocking call, waiting for a connection
                        conn, addr = server_socket.accept()
                        self.conn = conn
                        print(f"Connected by {addr}")
                        STEP = 1
                    case 1:
                        with conn:
                            while True:
                                # This is a blocking call, waiting for data
                                data = conn.recv(1024)
                                print(data)
                                msg_in = data.decode()
                                self.messageSignal.emit(msg_in)
                                if not data:
                                    break
                                conn.sendall(data)  # Echo back the received data

                                # 🔹 If message is AB,1,47, reply with AB,1,45
                                if msg_in.startswith("AB,1,47"):
                                    parts = msg_in.split(",")
                                    if len(parts) >= 5:
                                        seq_plus = parts[3]  # SEQ+1
                                        seq = parts[4]  # SEQ
                                        a_values = parts[5:] if len(parts) > 5 else []

                                        reply = f"AB,1,45,{seq},{','.join(a_values)}\r\n"
                                        try:
                                            conn.sendall(reply.encode())
                                            print("Sent reply:", reply.strip())
                                        except Exception as e:
                                            print("Error sending reply:", e)
                            del conn
                            del addr
                            gc.collect()
                            STEP = 0

    def send_message(self, msg: str):
        """Send a message to the connected client"""
        if self.conn:
            try:
                self.conn.sendall(msg.encode())
                print(f"Sent: {msg.strip()}")
            except Exception as e:
                print("Error sending:", e)


if __name__ == "__main__":
    print(f"Executing: {__file__}")
    # 192.168.10.41
    # 192.168.2.193
    # 10.3.226.86
    myServer = MyServer('192.168.10.46', 1234)
    while True:
        time.sleep(1)
