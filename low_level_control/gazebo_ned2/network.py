import socket
import json

class UDPReceiver:
    def __init__(self, port):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("0.0.0.0", port))
        self.sock.setblocking(False)

    def latest(self):
        data = None
        while True:
            try:
                raw, _ = self.sock.recvfrom(4096)
                data = raw
            except (BlockingIOError, OSError):
                break
        if data is None:
            return None
        try:
            return json.loads(data.decode())
        except (json.JSONDecodeError, UnicodeDecodeError):
            return None