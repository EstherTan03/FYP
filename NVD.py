import subprocess
import threading
import time
from dataclasses import dataclass
from enum import Enum
from PyQt6.QtCore import QObject, pyqtSignal


class Event(Enum):
    # Outgoing Events:
    update_metrics = 100


@dataclass
class Payload:
    event: Event
    features: dict


class NVD(QObject):
    receivedSignal = pyqtSignal(Payload)

    def __init__(self, callback=None):
        super().__init__()
        self.callback = callback
        self.receivedSignal.connect(self.__callback)
        threading.Thread(target=self.__get_GPU_info, daemon=True).start()

    def __callback(self, arg: Payload):
        if self.callback is not None:
            self.callback(arg)

    def __get_GPU_info(self):
        # Launch dmon in CSV-like mode (-d 1 for 1-second updates)
        proc = subprocess.Popen(
            ['nvidia-smi', 'dmon', '-s', 'u', '-d', '1'],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1  # line-buffered
        )
        for line in proc.stdout:
            fields = line.split()
            # sm
            if fields[1].isdigit() and fields[2].isdigit():
                # print(f"sm: {fields[1]}%, mem: {fields[2]}%")
                param = {'sm': fields[1], 'mem': fields[2]}
                self.receivedSignal.emit(Payload(event=Event.update_metrics, features=param))


if __name__ == '__main__':
    nvd = NVD()
    while True:
        time.sleep(1)
