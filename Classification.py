import math
import time
from dataclasses import dataclass
from enum import Enum
from PyQt6.QtCore import QObject, pyqtSignal
import queue
import threading
import torch
from torch.amp import autocast, GradScaler
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from FileChecker import FileChecker


# "Aethergus" project name

class Event(Enum):
    call_end_training = 100
    call_pause_resume = 101
    training_paused = 102
    training_resumed = 103
    training_results = 104
    inference_result = 105

    process_done = 900


class Feature(Enum):
    # Training graphs:
    train_loss = 100
    train_accuracy = 101
    valid_loss = 102
    valid_accuracy = 103
    running_epoch = 104
    epoch = 105

    # Inference results:
    filename = 110
    label = 111
    pred_class = 112
    pred_score = 113

    # Load/save model:
    path = 120

    # Exception
    exception = 900


class Model:
    names = ["mobileNetV3", "efficientNetV2"]

    @staticmethod
    def mobileNetV3():
        return Model.names[0]

    @staticmethod
    def efficientNetV2():
        return Model.names[1]


@dataclass
class Payload:
    event: Event
    features: dict


class MyDeepLearning(QObject):
    sendSignal: queue.Queue[Payload] = queue.Queue()
    receivedSignal = pyqtSignal(Payload)

    def __init__(self):
        super().__init__(None)

        # Callback and threading
        self.callback = None
        self.receivedSignal.connect(self.__callback)
        self.thread = threading.Thread()

        # How to not make too much none here ??? wrapper class ???
        self.model = None
        self.model_name = ""
        self.model_class = 0
        self.model_label = []

        self.channel_mode = ""
        self.crop_size = 0
        self.resize_size = 0

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")

        # For debug:
        self.profile1 = []
        self.profile2 = []
        self.profile3 = []
        self.profile4 = []
        self.profile5 = []
        self.profile6 = []
        self.profile7 = []

    def setCallback(self, callback):
        self.receivedSignal.disconnect(self.__callback)
        self.callback = callback
        self.receivedSignal.connect(self.__callback)

    def __callback(self, payload: Payload):
        if payload.event == Event.process_done:
            self.thread.join()
            print(f"alive: {self.thread.is_alive()}")
        if self.callback is not None:
            self.callback(payload)

    def createModel(self, path: str, model_name: str, init_epoch: int, lr: float):
        if not self.thread.is_alive():
            print("start training")
            parameters = {"path": path, "model_name": model_name, "epoch": init_epoch, "lr": lr}
            self.thread = threading.Thread(target=self.__createModel, kwargs=parameters, daemon=True)
            self.thread.start()
            return True  # Created successfully
        else:
            return False  # Instance is busy

    def inferenceFromFile(self, path: str):
        if not self.thread.is_alive():
            self.thread = threading.Thread(target=self.__inferenceFromFile, kwargs={"path": path}, daemon=True)
            self.thread.start()
            return True  # Created successfully
        else:
            return False  # Instance is busy

    def inferenceFromFile2(self, path: str):
        train_transform, valid_transform = self.__getTransform(self.channel_mode, self.crop_size, self.resize_size)
        inf_dataset = datasets.ImageFolder(path, transform=valid_transform)
        inf_loader = DataLoader(inf_dataset, batch_size=8, shuffle=False)

        # <- This is the exact order ImageFolder will load
        ordered_files = [p for (p, _cls) in inf_dataset.samples]

        pred_class = []
        pred_score = []

        self.model.eval()
        start_time = time.time()
        with torch.no_grad():
            for inputs, labels in inf_loader:
                inputs_gpu = inputs.to(self.device)
                with autocast("cuda", dtype=torch.float16):
                    outputs_gpu = self.model(inputs_gpu)

                scores_gpu = torch.softmax(outputs_gpu, dim=1)
                class_gpu = outputs_gpu.argmax(1)
                class_score_gpu = torch.gather(scores_gpu, dim=1, index=class_gpu.unsqueeze(1)).squeeze(1)

                torch.cuda.synchronize()
                print(f"logits: {outputs_gpu}")

                pred_score.extend(class_score_gpu.cpu().tolist())
                for i in class_gpu.cpu().tolist():
                    pred_class.append(self.model_label[i])

        end_time = time.time()
        print(f"Batch Inference time: {end_time - start_time}")

        # return the file order too
        return pred_score, pred_class, ordered_files

    def saveModel(self, path: str):
        if not self.thread.is_alive():
            self.thread = threading.Thread(target=self.__saveModel, kwargs={"path": path}, daemon=True)
            self.thread.start()
            return True
        else:
            return False

    # def loadModel(self, path: str):
    # if blocking:
    #     return self.__saveModel(path, blocking=blocking)
    # else:
    #     if not self.thread.is_alive():
    #         self.thread = threading.Thread(target=self.__saveModel, kwargs={"path": path}, daemon=True)
    #         self.thread.start()
    #         return True
    #     else:
    #         return False
    #     self.sendSignal.put(Payload(event=Event.load_model, features={Feature.path: path}))

    def pauseResume(self, new_epoch=0, new_lr=0):
        # check new_epoch and new_lr range?
        if self.thread.is_alive():
            self.sendSignal.put(Payload(event=Event.call_pause_resume, features={Feature.epoch: new_epoch}))
            return True
        else:
            return False

    def endTraining(self):
        if self.thread.is_alive():
            self.sendSignal.put(Payload(event=Event.call_end_training, features={}))
            return True
        else:
            return False

    @staticmethod
    def __getTransform(channel: str, crop_size: int, resize_size: int):
        if channel == 'L':
            print("mono")
            train_transform_mono = transforms.Compose([
                transforms.Resize((resize_size, resize_size)),
                transforms.RandomCrop(size=(crop_size, crop_size)),
                transforms.ToTensor(),
                transforms.Grayscale(num_output_channels=3),
                transforms.Normalize(mean=[0.500, 0.500, 0.500], std=[0.500, 0.500, 0.500])
            ])
            val_transform_mono = transforms.Compose([
                transforms.Resize((resize_size, resize_size)),
                transforms.CenterCrop(size=(crop_size, crop_size)),
                transforms.ToTensor(),
                transforms.Grayscale(num_output_channels=3),
                transforms.Normalize(mean=[0.500, 0.500, 0.500], std=[0.500, 0.500, 0.500])
            ])
            return train_transform_mono, val_transform_mono
        else:
            print("color")
            train_transform_color = transforms.Compose([
                transforms.Resize((resize_size, resize_size)),
                transforms.RandomCrop(size=(crop_size, crop_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
            val_transform_color = transforms.Compose([
                transforms.Resize((resize_size, resize_size)),
                transforms.CenterCrop(size=(crop_size, crop_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
            return train_transform_color, val_transform_color

    def __createModel(self, path: str, model_name: str, epoch: int, lr: float):
        try:
            # 1) check file structure and image format
            image_info = FileChecker.check(path)
            print(f"image_info: {image_info}")

            # 2) check model availability
            if model_name == Model.mobileNetV3():
                weights = models.MobileNet_V3_Large_Weights.IMAGENET1K_V2
                model = models.mobilenet_v3_large(weights=weights)
            elif model_name == Model.efficientNetV2():
                weights = models.EfficientNet_V2_S_Weights.IMAGENET1K_V1
                model = models.efficientnet_v2_s(weights=weights)
            else:
                raise ValueError(f"{model_name} is invalid.")

            # 3) assign class attribute
            self.model = model
            self.model_name = model_name
            self.channel_mode = image_info['Channel']
            self.crop_size = weights.transforms().crop_size[0]
            self.resize_size = weights.transforms().resize_size[0]

            print(f"crop_size: {self.crop_size}, resize_size: {self.resize_size}")
            # check for image width and height?

        except (RuntimeError, FileNotFoundError, ValueError) as e:
            # training ended with error
            self.receivedSignal.emit(Payload(event=Event.process_done, features={Feature.exception: e}))

        else:
            # 4) get transformation
            train_transform, valid_transform = self.__getTransform(self.channel_mode, self.crop_size, self.resize_size)

            # 5) setup loaders
            bsize = 16  # in the future, auto bsize
            train_dataset = datasets.ImageFolder(image_info['Train'], transform=train_transform)
            val_dataset = datasets.ImageFolder(image_info['Validate'], transform=valid_transform)
            train_loader = DataLoader(train_dataset, batch_size=bsize, shuffle=True, pin_memory=True)
            val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False)

            cancellation_token = False
            loader_q: queue.Queue[tuple] = queue.Queue()
            loader_thread = threading.Thread()

            def __loader():
                while not cancellation_token:
                    for inputs, labels in train_loader:
                        loader_q.put((inputs, labels))
                        loader_q.join()

            # 6) setup model
            self.model_class = len(train_dataset.classes)
            self.model_label = train_dataset.classes
            self.model.classifier[-1] = torch.nn.Linear(self.model.classifier[-1].in_features, self.model_class)
            self.model = self.model.to(self.device)

            # 7) setup criterion, optimizer and scaler
            loss_criterion = torch.nn.CrossEntropyLoss()
            optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
            scaler = GradScaler(device="cuda")
            print("Training component done setup.")

            current_epoch = 0
            block_training = False
            end_training = False
            iteration = math.ceil(len(train_dataset) / bsize)

            # 8) training loop
            while True:
                try:
                    payload = self.sendSignal.get(block=block_training)
                except queue.Empty:
                    if current_epoch < epoch:
                        if not loader_thread.is_alive():
                            # print("start loader")
                            loader_thread = threading.Thread(target=__loader, daemon=True)
                            loader_thread.start()

                        current_epoch += 1

                        if current_epoch == epoch:  # last epoch
                            cancellation_token = True

                        t0 = time.time()
                        train_loss, train_acc = self.__train(loader_q, loss_criterion, optimizer, scaler,
                                                             iteration)  # returns tensor
                        t1 = time.time()
                        val_loss, val_acc = self.__validate(val_loader, loss_criterion)  # returns tensor
                        t2 = time.time()
                        self.profile2.append(t1 - t0)
                        self.profile3.append(t2 - t1)
                        # scheduler.step()    # Modify lr on the fly

                        graph_item = {Feature.running_epoch: current_epoch,
                                      Feature.train_loss: train_loss / len(train_loader),
                                      Feature.train_accuracy: train_acc / len(train_loader),
                                      Feature.valid_loss: val_loss,
                                      Feature.valid_accuracy: val_acc}

                        self.receivedSignal.emit(Payload(event=Event.training_results, features=graph_item))
                    else:
                        loader_thread.join()
                        cancellation_token = False
                        block_training = True
                        print(f"training paused at {current_epoch}")
                        if end_training: break
                        self.receivedSignal.emit(Payload(event=Event.training_paused, features={}))
                else:
                    self.sendSignal.task_done()
                    match payload.event:
                        case Event.call_pause_resume:
                            if block_training:  # To resume
                                block_training = False
                                epoch = payload.features[Feature.epoch]
                                self.receivedSignal.emit(Payload(event=Event.training_resumed, features={}))
                                print(f"Resumed, epoch: {epoch}")
                            else:  # To pause
                                epoch = current_epoch + 1  # Force training to pause on the next epoch
                        case Event.call_end_training:
                            if block_training:
                                break
                            else:
                                epoch = current_epoch + 1  # Force training to pause on the next epoch
                                end_training = True
            # training ended with no error
            # after training, how to undock the GPU RAM usage?
            self.receivedSignal.emit(Payload(event=Event.process_done, features={}))

            # 9) performance analysis
            def avg(arg: list, start=1):
                if start != 0:
                    arg_m = arg[start:]
                    return (sum(arg_m) / len(arg_m)) * start
                else:
                    return sum(arg) / len(arg)

            print(f"profile2: {self.profile2}")
            print(f"profile2_avg: {avg(self.profile2)}")
            print(f"profile3: {self.profile3}")
            print(f"profile3_avg: {avg(self.profile3)}")

    def __saveModel(self, path: str):
        # 'optimizer_state_dict': self.optimizer.state_dict(),
        try:
            if self.model is None:
                raise ValueError("Model not initialized")
            else:
                path = path + ".pth"
                torch.save({'model_state_dict': self.model.state_dict(),
                            'model_name': self.model_name,
                            'model_class': self.model_class,
                            'channel_mode': self.channel_mode,
                            'crop_size': self.crop_size,
                            'resize_size': self.resize_size,
                            }, path)
        except Exception as e:
            self.receivedSignal.emit(Payload(event=Event.process_done, features={Feature.exception: e}))
        else:
            print("Model saved.")
            self.receivedSignal.emit(Payload(event=Event.process_done, features={Feature.path: path}))

    # def __loadModel(self, feature: dict):
    # try:
    #     if self.model is None:
    #         raise ValueError("Model not initialized")
    #     else:
    #         torch.save({'model_state_dict': self.model.state_dict(),
    #                     'model_name': self.model_name,
    #                     'model_class': self.model_class,
    #                     'channel_mode': self.channel_mode,
    #                     'crop_size': self.crop_size,
    #                     'resize_size': self.resize_size,
    #                     }, path)
    # except Exception as e:
    #     if blocking:
    #         raise e
    #     else:
    #         self.receivedSignal.emit(Payload(event=Event.save_model_done, features={Feature.exception: e}))
    #         return None
    # else:
    #     print("Model saved.")
    #     if blocking:
    #         return None
    #     else:
    #         self.receivedSignal.emit(Payload(event=Event.save_model_done, features={}))
    #         return None
    #     path = feature[Feature.path]
    #
    #     checkpoint = torch.load(path)
    #     num_class = checkpoint['num_class']
    #     model_name = checkpoint['model_name']
    #     print(f"Model loaded: {model_name}")
    #
    #     loaded_model = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.IMAGENET1K_V1)
    #     loaded_model.classifier[3] = torch.nn.Linear(self.model.classifier[3].in_features, num_class)
    #
    #     loaded_model.load_state_dict(checkpoint['model_state_dict'])
    #     # if self.device is none? init device
    #     loaded_model.to(self.device)

    def __inferenceFromFile(self, path):  # Run time inference
        # 1) check file structure and image format
        try:
            image_info = FileChecker.check(path)
            if self.model is None: raise ValueError("Model not initialized")
        except (RuntimeError, FileNotFoundError, ValueError) as e:
            # inference ended with error
            self.receivedSignal.emit(Payload(event=Event.process_done, features={Feature.exception: e}))
        else:
            # check image h,w,c is same with training?
            # 2) get transformation according to number of channel
            train_transform, valid_transform = self.__getTransform(self.channel_mode, self.crop_size, self.resize_size)
            inf_dataset = datasets.ImageFolder(image_info['Inference'], transform=valid_transform)
            inf_loader = DataLoader(inf_dataset, batch_size=8, shuffle=False)

            pred_class = []
            pred_score = []

            self.model.eval()
            start_time = time.time()
            with torch.no_grad():
                for inputs, labels in inf_loader:
                    inputs_gpu = inputs.to(self.device)

                    # Predict
                    with autocast("cuda", dtype=torch.float16):
                        outputs_gpu = self.model(inputs_gpu)

                    # Post process
                    scores_gpu = torch.softmax(outputs_gpu, dim=1)
                    class_gpu = outputs_gpu.argmax(1)
                    class_score_gpu = torch.gather(scores_gpu, dim=1, index=class_gpu.unsqueeze(1)).squeeze(1)

                    # Collect value to CPU
                    torch.cuda.synchronize()
                    print(f"logits: {outputs_gpu}")
                    for score in class_score_gpu.cpu().tolist():
                        pred_score.append(score)
                    for i in class_gpu.cpu().tolist():
                        pred_class.append(inf_dataset.classes[i])

            end_time = time.time()
            print(f"Batch Inference time: {end_time - start_time}")

            for i, (img_path, class_idx) in enumerate(inf_dataset.imgs):
                inference_result = {Feature.filename: img_path,
                                    Feature.label: inf_dataset.classes[class_idx],
                                    Feature.pred_class: pred_class[i],
                                    Feature.pred_score: pred_score[i]}
                self.receivedSignal.emit(Payload(event=Event.inference_result, features=inference_result))

            # inference ended without error
            self.receivedSignal.emit(Payload(event=Event.process_done, features={}))

    @staticmethod
    def __debugLoader(loader, epoch=50):
        load_time = []
        for index in range(epoch):
            ts = time.time()
            for inputs, labels in loader:
                # time.sleep(0.1)
                pass
            tf = time.time()
            load_time.append(tf - ts)
        print(f"Loading time: {load_time}")
        print(f"Average load time: {sum(load_time[2:]) / len(load_time[2:])}")

    @staticmethod
    def __getGPUtime():
        torch.cuda.synchronize()
        return time.time()

    def __train(self, loader_q, loss_criterion, optimizer, scaler, iteration):
        self.model.train()
        correct = torch.tensor(0, device=self.device)
        running_loss = torch.tensor(0.0, device=self.device)

        # t00 = self.__getGPUtime()
        # for inputs, labels in loader:
        for i in range(iteration):
            # t0 = self.__getGPUtime()
            inputs, labels = loader_q.get()
            loader_q.task_done()
            # t1 = self.__getGPUtime()
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)

            # t2 = self.__getGPUtime()
            with autocast("cuda", dtype=torch.float16):
                outputs = self.model(inputs)
            # t3 = self.__getGPUtime()

            loss = loss_criterion(outputs, labels)
            scaler.scale(loss).backward()

            # t4 = self.__getGPUtime()
            scaler.step(optimizer)
            # t5 = self.__getGPUtime()

            scaler.update()
            optimizer.zero_grad()

            running_loss += loss.detach() * inputs.size(0)
            with torch.no_grad():
                correct += (outputs.argmax(1) == labels).sum()
            # t6 = self.__getGPUtime()

            # self.profile2.append(t2 - t1)
            # self.profile3.append(t3 - t2)
            # self.profile4.append(t4 - t3)
            # self.profile5.append(t5 - t4)
            # self.profile6.append(t6 - t5)
            # self.profile7.append(t6 - t1)
            # This loop executes about 90ms/iteration
        # t01 = self.__getGPUtime()
        # self.profile1.append(t01 - t00)
        # loader: 0ms/iteration
        # total = 2 x (90 + 0)ms = 180ms/epoch
        return running_loss.item(), correct.item()

    def __validate(self, loader, loss_criterion):
        self.model.eval()
        correct = torch.tensor(0, device=self.device)
        running_loss = torch.tensor(0.0, device=self.device)
        with torch.no_grad():
            for inputs, labels in loader:
                inputs, labels = inputs.to(self.device), labels.to(self.device)

                # Predict
                with autocast("cuda", dtype=torch.float16):
                    outputs = self.model(inputs)
                loss = loss_criterion(outputs, labels)
                # score = torch.softmax(outputs, dim=1)

                # Statistic data accumulation
                running_loss += loss.detach() * inputs.size(0)
                correct += (outputs.argmax(1) == labels).sum()

        dataset_size = len(loader.dataset)
        return (running_loss.item() / dataset_size), (correct.item() / dataset_size)


if __name__ == '__main__':
    # def cb(arg: Payload):
    #     print(arg)
    myDL = MyDeepLearning()
    # myDL.createModel(r"E:\Flexible feeder\PythonProject\Dataset", "MobileNetV3",30)
    # myDL.pauseTraining()
    # myDL.resumeTraining()
    # myDL.stopTraining()
    # # print("queue inference")
    # # myDL.infer(r"E:\Flexible feeder\PythonProject\Dataset")
    # # print("queue save")
    # # myDL.saveModel("myModelCheckpoint.pth")
    # # print("queue load")
    # # myDL.loadModel("myModelCheckpoint.pth")
    # # print("queue inference")
    # # myDL.infer(r"E:\Flexible feeder\PythonProject\Dataset")
    # while True:
    #     time.sleep(1)
