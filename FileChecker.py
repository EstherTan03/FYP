import os
import time
from PIL import Image

class FileChecker:
    @staticmethod
    def check(path_in: str):
        try:
            path_list = FileChecker.rules_1(path_in)
            class_list = FileChecker.rules_2(path_list)
            channel, w_min, w_max, h_min, h_max = FileChecker.rules_3(path_list, class_list)
        except (RuntimeError, FileNotFoundError) as e: raise e
        else:
            path_list['Channel'] = channel
            path_list['W_Min'] = w_min
            path_list['W_Max'] = w_max
            path_list['H_Min'] = h_min
            path_list['H_Max'] = h_max
            return path_list

    # Rules 1: There must be folder named "Inference", "Train" and "Validate"
    @staticmethod
    def rules_1(path: str):
        names = {"Inference": "", "Train": "", "Validate": ""}
        for item in os.listdir(path):
            folder_path = os.path.join(path, item)
            if os.path.isdir(folder_path):
                if item in names:
                    names[item] = folder_path
        for key, value in names.items():
            if value == "":
                raise RuntimeError(f"Folder named '{key}' was not found in {path}")
        return names

    # Rules 2: The name and number of classes in "Inference", "Train" and "Validate" must be exact
    @staticmethod
    def rules_2(paths: dict):
        names = {"Inference": [], "Train": [], "Validate": []}
        for key, path in paths.items():
            for item in os.listdir(path):
                class_path = os.path.join(path, item)
                if os.path.isdir(class_path):
                    names[key].append(item)
        len_train = len(names['Train'])
        len_validate = len(names['Validate'])
        len_inference = len(names['Inference'])
        if len_train < 2:
            raise RuntimeError(f"At least 2 classes must be provided in {paths['Train']}")
        else:
            if len_inference != len_train:
                raise RuntimeError(f"{paths['Inference']} has {len_inference - len_train} additional classes")
            if len_validate != len_train:
                raise RuntimeError(f"{paths['Validate']} has {len_validate - len_train} additional classes")
        for class_name in names['Inference']:
            if not (class_name in names['Train']):
                raise RuntimeError(f"{paths['Inference']} has wrong class name: {class_name}")
        for class_name in names['Validate']:
            if not (class_name in names['Train']):
                raise RuntimeError(f"{paths['Validate']} has wrong class name: {class_name}")
        return names

    # Rules 3a: All image name must start with it's the class name
    # Rules 3b: All image must have the extension of the given type.
    # Rules 3c: All the image must have the given shape (channel, width, height)    Obsolete
    # Rules 3c: All the image must have the given channel
    @staticmethod
    def rules_3(paths: dict, classes: dict, extension='.bmp'):
        reference_image_mode = ''
        W = []
        H = []

        if extension not in ['.bmp', '.jpg', '.jpeg', '.png']:
            raise RuntimeError(f"Extension '{extension}' is not supported.")
        # if image_shape[0] <= 0 or image_shape[1] <= 0:
        #     raise RuntimeError(f"Image width and height must be positive.")

        for key, path in paths.items():
            class_name = classes[key]
            for index in range(len(class_name)):
                class_path = str(os.path.join(path, class_name[index]))
                for item in os.listdir(class_path):
                    if not item.endswith(extension):
                        raise RuntimeError(f"{item} in {class_path} does not end with {extension}")
                    try:
                        prefix = item[:item.index("_")]
                    except ValueError:
                        raise RuntimeError(f"{item} in {class_path} does not has '_' in it's name.")
                    else:
                        if prefix != class_name[index]:
                            raise RuntimeError(f"{item} in {class_path} does not start with {class_name[index]}")
                    image_path = os.path.join(class_path, item)
                    with Image.open(image_path) as img:
                        w, h = img.size
                        W.append(w)
                        H.append(h)
                        m = img.mode
                        if reference_image_mode == '':
                            if m not in ['RGB', 'L']:
                                raise RuntimeError(f"Image in {image_path} has unsupported mode: {m}.")
                            else: reference_image_mode = m
                        elif m != reference_image_mode:
                            raise RuntimeError(f"Image in {image_path} has inconsistent mode: {m} instead of {reference_image_mode}.")
        return reference_image_mode, min(W), max(W), min(H), max(H)

if __name__ == "__main__":
    time_start = time.time()
    item = FileChecker.check(r"E:\Flexible feeder\PythonProject\Dataset")
    if item: print(item)
    time_end = time.time()
    print(f"Time elapsed: {time_end - time_start}")