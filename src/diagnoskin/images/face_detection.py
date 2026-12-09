import cv2
import os
import matplotlib.pyplot as plt
import shutil
import json
import argparse
from pathlib import Path
import numpy as np

image_data_path = os.path.expanduser(
    "~/code/riquierh/diagnoskin/raw_data/image_data/dataset_skintype_vit_final")

dataset_type = ["train", "valid", "test"]

skin_type = ["combination", "dry", "normal", "oily"]

model_path = os.path.expanduser(
    "~/code/riquierh/diagnoskin/models/face_detection_yunet_2023mar.onnx")



def parse_args():
    parser = argparse.ArgumentParser(description="Process images or folders based on a specific job.")

    # 1. Job option (uses 'choices' if you want to restrict it to specific tasks)
    parser.add_argument(
        "-j", "--job",
        type=str,
        required=True,
        help="Name of the job to run (e.g., detect, crop, single_image , detect_and_crop , all_dataset)"
    )

    # 2. Image path (Path object makes file handling easier)
    parser.add_argument(
        "-i", "--image_path",
        type=str,
        default=None,
        help="Path to a single image file"
    )

    # 3. Folder path
    parser.add_argument(
        "-f", "--folder_path",
        type=str,
        default=None,
        help="Path to a directory of images"
    )

    # 4. Placeholder for your fourth option
    parser.add_argument(
        "-o", "--output_path",
        type=str,
        default=Path("./output"),
        help="Path to save the processed results"
    )

    return parser.parse_args()




def detect_face(im_path = None,im_bytes = None):
    if im_path is not None:
        image = cv2.imread(im_path)
    elif im_bytes is not None:
        # Convert raw bytes to a 1D uint8 NumPy array and decode into a BGR image
        np_arr = np.frombuffer(im_bytes, np.uint8)
        image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    else:
        print("No image path or image bytes provided")
        return None, None

    height, width, _ = image.shape

    # Initialize YuNet
    detector = cv2.FaceDetectorYN.create(
        model=model_path,
        config="",
        input_size=(width, height),
        # Minimum probability threshold <== we can adjust this threshold if needed
        score_threshold=0.5,
        nms_threshold=0.3,
        top_k=5000
    )

    # detect faces
    _, faces = detector.detect(image)

    return image, faces


def load_info_from_txt(txt) :
    list_raw_data = txt.readlines()
    dic_file_box = {}
    for one_line in list_raw_data :
        print(one_line)
        # oily_7803e20751c3a1302e55_jpg.rf.dcf1dc129268d14966a0bfc53b699426 - Copy.jpg
        if one_line.find(" - Copy.jpg") > 0 :
            list_tmp = one_line.replace(", ",",").replace("\n","").strip().split(" - Copy.jpg ")
            if len(list_tmp) == 1 :
                filename = list_tmp[0]
            else :
                filename = list_tmp[0] + " - Copy.jpg"
            if len(list_tmp) >= 2 :
                list_tmp = [filename] + list_tmp[1].split(" ")
            else :
                list_tmp = [filename]
        elif  one_line.find(" (1).jpg") > 0 :
            list_tmp = one_line.replace(", ",",").replace("\n","").strip().split(" (1).jpg ")
            filename = list_tmp[0] + " (1).jpg"
            if len(list_tmp) >= 2 :
                list_tmp = [filename] + list_tmp[1].split(" ")
            else :
                list_tmp = [filename]
        else :
            list_tmp = one_line.replace(", ",",").replace("\n","").strip().split(" ")
        print(list_tmp)
        filename = list_tmp[0]
        boxes = [json.loads(list_tmp[i]) for i in range(1, len(list_tmp), 2)]
        scores = [float(list_tmp[i]) for i in range(2, len(list_tmp), 2)]
        print(filename,boxes,scores)
        dic_file_box[filename] = (boxes,scores)
    return dic_file_box


def img_crop_with_bbox(image,bbox,score,extend_ratio = 0.2,score_threshold = 0.5) :
    if score[0] <= score_threshold :
        return image
    img_h, img_w = image.shape[:2]
    x, y, w, h = bbox[0]
    x1 = max(0, x)
    y1 = max(0, y - int(h * extend_ratio))
    x2 = min(img_w, x + w)
    y2 = min(img_h, y + h)

    cropped_face = image[y1:y2, x1:x2]

    if cropped_face.size < image.size * 0.02 :
        return image

    return cropped_face


def union_bboxes(bboxes):
    """Takes a list/array of detections (like YuNet output) and returns
    a single union bounding box as (x, y, w, h).
    """

    # Convert to numpy array and extract x, y, w, h columns
    boxes = np.array(bboxes)[:, :4]

    # Calculate top-left (x1, y1) and bottom-right (x2, y2) for all boxes
    x1 = np.min(boxes[:, 0])
    y1 = np.min(boxes[:, 1])
    x2 = np.max(boxes[:, 0] + boxes[:, 2])
    y2 = np.max(boxes[:, 1] + boxes[:, 3])

    # Convert back to (x, y, w, h) integers
    x = int(x1)
    y = int(y1)
    w = int(x2 - x1)
    h = int(y2 - y1)

    return [[x, y, w, h]]




def detect_and_crop_for_folders(folder_path, job="detect"):
    """2 different job :  detect / crop"""
    list_files = [file for file in os.listdir(
        folder_path) if file.endswith("jpg")]
    if job == "detect":
        destination_folder_path = folder_path.replace(
            "raw_data/image_data/dataset_skintype_vit_final", "processed_data/observations")
    elif job == "crop":
        destination_folder_path = folder_path.replace(
            "raw_data/image_data/dataset_skintype_vit_final", "processed_data/crop_data_set")
    else:
        print("unknown job,exit")
        exit(0)

    make_yourdir(destination_folder_path)

    if job == "detect":
        dest_one_detect_folder = os.path.join(
            destination_folder_path, "single_face")
        dest_multiple_detect_folder = os.path.join(
            destination_folder_path, "multiple_face")
        dest_zero_detect_folder = os.path.join(
            destination_folder_path, "no_face")

        make_yourdir(dest_one_detect_folder)
        make_yourdir(dest_multiple_detect_folder)
        make_yourdir(dest_zero_detect_folder)

    single_face_txt_path = os.path.join(
        destination_folder_path, "single_face.txt")
    multi_face_txt_path = os.path.join(
        destination_folder_path, "multi_face.txt")
    zero_face_txt_path = os.path.join(destination_folder_path, "no_face.txt")

    if job == "crop":
        if not os.path.exists(single_face_txt_path) and os.path.exists(multi_face_txt_path) and os.path.exists(zero_face_txt_path):
            print("please first run the job detect before runing the job crop")

    if job == "detect" :
        txt1 = open(single_face_txt_path, "w")
        txt2 = open(multi_face_txt_path, "w")
        txt3 = open(zero_face_txt_path, "w")
    else :
        txt1 = open(single_face_txt_path.replace("crop_data_set","observations"), "r")
        txt2 = open(multi_face_txt_path.replace("crop_data_set","observations"), "r")
        txt3 = open(zero_face_txt_path.replace("crop_data_set","observations"), "r")

    if job == "detect" :
        for one_file in list_files:
            image_path = os.path.join(folder_path, one_file)

            image, faces = detect_face(image_path)


            if faces is not None:
                # find one face
                if len(faces) == 1:
                    face = faces[0]
                    # print(face)

                    x, y, w, h = map(int, face[:4])
                    probability = face[14]
                    txt1.write(one_file + " " +
                            str([x, y, w, h]) + " " + str(probability) + "\n")
                    cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    destination_file_path = os.path.join(
                        dest_one_detect_folder, one_file)
                    cv2.imwrite(destination_file_path, image)
                else:
                    # find multiple_face
                    txt2.write(one_file + " ")
                    for face in faces:
                        x, y, w, h = map(int, face[:4])
                        probability = face[14]
                        cv2.rectangle(image, (x, y), (x + w, y + h),
                                    (0, 255, 0), 2)
                        txt2.write(str([x, y, w, h]) + " " +
                                str(probability) + " ")
                    txt2.write("\n")
                    destination_file_path = os.path.join(
                        dest_multiple_detect_folder, one_file)
                    cv2.imwrite(destination_file_path, image)
            else:
                txt3.write(one_file + "\n")
                destination_file_path = os.path.join(
                    dest_zero_detect_folder, one_file)
                cv2.imwrite(destination_file_path, image)
    else :

        dic_no_face_img = load_info_from_txt(txt3)
        for one_img in dic_no_face_img :
            destination_file_path = os.path.join(destination_folder_path,one_img)
            origin_file_path = os.path.join(folder_path,one_img)
            print(origin_file_path)
            shutil.copyfile(origin_file_path,destination_file_path)


        dic_one_face_img = load_info_from_txt(txt1)
        for one_img in dic_one_face_img :
            destination_file_path = os.path.join(destination_folder_path,one_img)
            origin_file_path = os.path.join(folder_path,one_img)
            box,proba = dic_one_face_img[one_img]
            image = cv2.imread(origin_file_path)
            new_image = img_crop_with_bbox(image,box,proba)
            cv2.imwrite(destination_file_path, new_image)


        dic_multi_face_img = load_info_from_txt(txt2)
        for one_img in dic_multi_face_img :
            destination_file_path = os.path.join(destination_folder_path,one_img)
            origin_file_path = os.path.join(folder_path,one_img)
            bboxes,proba = dic_multi_face_img[one_img]
            image = cv2.imread(origin_file_path)
            if len(bboxes) == 2 :
                box = union_bboxes(bboxes)
                new_image = img_crop_with_bbox(image,box,proba)
                cv2.imwrite(destination_file_path, new_image)
            else :
                shutil.copyfile(origin_file_path,destination_file_path)


    txt1.close()
    txt2.close()
    txt3.close()
    print("treate folder:", folder_path, "done!")
    return True


def make_yourdir(folder_path):

    if not os.path.exists(folder_path):
        os.makedirs(folder_path)


def detect_and_crop_all_folders(job = "detect"):
    for one_set in dataset_type:
        for one_class in skin_type:
            folder_path = os.path.join(image_data_path, one_set, one_class)
            detect_and_crop_for_folders(folder_path,job = job)



def detect_and_crop_for_one_file(im_path=None,im_bytes = None) :
    status = 0

    image,faces = detect_face(im_path,im_bytes)
    image_with_rect = image.copy()

    if faces is None or len(faces) == 0 :
        message = "can't detect any face, maybe reupload one image more clean which contain the whole face"
        output_img = image
    elif len(faces) == 1 :
        face = faces[0]
        x, y, w, h = map(int, face[:4])
        probability = face[14]
        output_img = img_crop_with_bbox(image,[[x, y, w, h]],[probability])
        message = f"detect one face with proba {probability}"
        cv2.rectangle(image_with_rect, (x, y), (x + w, y + h), (0, 255, 0), 2)
        status = 1
    elif len(faces) >= 2 :
        bboxes = []
        probas = []
        status = len(faces)
        for face in faces :
            x, y, w, h = map(int, face[:4])
            probability = face[14]
            bboxes.append([x, y, w, h])
            probas.append(probability)
            cv2.rectangle(image_with_rect, (x, y), (x + w, y + h), (0, 255, 0), 2)
        if len(faces) == 2 :
            box = union_bboxes(bboxes)
            output_img = img_crop_with_bbox(image,box,probas)
            message = f"detect two faces with proba {probas} , we crop with the union of the two face"
        else :
            output_img = image
            message = f"detect >=3 faces, maybe some pb, return origin image"

    return output_img,message,image_with_rect,status





if __name__ == "__main__":
    args = parse_args()
    if args.job :
        print(f"Running job: {args.job}")
    else :
        print(f"please choose a job from detect/crop/single_image/detect_and_crop/all_dataset")
        exit()
    if args.image_path:
        print(f"Target image: {args.image_path}")
    if args.folder_path:
        print(f"Target folder: {args.folder_path}")

    if args.job == "all_data_set" :
        #detect_and_crop_all_folders(job="detect")
        print("i am here")
        detect_and_crop_all_folders(job="crop")
    elif args.job == "detect" :
        detect_and_crop_for_folders(args.folder_path,job="detect")
    elif args.job == "crop" :
        detect_and_crop_for_folders(args.folder_path,job="crop")
    elif args.job == "detect_and_crop" :
        detect_and_crop_for_folders(args.folder_path,job="detect")
        detect_and_crop_for_folders(args.folder_path,job="crop")
    elif args.job == "single_image" :
        output_img,message,image_with_rect,status = detect_and_crop_for_one_file(args.image_path)
        print(message)
        cv2.imwrite("image_with_rect.jpg", image_with_rect)
        cv2.imwrite("image_after_crop.jpg", output_img)



    #test_folder = os.path.join(image_data_path,"valid","dry")

    #detect_and_crop_for_folders(test_folder,job="crop")
    #detect_and_crop_all_folders(job="crop")
