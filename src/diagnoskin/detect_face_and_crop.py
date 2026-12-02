import cv2
import os
import matplotlib.pyplot as plt
import shutil

image_data_path = os.path.expanduser("~/code/riquierh/diagnoskin/raw_data/image_data/dataset_skintype_vit_final")

dataset_type = ["train","valid","test"]

skin_type = ["combination","dry","normal","oily"]

model_path = os.path.expanduser("~/code/riquierh/diagnoskin/models/face_detection_yunet_2023mar.onnx")

def detect_face(im_path) :
    image = cv2.imread(im_path)

    if image is None :
        print("we have the problem to load the image")
        return None,None

    height, width, _ = image.shape

    # Initialize YuNet
    detector = cv2.FaceDetectorYN.create(
        model=model_path,
        config="",
        input_size=(width, height),
        score_threshold=0.5,  # Minimum probability threshold <== we can adjust this threshold if needed
        nms_threshold=0.3,
        top_k=5000
    )

    # detect faces
    _, faces = detector.detect(image)

    return image,faces


def detect_and_crop_for_folders(folder_path) :
    list_files = [ file for file in os.listdir(folder_path) if file.endswith("jpg")]

    destination_folder_path = folder_path.replace("raw_data/image_data/dataset_skintype_vit_final","processed_data/observations")
    dest_one_detect_folder = os.path.join(destination_folder_path,"single_face")
    dest_multiple_detect_folder = os.path.join(destination_folder_path,"multiple_face")
    dest_zero_detect_folder = os.path.join(destination_folder_path,"no_face")
    make_yourdir(destination_folder_path)
    make_yourdir(dest_one_detect_folder)
    make_yourdir(dest_multiple_detect_folder)
    make_yourdir(dest_zero_detect_folder)
    txt1 = open(os.path.join(destination_folder_path,"single_face.txt"),"w")
    txt2 = open(os.path.join(destination_folder_path,"multi_face.txt"),"w")
    txt3 = open(os.path.join(destination_folder_path,"no_face.txt"),"w")




    for one_file in list_files :
        image_path = os.path.join(folder_path,one_file)
        image,faces = detect_face(image_path)

        if faces is not None :
            ### find one face
            if len(faces) == 1 :
                face = faces[0]
                #print(face)

                x, y, w, h = map(int, face[:4])
                probability = face[14]
                txt1.write(one_file + " " + str([x,y,w,h]) + " " + str(probability) + "\n")
                cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)
                destination_file_path = os.path.join(dest_one_detect_folder,one_file)
                cv2.imwrite(destination_file_path,image)
            else :
                ### find multiple_face
                txt2.write(one_file + " ")
                for face in faces:
                    x, y, w, h = map(int, face[:4])
                    probability = face[14]
                    cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    txt2.write(str([x,y,w,h]) + " " + str(probability) + " ")
                txt2.write("\n")
                destination_file_path = os.path.join(dest_multiple_detect_folder,one_file)
                cv2.imwrite(destination_file_path,image)
        else :
            txt3.write(one_file + "\n")
            destination_file_path = os.path.join(dest_zero_detect_folder,one_file)
            cv2.imwrite(destination_file_path,image)

    print("treate folder:",folder_path,"done!")
    return True

def make_yourdir(folder_path) :

    if not os.path.exists(folder_path):
        os.makedirs(folder_path)

def detect_and_crop_all_folders() :
    for one_set in dataset_type :
        for one_class in skin_type :
            folder_path = os.path.join(image_data_path,one_set,one_class)
            detect_and_crop_for_folders(folder_path)


if __name__ == "__main__" :
    #test_folder = os.path.join(image_data_path,"valid","dry")

    #detect_and_crop_for_folders(test_folder)
    detect_and_crop_all_folders()
