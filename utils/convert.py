import cv2
import os

def convert():
    base_dir="cable_images_og"

    for _, _, files in os.walk(base_dir):
        for file in files:
            print(file)
            img = cv2.imread(os.path.join(base_dir, file))
            cv2.imwrite("cable_images/"+file.split(".")[0]+".png", img)

if __name__ == "__main__":
    convert()
