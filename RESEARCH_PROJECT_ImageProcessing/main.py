import cv2
import pickle
import cvzone
import numpy as np


#video feed
cap = cv2.VideoCapture('carPark.mp4')

width,height = 107,48

with open('CarParkPos', 'rb') as f:
    posList=pickle.load(f)

def checkParkingSpace(imgPro):
    total_space=0
    available=0
    occupied=0
    for pos in posList:
        total_space=total_space+1
        x,y=pos

        imgCrop=imgPro[y:y+height,x:x+width]
        #cv2.imshow(str(x*y),imgCrop)
        count=cv2.countNonZero(imgCrop)
        #cvzone.putTextRect(img,str(count),(x,y+height-5),scale=1.5,thickness=2,offset=0)

        if count<900:
            color=(0,255,0)
            thickness=4
            available=available+1
        else:
            color=(0,0,255)
            thickness=2
            occupied=occupied+1

        cv2.rectangle(img,pos,(pos[0]+width,pos[1]+height),color,thickness)


    # Text for slot counts
    cv2.putText(img, f'Total Slots: {total_space}, Available: {available}, Occupied: {occupied}', (25, 50), cv2.FONT_HERSHEY_SIMPLEX, 1 , (0 , 255,0), 4)

while True:

    if cap.get(cv2.CAP_PROP_POS_FRAMES) == cap.get(cv2.CAP_PROP_FRAME_COUNT):
        cap.set(cv2.CAP_PROP_POS_FRAMES,0)
    success,img =cap.read()

    imgGray = cv2.cvtColor(img,cv2.COLOR_BGRA2GRAY)
    imgBlur = cv2.GaussianBlur(imgGray, (3,3),1)

    imgThreshold  = cv2.adaptiveThreshold(imgBlur,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY_INV,25,16)
    cv2.imshow("imgThreshold",imgThreshold)
    imgMedian=cv2.medianBlur(imgThreshold,5)
    kernel=np.ones((3,3), np.uint8)
    imgDilate = cv2.dilate(imgMedian,kernel,iterations=1)
    cv2.imshow("imgDilate",imgDilate)

    checkParkingSpace(imgDilate)

    #for pos in posList:

       # cv2.rectangle(img,pos,(pos[0]+width,pos[1]+height),(255,0,255),2)


    cv2.imshow("image",img)
    #cv2.imshow("ImageBlur",imgBlur)
    #cv2.imshow("imageDilate",imgDilate)
    cv2.waitKey(15)
