import cv2
import mediapipe as mp
import time
import numpy as np
import string
import math
import copy
import json
import random
from pathlib import Path
import os

#classes for identifying hand signs and such
class Point:
    def __init__(self, x, y):
        self.x = x
        self.y = y

    def __repr__(self):
        if not self.isSeen():
            return 'out of frame'
        return f'({self.x}, {self.y})'

    def __eq__(self, other):
        return self.x == other.x and self.y == other.y

    def rezero(self):
        self.x = -1
        self.y = -1

    def isSeen(self):
        if self.x == self.y == -1:
            return False
        return True

    def updatePos(self, x, y):
        self.x = x
        self.y = y

    def distance(self, other):
        return ((self.x - other.x)**2 + (self.y-other.y)**2)**(1/2)

class Finger:
    def __init__(self, points):
        self.points = points
        self.tip = points[-1]

    def update(self, points):
        self.points = points
        self.tip = points[-1]

    def isExtended(self, error):
        angles = []
        for i in range(len(self.points) - 1):
            point1 = self.points[i]
            point2 = self.points[i+1]
            dx = (point2.x - point1.x)
            dy = (point2.y - point1.y)
            if dx == 0:
                if abs(dy) < 0:
                    angles.append(90)
                else:
                    angles.append(-90)
            else:
                if abs(dy) < handSize/50:
                    if dx < 0:
                        angles.append(-abs(math.degrees(math.atan(dy/dx))))
                    else:
                        angles.append(abs(math.degrees(math.atan(dy/dx))))
                else:
                    if dy < 0:
                        angles.append(-abs(math.degrees(math.atan(dy/dx))))
                    else:
                        angles.append(abs(math.degrees(math.atan(dy/dx))))
        for i in range(len(angles)- 1):
            if abs(angles[i] - angles[i+1]) > error:
                return False
        return True

    def isBelow(self, other, distance = 0):
        if self.tip.y > other.tip.y + distance:
            return True
        else:
            return False

    def isLeftOf(self, other, distance = 0):
        if self.tip.x < other.tip.x - distance:
            return True
        else:
            return False

    def isHorizontal(self):
        point1 = self.points[-1]
        point2 = self.points[-2]
        dx = (point2.x - point1.x)
        dy = (point2.y - point1.y)
        if dx == 0:
            return False
        angle = math.degrees(math.atan(dy/dx))
        return abs(angle) < 10

    def touching(self, other, distance):
        return self.tip.distance(other.tip) < distance

    def crossing(self, other):
        for i in range(len(self.points) - 1):
            for j in range(len(other.points) - 1):
                startSelf = self.points[i]
                endSelf = self.points[i+1]
                startOther = other.points[j]
                endOther = other.points[j+1]

                #linear eq from two points of the line
                dy = startSelf.y - endSelf.y
                dx = startSelf.x - endSelf.x
                slope = dy/dx
                #y = slope * (x - startSelf.x) + startSelf.y
                #x will be the x values from other
                if (((startOther.y >= slope * (startOther.x - startSelf.x) + startSelf.y)
                and (endOther.y <= slope * (endOther.x - startSelf.x) + startSelf.y)) or
                ((startOther.y <= slope * (startOther.x - startSelf.x) + startSelf.y)
                and (endOther.y >= slope * (endOther.x - startSelf.x) + startSelf.y))):
                    return True
        return False

    def inside(self, space):
        Xs = [point.x for point in space]
        Ys = [point.y for point in space]
        Ymax = max(Ys)
        Ymin = min(Ys)
        Xmax = max(Xs)
        Xmin = min(Xs)

        if Xmin < self.tip.x < Xmax:
            if Ymin < self.tip.y < Ymax:
                return True
        return False

    def isMoving(self, prevSelf):
        distance = self.tip.distance(prevSelf.tip)
        return distance > handSize/7
        

#function defininitions
def definePoints(n):
    result = []
    for i in range(n):
        result.append(Point(-1,-1))
    return result

def rezeroPoints(points):
    for point in points:
        point.rezero()

def mouseClick(event, x, y, flags, param):
    global currentScreen
    global mousePos
    
    if event == cv2.EVENT_LBUTTONDOWN:
        mousePos.updatePos(x, y)

def getThumbPos():
    if thumb.isLeftOf(index):
        return 'leftOfIndex'
    elif thumb.isLeftOf(middle):
        return 'betweenMiddleIndex'
    elif thumb.isLeftOf(ring):
        return 'betweenMiddleRing'
    elif thumb.isLeftOf(pinky):
        return 'betweenRingPinky'
    else:
        return 'rightOfPinky'

def isHandTogether():
    return (index.touching(middle, handSize/4) and middle.touching(ring, handSize/5) and
            pinky.touching(pinky, 2*(handSize/5)))

def loopDivide(dict):
    loops = dict.pop('loops')
    for key in dict:
        if loops  != 0:
            dict[key] /= loops

def getConfidence(dict1, dict2):
    result = 0
    for key in dict1:
        result += abs(dict1[key] - dict2[key])
    return result

# The following function is exempt code
def updateHandPoints():
    global img
    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(imgRGB)

    if results.multi_hand_landmarks:
        for handLms in results.multi_hand_landmarks:
            for id, lm in enumerate(handLms.landmark):
                cx, cy = int(lm.x * width), int(lm.y * height)
                handPoints[id].updatePos(lm.x, lm.y)
                if id == 4 :
                    cv2.circle(img, (cx, cy), 15, (255, 0, 255), cv2.FILLED)
                if id == 8 :
                    cv2.circle(img, (cx, cy), 15, (255, 0, 255), cv2.FILLED)
                if id == 12 :
                    cv2.circle(img, (cx, cy), 15, (255, 0, 255), cv2.FILLED)
                if id == 16 :
                    cv2.circle(img, (cx, cy), 15, (255, 0, 255), cv2.FILLED)
                if id == 20 :
                    cv2.circle(img, (cx, cy), 15, (255, 0, 255), cv2.FILLED)
            mpDraw.draw_landmarks(img, handLms, mpHands.HAND_CONNECTIONS)
        return True
    else:
        rezeroPoints(handPoints)
        return False

def addHandStates(dict):
    dict['loops'] += 1
    if index.isExtended(15):
        dict['indexExtended'] += 1
    else:
        dict['indexNotExtended'] += 1
    
    if middle.isExtended(20):
        dict['middleExtended'] += 1
    else:
        dict['middleNotExtended'] += 1

    if ring.isExtended(20):
        dict['ringExtended'] += 1
    else:
        dict['ringNotExtended'] += 1

    if pinky.isExtended(20):
        dict['pinkyExtended'] += 1
    else:
        dict['pinkyNotExtended'] += 1

    if thumb.inside(palmSpace):
        dict['thumbOnPalm'] += 1

    if not thumb.isBelow(ring):
        dict['thumbAboveRing'] += 1

    thumbPos = getThumbPos()
    if thumbPos == 'leftOfIndex':
        dict['leftOfIndex'] += 1
    else:
        dict['rightOfIndex'] += 1
    if thumbPos == 'betweenMiddleIndex':
        dict['betweenMiddleIndex'] += 1
    if thumbPos == 'betweenMiddleRing':
        dict['betweenMiddleRing'] += 1
    if thumbPos == 'betweenRingPinky':
        dict['betweenRingPinky'] += 1
    if thumbPos == 'rightOfPinky':
        dict['rightOfPinky'] += 1
    
    if thumb.touching(index, handSize/7):
        dict['thumbTouchIndex'] += 1

    if thumb.touching(middle, handSize/7):
        dict['thumbTouchMiddle'] += 1

    if middle.touching(index, handSize/7):
        dict['middleTouchIndex'] += 1
    else:
        dict['middleNotTouchIndex'] += 1

    if not middle.touching(ring, handSize/7):
        dict['middleNotTouchRing'] += 1

    if thumb.isBelow(middle, handSize/7):
        dict['thumbBelowMiddle'] += 1

    if thumb.isLeftOf(index, handSize/2):
        dict['thumbFarLeft'] += 1

    if index.isBelow(thumb):
        dict['indexBelowThumb'] += 1

    if middle.isBelow(index, handSize/3):
        dict['middleBelowIndex'] += 1

    if index.crossing(middle):
        dict['indexXMiddle'] += 1

    if thumb.crossing(index):
        dict['thumbXIndex'] += 1

    if thumb.crossing(middle):
        dict['thumbXMiddle'] += 1

    if thumb.crossing(ring):
        dict['thumbXRing'] += 1
    
    if pinky.isMoving(prevPinky):
        dict['pinkyMoving'] += 1

    if index.isMoving(prevIndex):
        dict['indexMoving'] += 1

    if isHandTogether():
        dict['handTogether'] += 1
    else:
        dict['handNotTogether'] += 1

#most important function, actually does identificiation logic
def interpret(signTime):
    global img
    global startTime
    global scores

    curTime = time.time()

    if curTime < startTime + signTime:
        if updateHandPoints():
            addHandStates(scores)

        prevPinky.update(copy.deepcopy(pinky.points))
        prevIndex.update(copy.deepcopy(index.points))

        curTime = time.time()
    else:
        loopDivide(scores)
        bestConfidence = None
        bestLetter = ''
        for letter in data:
            confidence = getConfidence(data[letter], scores)
            if bestConfidence != None and abs(bestConfidence-confidence) < 0.1:
                bestLetter = ''
                bestConfidence = min(confidence, bestConfidence)
            elif bestConfidence == None or confidence < bestConfidence:
                bestLetter = letter
                bestConfidence = confidence

        scores = copy.deepcopy(defaultData)
        startTime = time.time()
        if bestConfidence > 5:
            return ''
        else:
            print(f'confidence is {bestConfidence}, letter = {bestLetter}')
        return bestLetter

def getWordList():
    with open("Words.txt", "r", encoding="utf-8") as file:
        sortedWords = file.read().splitlines()
    words = []
    while True:
        words.append(getWeightedRandWord(sortedWords).upper())
        if len(words[-1]) <= 2:
            words.pop()
        if len(set(words[-1]) & {'A', 'E', 'I', 'O', 'U', 'Y'}) < 1:
            words.pop()
        if  cv2.getTextSize(' '.join(words), 
        cv2.FONT_HERSHEY_PLAIN, 2, 1)[0][0] > width:
            words.pop()
            break
    return ' '.join(words)

def getWeightedRandWord(sortedWords):
    randVal = random.uniform(math.e**0.001, math.e**10)
    return sortedWords[int(100*math.log(randVal))]

def putTextCenter(img, text, x, y, size):
    tSize = cv2.getTextSize(text,cv2.FONT_HERSHEY_PLAIN, size, 1)
    x -= tSize[0][0] // 2
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_PLAIN, size, black, 1)

# inititialisations for the all variable and such
width = 800
height = 600
blankScreen = np.ones((height, width, 3), dtype=np.uint8) * 245
blue = (248, 209, 161)
black = (10, 10, 10)
white = (245, 245, 245)

cv2.namedWindow("Image")
cv2.setMouseCallback("Image", mouseClick)

cap = cv2.VideoCapture(0)

mpHands = mp.solutions.hands
hands = mpHands.Hands()
mpDraw = mp.solutions.drawing_utils

defaultData = {
'loops' : 0,
'indexExtended' : 0,
'indexNotExtended' : 0,
'ringExtended' : 0,
'ringNotExtended' : 0,
'middleExtended' : 0,
'middleNotExtended' : 0,
'pinkyExtended' : 0,
'pinkyNotExtended' : 0,
'thumbOnPalm' : 0,
'thumbAboveRing' : 0,
'rightOfIndex' : 0,
'leftOfIndex' : 0,
'betweenMiddleIndex' : 0,
'betweenMiddleRing' : 0,
'betweenRingPinky' : 0,
'rightOfPinky' : 0,
'thumbTouchIndex' : 0,
'thumbTouchMiddle' : 0,
'middleTouchIndex' : 0,
'middleNotTouchIndex' : 0,
'middleNotTouchRing' : 0,
'indexBelowThumb': 0,
'thumbBelowMiddle' : 0,
'middleBelowIndex' : 0,
'thumbFarLeft' : 0,
'indexXMiddle' : 0,
'thumbXIndex' : 0,
'thumbXMiddle' : 0,
'thumbXRing' : 0,
'pinkyMoving' : 0,
'indexMoving' : 0,
'handTogether' : 0,
'handNotTogether' : 0
}
with open("data.json", "r", encoding="utf-8") as file:
    data = json.load(file)
for key in data:
    loopDivide(data[key])

scores = copy.deepcopy(defaultData)
startTime = time.time()
speed = 5
message = ''
hand = 'right'
handSize = 0.22
randLetter = string.ascii_uppercase[random.randint(0, 25)]
currentScreen = 'intro'
nextScreen = []
mousePos = Point(0, 0)

[wrist, palm, thumbBase, thumbMid, thumbTip, indexBase, indexLow, indexHigh, 
indexTip, middleBase, middleLow, middleHigh, middleTip, ringBase, ringLow, 
ringHigh, ringTip, pinkyBase, pinkyLow, pinkyHigh, pinkyTip] = definePoints(21)

handPoints = [wrist, palm, thumbBase, thumbMid, thumbTip, indexBase, indexLow, 
indexHigh, indexTip, middleBase, middleLow, middleHigh, middleTip, ringBase, 
ringLow, ringHigh, ringTip, pinkyBase, pinkyLow, pinkyHigh, pinkyTip]

thumb = Finger([thumbBase, thumbMid, thumbTip])
index = Finger([indexBase, indexLow, indexHigh, indexTip])
middle = Finger([middleBase, middleLow, middleHigh, middleTip])
ring = Finger([ringBase, ringLow, ringHigh, ringTip])
pinky = Finger([pinkyBase, pinkyLow, pinkyHigh, pinkyTip])
prevPinky = copy.deepcopy(pinky)
prevIndex = copy.deepcopy(index)
palmSpace = [wrist, palm, indexBase, pinkyBase]

#loop that runs everything actually
while True:
    if currentScreen == 'intro':
        message = ''
        gameScore = 0
        img = copy.deepcopy(blankScreen)

        putTextCenter(img, 'Select the mode you want', width//2, 50, 2)

        cv2.rectangle(img, (100, 150), (350, 300), blue, cv2.FILLED)
        putTextCenter(img, 'Interpret', 225, 243, 3)
        putTextCenter(img, 'Read a', 225, 325, 2)
        putTextCenter(img, 'fingerspelled message', 225, 350, 2)

        cv2.rectangle(img, (450, 150), (700, 300), blue, cv2.FILLED)
        putTextCenter(img, 'Learn', 575, 243, 3)
        putTextCenter(img, 'Play games to learn', 575, 325, 2)
        putTextCenter(img, "fingerspelling", 575, 350, 2)

        cv2.rectangle(img, (300, 425), (500, 500), blue, cv2.FILLED)
        putTextCenter(img, "Callibrate", width//2, 474, 2)
        putTextCenter(img, "Not required but this", width//2, 515, 1)
        putTextCenter(img, "can improve performance", width//2, 530, 1)
            
        if 100 < mousePos.x < 350:
            if 150 < mousePos.y < 300:
                currentScreen = 'handSelection'
                nextScreen = ['speedSelection', 'interpret']
                mousePos.updatePos(0, 0)
        if 450 < mousePos.x < 700:
            if 150 < mousePos.y < 300:
                currentScreen = 'learnSelect'
                mousePos.updatePos(0, 0)
        if 300 < mousePos.x < 500:
            if 425 < mousePos.y < 500:
                currentScreen = 'callibrate1'
                mousePos.updatePos(0, 0)

    if currentScreen == 'handSelection':
        img = copy.deepcopy(blankScreen)
        putTextCenter(img, "Are you right or left handed", width//2, 100, 2)
        cv2.rectangle(img, (100, 200), (350, 400), blue, cv2.FILLED)
        putTextCenter(img, "Left", 225, 320, 3)
        cv2.rectangle(img, (450, 200), (700, 400), blue, cv2.FILLED)
        putTextCenter(img, "Right", 575, 315, 3)
        if 100 < mousePos.x < 350:
            if 200 < mousePos.y < 400:
                currentScreen = nextScreen.pop(0)
                handedness = 'left'
                mousePos.updatePos(0, 0)
                startTime = time.time()
        if 450 < mousePos.x < 700:
            if 200 < mousePos.y < 400:
                currentScreen = nextScreen.pop(0)
                handedness = 'right'
                mousePos.updatePos(0, 0)
                startTime = time.time()

    if currentScreen == 'speedSelection':
        img = copy.deepcopy(blankScreen)
        putTextCenter(img, "Select how many seconds you want per letter", width//2, 50, 2)
        cv2.rectangle(img, (200, 150), (600, 250), blue, cv2.FILLED)
        cv2.rectangle(img, (200, 300), (600, 400), blue, cv2.FILLED)
        cv2.rectangle(img, (200, 450), (600, 550), blue, cv2.FILLED)
        putTextCenter(img, "5 Seconds per Sign", width//2, 212, 2)
        putTextCenter(img, "2 Seconds per Sign", width//2, 362, 2)
        putTextCenter(img, "1 Seconds per Sign", width//2, 512, 2)
        if 200 < mousePos.x < 600:
            if 150 < mousePos.y < 250:
                currentScreen = nextScreen.pop()
                speed = 5
                mousePos.updatePos(0, 0)
                startTime = time.time()
        if 200 < mousePos.x < 600:
            if 300 < mousePos.y < 400:
                currentScreen = nextScreen.pop()
                speed = 2
                mousePos.updatePos(0, 0)
                startTime = time.time()
        if 200 < mousePos.x < 600:
            if 450 < mousePos.y < 550:
                currentScreen = nextScreen.pop()
                speed = 1
                mousePos.updatePos(0, 0)
                startTime = time.time()

    elif currentScreen == 'interpret':
        success, img = cap.read()
        img = cv2.flip(img, 1)
        img = cv2.resize(img, (width, height))
        
        signedChar = interpret(speed)
        if signedChar != None:
            print(signedChar)
            message += signedChar
    
        putTextCenter(img, message + '_', width//2, 50, 3)

    elif currentScreen == 'learnSelect':
        img = copy.deepcopy(blankScreen)
        putTextCenter(img, 'Select the desired learning mode', width//2, 50, 2)
        cv2.rectangle(img, (200, 150), (600, 200), blue, cv2.FILLED)
        cv2.rectangle(img, (200, 300), (600, 350), blue, cv2.FILLED)
        cv2.rectangle(img, (200, 450), (600, 500), blue, cv2.FILLED)
        putTextCenter(img, 'Learn Signs', width//2, 187, 2)
        putTextCenter(img, 'Look at pictures then do the signs', width//2, 237, 2)
        putTextCenter(img, 'Recal Signs', width//2, 337, 2)
        putTextCenter(img, 'Test if you have signs memorized', width//2, 387, 2)
        putTextCenter(img, 'Spell Words', width//2, 487, 2)
        putTextCenter(img, 'Spell a list of words', width//2, 537, 2)
        if 200 < mousePos.x < 600:
            if 150 < mousePos.y < 250:
                currentScreen = 'handSelection'
                nextScreen = ['learnSigns1']
                mousePos.updatePos(0, 0)
        if 200 < mousePos.x < 600:
            if 300 < mousePos.y < 400:
                currentScreen = 'handSelection'
                nextScreen = ['speedSelection', 'recallSigns']
                mousePos.updatePos(0, 0)
        if 200 < mousePos.x < 600:
            if 450 < mousePos.y < 550:
                words = getWordList()
                currentIndex = 0
                currentScreen = 'handSelection'
                nextScreen = ['speedSelection', 'spellingGame']
                mousePos.updatePos(0, 0)

    elif currentScreen == 'learnSigns1':
        img = copy.deepcopy(blankScreen)

        folderPath = Path('handSigns')
        fileName = randLetter + '.png'
        signPath = os.path.join(folderPath, fileName) 
        handSign = cv2.imread(signPath)

        signH, signW = handSign.shape[:2]
        signH = int(signH * (5/6))
        signW = int(signW * (5/6))
        handSign = cv2.resize(handSign, (signW, signH))
        signLeft = width // 2 - signW // 2
        signTop = height // 2 - signH // 2
        img[signTop:signTop + signH, signLeft:signLeft + signW] = handSign
        if time.time() > startTime + speed:
            currentScreen = 'learnSigns2'

    elif currentScreen == 'learnSigns2':
        success, img = cap.read()
        img = cv2.flip(img, 1)
        img = cv2.resize(img, (width, height))

        putTextCenter(img, 'Sign: ' + randLetter, width//2, 40, 3)
        cv2.putText(img, 'Score: ' + str(gameScore), (10, 590),
                                    cv2.FONT_HERSHEY_PLAIN, 2, black, 3)        

        signedChar = interpret(speed)
        if signedChar == randLetter:
            gameScore += 10
            randLetter = string.ascii_uppercase[random.randint(0, 25)]
            currentScreen = 'learnSigns1'
            startTime = time.time()


    elif currentScreen == 'recallSigns':
        success, img = cap.read()
        img = cv2.flip(img, 1)
        img = cv2.resize(img, (width, height))

        putTextCenter(img, 'Sign: ' + randLetter, width//2, 40, 3)
        cv2.putText(img, 'Score: ' + str(gameScore), (10, 590),
                                        cv2.FONT_HERSHEY_PLAIN, 2, black, 3)        
        signedChar = interpret(speed)
        if signedChar == randLetter:
            gameScore += 10
            randLetter = string.ascii_uppercase[random.randint(0, 25)]

    elif currentScreen == 'spellingGame':
        success, img = cap.read()
        img = cv2.flip(img, 1)
        img = cv2.resize(img, (width, height))

        putTextCenter(img, words, width//2, 40, 2)
        cv2.putText(img, 'Mistakes: ' + str(gameScore), (10, 590),
                                    cv2.FONT_HERSHEY_PLAIN, 2, black, 3)
        
        runningTSize = cv2.getTextSize(words[:currentIndex+1], cv2.FONT_HERSHEY_PLAIN, 2, 1)
        wordsSize = cv2.getTextSize(words, cv2.FONT_HERSHEY_PLAIN, 2, 1)
        charSize = cv2.getTextSize(words[currentIndex], cv2.FONT_HERSHEY_PLAIN, 2, 1)
        carrotPos = (width - wordsSize[0][0] - charSize[0][0])//2 + runningTSize[0][0]
        putTextCenter(img, '^', carrotPos, 70, 2)

        result = interpret(speed)
        if result == words[currentIndex]:
            currentIndex += 1
            time.sleep(speed/2)
        elif result != None:
            gameScore += 1
        if currentIndex >= len(words):
            currentScreen = 'spellingComplete'
        elif words[currentIndex] == ' ':
            currentIndex += 1

    elif currentScreen == 'spellingComplete':
        img = copy.deepcopy(blankScreen)
        cv2.rectangle(img, (200, 150), (600, 250), blue, cv2.FILLED)
        putTextCenter(img, 'Replay', width//2, 218, 3)
        putTextCenter(img, 'Mistakes: ' + str(gameScore), width//2, 362, 2)
        if 200 < mousePos.x < 600:
            if 150 < mousePos.y < 250:
                words = getWordList()
                currentIndex = 0
                gameScore = 0
                currentScreen = 'spellingGame'
                mousePos.updatePos(0, 0)

    elif currentScreen == 'callibrate1':
        img = copy.deepcopy(blankScreen)

        putTextCenter(img, "Prepare to callibrate hand size", width//2, 50, 2)
        putTextCenter(img, "Hold hand out at the desired place", width//2, 90, 2)
        putTextCenter(img, "keep palm flat to camera and fingers spread", width//2, 120, 2)

        cv2.rectangle(img, (250, 300), (550, 450), blue, cv2.FILLED)
        putTextCenter(img, "Callibrate", width//2, 393, 3)

        if 250 < mousePos.x < 550:
            if 300 < mousePos.y < 450:
                currentScreen = 'callibrate2'
                handSize = 0
                loops = 0
                startTime = time.time()
                mousePos.updatePos(0, 0)

    elif currentScreen == 'callibrate2':
        success, img = cap.read()
        img = cv2.flip(img, 1)
        img = cv2.resize(img, (width, height))

        if updateHandPoints():
            handSize += palm.distance(pinkyBase)
            loops += 1

        if time.time() > startTime + 5:
            handSize = handSize / loops
            print(handSize)
            currentScreen = 'intro'

    elif currentScreen == 'dataCollection':
        with open("data.json", "r", encoding="utf-8") as file:
            data = json.load(file)
        for key in data:
            print(key)
            #data[key] = copy.deepcopy(defaultData)
            time.sleep(1.5)
            startTime = time.time()
            curTime = startTime
            while curTime < startTime + 10:
                success, img = cap.read()
                img = cv2.flip(img, 1)
                imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img = cv2.resize(img, (width, height))
                results = hands.process(imgRGB)
                putTextCenter(img, key, width//2, 75, 3)

                if updateHandPoints():
                    addHandStates(data[key])

                prevPinky.update(copy.deepcopy(pinky.points))
                prevIndex.update(copy.deepcopy(index.points))

                cv2.imshow("Image", img)
                k = cv2.waitKey(1) & 0xFF
                if k == ord('i'):
                    currentScreen = 'intro'
                if currentScreen == 'intro':
                    break
                curTime = time.time()
            if currentScreen == 'intro':
                break
        currentScreen = 'intro'

        with open("data.json", "w") as file:
            json.dump(data, file, indent=4)

    cv2.imshow("Image", img)
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    if key == ord('i'):
        currentScreen = 'intro'
    if key == ord('d'):
        currentScreen = 'dataCollection'
    if key == ord('w') and currentScreen == 'spellingGame':
        currentScreen = 'spellingComplete'
    if ord('1') <= key <= ord('9'):
        speed = key + 1 - ord('1')
        print(speed)

cap.release()
cv2.destroyAllWindows()
