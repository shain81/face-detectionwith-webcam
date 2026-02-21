import cv2

# load models
face_cascade = cv2.CascadeClassifier(

    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

# open webcam
cap = cv2.VideoCapture(0)
print("enter q to close the capture")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # convert to grayscale

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # detected face

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,  # compact image
        minNeighbors=5,  # verification
        minSize=(30, 30)
    )

    #
    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(frame, 'Face', (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    # show the number of face

    count_text = f'Face: {len(faces)}'
    cv2.putText(frame, count_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    # show the image
    cv2.imshow('Face Detection', frame)

    # q for quit

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# free source

cap.release()
cv2.destroyAllWindows()
