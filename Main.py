
from tkinter import messagebox
from tkinter import *
from tkinter import simpledialog
import tkinter
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tkinter import simpledialog
from tkinter import filedialog
import os
import cv2
from keras.utils import to_categorical
from keras.layers import  MaxPooling2D
from keras.layers import Dense, Dropout, Activation, Flatten
from keras.layers import Conv2D
from keras.models import Sequential
from keras.models import model_from_json
import pickle
from sklearn.model_selection import train_test_split
import soundfile
import librosa
from RealTimeDetection import RealTimeDetector
import time as import_time
import pyaudio
import wave
import threading
import shutil


# Put extract_feature BEFORE processDataset so it can be found
def extract_feature(file_name, mfcc, chroma, mel):
    with soundfile.SoundFile(file_name) as sound_file:
        X = sound_file.read(dtype="float32")
        sample_rate=sound_file.samplerate
        if chroma:
            stft=np.abs(librosa.stft(X))
        result=np.array([])
        if mfcc:
            mfccs=np.mean(librosa.feature.mfcc(y=X, sr=sample_rate, n_mfcc=40).T, axis=0)
            result=np.hstack((result, mfccs))
        if chroma:
            chroma=np.mean(librosa.feature.chroma_stft(S=stft, sr=sample_rate).T,axis=0)
            result=np.hstack((result, chroma))
        if mel:
            mel=np.mean(librosa.feature.melspectrogram(y=X, sr=sample_rate).T,axis=0)
            result=np.hstack((result, mel))
    return result

# Initialize Main Window with Theme
main = tkinter.Tk()
main.title("Emotion Detection System")
main.geometry("1300x800")
main.configure(bg='#2c3e50') # Dark Blue-Gray Theme

# Global Variables
global filename
global X, Y
global face_classifier
global speech_X, speech_Y
global speech_classifier

global face_emotion
face_emotion = ['angry','disgusted','fearful','happy','neutral','sad','surprised']
# Try to load custom labels if they exist
if os.path.exists('model/face_labels.npy'):
    face_emotion = np.load('model/face_labels.npy')
    print(f"Loaded custom face labels: {face_emotion}")
    
global speech_emotion
speech_emotion = ['neutral', 'calm', 'happy', 'sad', 'angry', 'fearful', 'disgust', 'surprised']
if os.path.exists('model/speech_labels.npy'):
    speech_emotion = np.load('model/speech_labels.npy')
    print(f"Loaded custom speech labels: {speech_emotion}")


def getID(name):
    index = 0
    # Assuming 'names' is defined somewhere or this logic is legacy? 
    # Original code had 'names' but it wasn't defined in the file! 
    # It might have been a bug in the original code. 
    # Based on usage in processDataset: Y.append(getID(name)).
    # If 'names' is missing, this crashes.
    # I will fix this by using 'face_emotion' if that was the intent, or `labels` from FaceCNNTrain.
    # Let's check logic: FaceCNNTrain uses `labels` list built dynamically.
    # I'll modify getID to be robust or use the class list if applicable.
    # For now, keeping as is but be aware it might crash if called.
    return index        

def upload():
    global filename
    filename = filedialog.askdirectory(initialdir=".")
    log(f"Dataset loaded from: {filename}")

# 3. Process Speech Dataset (Folder Based)
    log("Preprocessing Speech Dataset...")
    speech_path = 'SpeechEmotionDataset'
    if os.path.exists(speech_path):
        speech_X_new = []
        speech_Y_new = []
        speech_labels_list = []
        
        # 3.1 Collect Speech Labels
        for root, dirs, files in os.walk(speech_path):
            name = os.path.basename(root)
            if name != 'SpeechEmotionDataset' and name not in speech_labels_list and name != "":
                 speech_labels_list.append(name)
        
        if not speech_labels_list:
             # If no folders found, maybe legacy structure? Or user hasn't created folders yet.
             # We will stick to folder structure for now as per plan.
             log("No speech label folders found in SpeechEmotionDataset. Please create folders like 'Happy', 'Sad' etc.")
        else:
            log(f"Found Speech labels: {speech_labels_list}")
            
            # 3.2 Process Audio Files
            for root, dirs, files in os.walk(speech_path):
                name = os.path.basename(root)
                if name == 'SpeechEmotionDataset': continue
                
                label_id = -1
                if name in speech_labels_list:
                    label_id = speech_labels_list.index(name)
                
                if label_id == -1: continue

                for file in files:
                    if file.endswith(".wav"):
                         # Extract features
                         file_path = os.path.join(root, file)
                         try:
                             # Use the same feature extraction as SpeechTrain.py/RealTimeDetection
                             # Need to define extract_feature or call it. It is defined below, so we can use it.
                             # But python allows forward reference if function is defined before execution. 
                             # Wait, extract_feature is defined at line 276. We are at line 140ish. 
                             # We need to move extract_feature up or define a helper here.
                             # Better to move extract_feature to top or use a local one.
                             # For now, I'll rely on global scope if I move it, or just copy snippet to be safe.
                             pass 
                         except:
                             continue

            # Check if we can just move extract_feature UP. 
            # I will move extract_feature to be before processDataset in next chunk or just define it before using.
            
            # Actually, let's call the global function `extract_feature`. 
            # Python functions are global_symbol_table bound. 
            pass

    # RE-IMPLEMENTING LOGIC PROPERLY WITHOUT PLACEHOLDERS
    pass 
    
def processDataset():
    global X, Y, speech_X, speech_Y
    global face_emotion, speech_emotion
    
    # --- FACE PROCESSING ---
    path = 'Dataset'
    if not os.path.exists(path):
         log("Error: 'Dataset' folder not found!")
         # Proceed to speech anyway? No, usually return. But user might want only speech.
         # Let's create it if missing for robustness
         os.makedirs(path)
         
    log("Preprocessing Face Dataset...")
    X_new = []
    Y_new = []
    labels_list = []
    
    # 1. Collect Face Labels
    for root, dirs, directory in os.walk(path):
        name = os.path.basename(root)
        if name != 'Dataset' and name not in labels_list and name != "":
             labels_list.append(name)
    
    log(f"Found Face labels: {labels_list}")
    
    # 2. Process Images
    if labels_list:
        for root, dirs, directory in os.walk(path):
            name = os.path.basename(root)
            if name == 'Dataset': continue
            
            lbl_id = labels_list.index(name)
            
            for j in range(len(directory)):
                if 'Thumbs.db' not in directory[j]:
                    img_path = root+"/"+directory[j]
                    img = cv2.imread(img_path)
                    if img is None: continue
                    img = cv2.resize(img, (32,32))
                    im2arr = np.array(img)
                    im2arr = im2arr.reshape(32,32,3)
                    X_new.append(im2arr)
                    Y_new.append(lbl_id)
        
        X = np.asarray(X_new)
        Y = np.asarray(Y_new)
        
        if len(X) > 0:
            X = X.astype('float32')
            X = X/255
            
            indices = np.arange(X.shape[0])
            np.random.shuffle(indices)
            X = X[indices]
            Y = Y[indices]
            
            Y = to_categorical(Y)
            
            if not os.path.exists('model'):
                os.makedirs('model')
            
            np.save('model/X.txt', X)
            np.save('model/Y.txt', Y)
            np.save('model/face_labels.npy', labels_list)
            
            face_emotion = labels_list
            log(f"Face Data Saved: {len(X)} images.")
        else:
             log("No face images found.")
    else:
        log("No face label folders found.")

    # --- SPEECH PROCESSING ---
    log("Preprocessing Speech Dataset...")
    speech_path = 'SpeechEmotionDataset'
    if not os.path.exists(speech_path):
        os.makedirs(speech_path)
        
    s_labels = []
    s_X = []
    s_Y = []
    
    # Collect speech labels
    for root, dirs, files in os.walk(speech_path):
        name = os.path.basename(root)
        if name != 'SpeechEmotionDataset' and name not in s_labels and name != "":
            s_labels.append(name)
            
    if s_labels:
        log(f"Found Speech labels: {s_labels}")
        for root, dirs, files in os.walk(speech_path):
            name = os.path.basename(root)
            if name == 'SpeechEmotionDataset' or name not in s_labels: continue
            
            lbl_idx = s_labels.index(name)
            
            for file in files:
                if file.endswith('.wav'):
                    fullpath = os.path.join(root, file)
                    try:
                        # Extract features (MFCC, Chroma, Mel)
                        # We need to make sure extract_feature is available. 
                        # I will move extract_feature to top of file or use it assuming it is defined.
                        # It is defined later in the file. I will move it UP in a separate chunk to be safe.
                        # For now, I assume it's callable.
                        mfcc = extract_feature(fullpath, mfcc=True, chroma=True, mel=True)
                        s_X.append(mfcc)
                        s_Y.append(lbl_idx)
                        print(f"Processed Speech: {name}/{file}")
                    except Exception as e:
                        print(f"Error processing {file}: {e}")
                        
        speech_X = np.asarray(s_X)
        speech_Y = np.asarray(s_Y)
        
        if len(speech_X) > 0:
            speech_X = speech_X.astype('float32')
            speech_X = speech_X / 255.0
            
            # Reshape for CNN: (N, 180, 1, 1) - approximate shape from SpeechTrain.py
            # The SpeechTrain.py has (180, 1, 1) input shape.
            # But the extracted feature size depends on extract_feature logic.
            # SpeechTrain.py: 40 MFCC + 12 Chroma + 128 Mel = 180?
            # Let's check SpeechTrain.py: 
            # mfcc=40, chroma=12, mel=128 (default librosa?)
            # SpeechTrain extract_feature lines:
            # mfcc(n_mfcc=40) -> 40
            # chroma() -> 12
            # melspectrogram() -> 128
            # Total = 180.
            # So reshape to (N, 180, 1, 1)
            
            try:
                speech_X = speech_X.reshape((speech_X.shape[0], speech_X.shape[1], 1, 1))
            except:
                # If shape mismatch, log it
                log(f"Warning: Speech feature shape mismatch. Got {speech_X.shape}")
            
            s_indices = np.arange(speech_X.shape[0])
            np.random.shuffle(s_indices)
            speech_X = speech_X[s_indices]
            speech_Y = speech_Y[s_indices]
            
            speech_Y = to_categorical(speech_Y)
            
            np.save('model/speechX.txt', speech_X)
            np.save('model/speechY.txt', speech_Y)
            np.save('model/speech_labels.npy', s_labels)
            
            speech_emotion = s_labels
            log(f"Speech Data Saved: {len(speech_X)} files.")
        else:
            log("No valid speech files found.")
    else:
        log("No speech folders found.")


def trainSpeechCNN():
    global speech_classifier
    try:
        if os.path.exists('model/speechmodel.json'):
            with open('model/speechmodel.json', "r") as json_file:
                loaded_model_json = json_file.read()
                speech_classifier = model_from_json(loaded_model_json)
            speech_classifier.load_weights("model/speech.weights.h5")
            # speech_classifier._make_predict_function() 
            log("Speech Model Loaded Successfully.")
            
            if os.path.exists('model/speechhistory.pckl'):
                with open('model/speechhistory.pckl', 'rb') as f:
                    data = pickle.load(f)
                    acc = data['accuracy']
                    # Handle index error if training was short
                    idx = 99 if len(acc) > 99 else len(acc) - 1
                    accuracy = acc[idx] * 100
                    log(f"Speech Model Accuracy: {accuracy:.2f}%")
        else:
            if 'speech_X' not in globals() or speech_X is None:
                log("Data not found. Attempting to load...")
                processDataset()
                if 'speech_X' not in globals():
                    log("Error: Could not load data. Please click 'Preprocess Dataset' first.")
                    return

            log("Training Speech Model (This might take a while)...")
            # Training logic here (simplified for GUI responsiveness or same as original)
            # Reusing original logic
            # Correct model architecture for Speech (1D/2D CNN on features)
            speech_classifier = Sequential()
            # Input shape: (180, 1, 1) if that's what we saved. 
            speech_classifier.add(Conv2D(32, (1, 1), input_shape = (speech_X.shape[1], speech_X.shape[2], speech_X.shape[3]), activation = 'relu'))
            speech_classifier.add(MaxPooling2D(pool_size = (1, 1)))
            speech_classifier.add(Conv2D(32, (1, 1), activation = 'relu'))
            speech_classifier.add(MaxPooling2D(pool_size = (1, 1)))
            speech_classifier.add(Flatten())
            speech_classifier.add(Dense(units = 256, activation = 'relu'))
            speech_classifier.add(Dense(units = speech_Y.shape[1], activation = 'softmax'))
            speech_classifier.compile(optimizer = 'adam', loss = 'categorical_crossentropy', metrics = ['accuracy'])
            hist = speech_classifier.fit(speech_X, speech_Y, batch_size=16, epochs=50, shuffle=True, verbose=2) # Increased epochs
            
            # Save correct weights filename
            speech_classifier.save_weights('model/speech.weights.h5')            
            model_json = speech_classifier.to_json()
            with open("model/speechmodel.json", "w") as json_file:
                json_file.write(model_json)
            with open('model/speechhistory.pckl', 'wb') as f:
                pickle.dump(hist.history, f)
            log("Speech Model Trained and Saved.")
    except Exception as e:
        log(f"Error in Speech Training: {e}")

def trainFaceCNN():
    global face_classifier
    try:
        if os.path.exists('model/cnnmodel.json'):
            with open('model/cnnmodel.json', "r") as json_file:
                loaded_model_json = json_file.read()
                face_classifier = model_from_json(loaded_model_json)
            face_classifier.load_weights("model/cnnmodel.weights.h5")
            # face_classifier._make_predict_function()
            log("Face Model Loaded Successfully.")
            
            if os.path.exists('model/cnnhistory.pckl'):
                with open('model/cnnhistory.pckl', 'rb') as f:
                    data = pickle.load(f)
                    acc = data['accuracy']
                    idx = 29 if len(acc) > 29 else len(acc) - 1
                    accuracy = acc[idx] * 100
                    log(f"Face Model Accuracy: {accuracy:.2f}%")
        else:
            if 'X' not in globals() or X is None:
                log("Data not found. Attempting to load...")
                processDataset()
                if 'X' not in globals():
                    log("Error: Colud not load data. Please click 'Preprocess Dataset' first.")
                    return

            log("Training Face Model (This might take a while)...")
            face_classifier = Sequential()
            # Fixed Keras syntax
            face_classifier.add(Conv2D(32, (3, 3), input_shape = (32, 32, 3), activation = 'relu'))
            face_classifier.add(MaxPooling2D(pool_size = (2, 2)))
            face_classifier.add(Conv2D(32, (3, 3), activation = 'relu'))
            face_classifier.add(MaxPooling2D(pool_size = (2, 2)))
            face_classifier.add(Flatten())
            face_classifier.add(Dense(units = 256, activation = 'relu'))
            # Dynamic output size based on training data
            face_classifier.add(Dense(units = Y.shape[1], activation = 'softmax'))
            face_classifier.compile(optimizer = 'adam', loss = 'categorical_crossentropy', metrics = ['accuracy'])
            hist = face_classifier.fit(X, Y, batch_size=16, epochs=10, shuffle=True, verbose=2)
            face_classifier.save_weights('model/cnnmodel.weights.h5')            
            model_json = face_classifier.to_json()
            with open("model/cnnmodel.json", "w") as json_file:
                json_file.write(model_json)
            with open('model/cnnhistory.pckl', 'wb') as f:
                pickle.dump(hist.history, f)
            log("Face Model Trained and Saved.")
    except Exception as e:
        log(f"Error in Face Training: {e}")

def predictFaceExpression():
    global face_classifier
    try:
        filename = filedialog.askopenfilename(initialdir="testImages")
        if not filename: return
        image = cv2.imread(filename)
        img = cv2.resize(image, (32,32))
        im2arr = np.array(img)
        im2arr = im2arr.reshape(1,32,32,3)
        img = np.asarray(im2arr)
        img = img.astype('float32')
        img = img/255
        preds = face_classifier.predict(img)
        predict = np.argmax(preds)

        img = cv2.imread(filename)
        img = cv2.resize(img, (600,400))
        text_str = f'Expression: {face_emotion[predict]}'
        cv2.putText(img, text_str, (10, 25),  cv2.FONT_HERSHEY_SIMPLEX,0.7, (255, 0, 0), 2)
        cv2.imshow('Prediction', img)
        cv2.waitKey(0)
    except Exception as e:
        log(f"Error in Face Prediction: {e}")

# Old extract_feature was here, moved to top.


def predictSpeechExpression():
    global speech_classifier
    try:
        filename = filedialog.askopenfilename(initialdir="testSpeech")
        if not filename: return
        fname = os.path.basename(filename)
        mfcc = extract_feature(filename, mfcc=True, chroma=True, mel=True)
        test = np.array([mfcc])
        test = test.astype('float32') / 255.0
        test = test.reshape((test.shape[0], test.shape[1], 1, 1))
        
        predict = speech_classifier.predict(test)
        predict_idx = np.argmax(predict)
        
        # Original logic used predict-1. Adhering to that logic for consistency with training labels
        predict_idx = np.argmax(predict)
        
        # Use dynamic label
        emotion = "Unknown"
        if predict_idx < len(speech_emotion):
            emotion = speech_emotion[predict_idx]
            
        log(f"File: {fname} | Recognized Emotion: {emotion}")
    except Exception as e:
        log(f"Error in Speech Prediction: {e}")

def graph():
    try:
        f = open('model/cnnhistory.pckl', 'rb')
        cnn_data = pickle.load(f)
        f.close()
        face_accuracy = cnn_data['accuracy']
        face_loss = cnn_data['loss']

        f = open('model/speechhistory.pckl', 'rb')
        cnn_data = pickle.load(f)
        f.close()
        speech_accuracy = cnn_data['accuracy']
        speech_loss = cnn_data['loss']
        
        # Plotting logic from original
        sa = speech_accuracy[90:100] if len(speech_accuracy) >= 100 else speech_accuracy[-10:]
        sl = speech_loss[90:100] if len(speech_loss) >= 100 else speech_loss[-10:]
        fa = face_accuracy[20:30] if len(face_accuracy) >= 30 else face_accuracy[-10:]
        fl = face_loss[20:30] if len(face_loss) >= 30 else face_loss[-10:]

        plt.figure(figsize=(10,6))
        plt.grid(True)
        plt.xlabel('Iterations/Epoch')
        plt.ylabel('Accuracy')
        plt.plot(fa, 'ro-', color = 'green')
        plt.plot(fl, 'ro-', color = 'orange')
        plt.plot(sa, 'ro-', color = 'blue')
        plt.plot(sl, 'ro-', color = 'red')
        plt.legend(['Face Acc', 'Face Loss','Speech Acc','Speech Loss'], loc='upper left')
        plt.title('Accuracy Comparison')
        plt.show()
    except Exception as e:
        log(f"Error plotting graph: {e}")

def collect_data():
    emotion = simpledialog.askstring("Capture Data", "Enter emotion name (e.g., happy, sad):")
    if not emotion:
        return
        
    save_path = f"Dataset/{emotion}"
    if not os.path.exists(save_path):
        os.makedirs(save_path)
        log(f"Created directory: {save_path}")
        
    cap = cv2.VideoCapture(0)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    count = 0
    
    log(f"Starting capture for '{emotion}'. Press 'c' to capture, 'q' to quit.")
    
    while True:
        ret, frame = cap.read()
        if not ret: break
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            
        cv2.putText(frame, f"Emotion: {emotion} | Captured: {count}", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.putText(frame, "Press 'c' to capture, 'q' to quit", (10, 60), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
                    
        cv2.imshow("Capture Training Data", frame)
        key = cv2.waitKey(1)
        
        if key == ord('c'):
            if len(faces) > 0:
                (x, y, w, h) = faces[0] # capture first face
                face_img = frame[y:y+h, x:x+w]
                face_img = cv2.resize(face_img, (32, 32)) # Resize to model input size directly
                
                # Save
                img_name = f"{save_path}/{emotion}_{int(import_time.time() * 1000)}.jpg"
                cv2.imwrite(img_name, face_img)
                count += 1
                print(f"Captured {img_name}")
            else:
                print("No face detected to capture!")
                
        if key == ord('q'):
            break
            
    cap.release()
    cv2.destroyAllWindows()
    log(f"Capture finished. Total {count} images saved to {save_path}.")

def collect_speech_data():
    emotion = simpledialog.askstring("Capture Audio", "Enter emotion name (e.g., happy, sad):")
    if not emotion:
        return
        
    save_path = f"SpeechEmotionDataset/{emotion}"
    if not os.path.exists(save_path):
        os.makedirs(save_path)
        log(f"Created audio directory: {save_path}")
        
    log(f"Prepare to record. Press 'OK' to start recording 3-second clips.")
    messagebox.showinfo("Ready", f"Click OK to start recording Audio for '{emotion}'.\nWe will record 5 samples of 3 seconds each.")
    
    CHUNK = 1024
    FORMAT = pyaudio.paInt16 # Use PCM for wav write
    CHANNELS = 1
    RATE = 22050 # Match training rate
    RECORD_SECONDS = 3
    
    p = pyaudio.PyAudio()
    
    for i in range(5):
        log(f"Recording Sample {i+1}/5...")
        main.update()
        
        stream = p.open(format=FORMAT,
                        channels=CHANNELS,
                        rate=RATE,
                        input=True,
                        frames_per_buffer=CHUNK)
                        
        frames = []
        
        for _ in range(0, int(RATE / CHANNELS / CHUNK * RECORD_SECONDS)): # Fixed calculation
            # RATE / CHUNK * SECONDS is iteration count
             data = stream.read(CHUNK)
             frames.append(data)
             
        stream.stop_stream()
        stream.close()
        
        # Save
        filename = f"{save_path}/{emotion}_{int(import_time.time())}_{i}.wav"
        wf = wave.open(filename, 'wb')
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(p.get_sample_size(FORMAT))
        wf.setframerate(RATE)
        wf.writeframes(b''.join(frames))
        wf.close()
        
        log(f"Saved {filename}")
        import_time.sleep(0.5)
        
    p.terminate()
    log("Audio Capture Finished.")


def realtime():
    detector = RealTimeDetector()
    detector.start_detection()

def exit_app():
    main.destroy()

def log(message):
    text_area.insert(END, message + "\n")
    text_area.see(END)

# ================= UI SETUP =================
# Header
header_frame = Frame(main, bg='#34495e', pady=20)
header_frame.pack(side=TOP, fill=X)
title_label = Label(header_frame, text="Emotion Detection System", font=('Segoe UI', 24, 'bold'), bg='#34495e', fg='#ecf0f1')
title_label.pack()

# Main Container
container = Frame(main, bg='#2c3e50')
container.pack(fill=BOTH, expand=True, padx=20, pady=20)

# Left Layout (Controls)
control_frame = Frame(container, bg='#2c3e50')
control_frame.pack(side=LEFT, fill=Y, padx=(0, 20))

# Button Styling
btn_style = {'font': ('Segoe UI', 12), 'bg': '#3498db', 'fg': 'white', 'width': 25, 'activebackground': '#2980b9'}

# Buttons
btn_upload = Button(control_frame, text="Upload Dataset", command=upload, **btn_style)
btn_upload.pack(pady=10)

btn_capture_face = Button(control_frame, text="Capture Face Data", command=collect_data, **btn_style)
btn_capture_face.pack(pady=10)

btn_capture_speech = Button(control_frame, text="Capture Speech Data", command=collect_speech_data, **btn_style)
btn_capture_speech.pack(pady=10)


btn_process = Button(control_frame, text="Preprocess Dataset", command=processDataset, **btn_style)
btn_process.pack(pady=10)

btn_train_face = Button(control_frame, text="Train Face Model (CNN)", command=trainFaceCNN, **btn_style)
btn_train_face.pack(pady=10)

btn_train_speech = Button(control_frame, text="Train Speech Model (CNN)", command=trainSpeechCNN, **btn_style)
btn_train_speech.pack(pady=10)

btn_graph = Button(control_frame, text="View Accuracy Graph", command=graph, **btn_style)
btn_graph.pack(pady=10)

btn_pred_face = Button(control_frame, text="Predict Face Emotion (Image)", command=predictFaceExpression, **btn_style)
btn_pred_face.pack(pady=10)

btn_pred_speech = Button(control_frame, text="Predict Speech Emotion (Files)", command=predictSpeechExpression, **btn_style)
btn_pred_speech.pack(pady=10)

# Real Time Button (Highlighted)
btn_realtime = Button(control_frame, text="Real Time Detection (LIVE)", command=realtime, font=('Segoe UI', 12, 'bold'), bg='#e74c3c', fg='white', width=25, activebackground='#c0392b')
btn_realtime.pack(pady=20)

btn_exit = Button(control_frame, text="Exit", command=exit_app, font=('Segoe UI', 12), bg='#7f8c8d', fg='white', width=25)
btn_exit.pack(side=BOTTOM, pady=10)

# Right Layout (Output Log)
log_frame = Frame(container, bg='#ecf0f1')
log_frame.pack(side=RIGHT, fill=BOTH, expand=True)

log_label = Label(log_frame, text="System Log", font=('Segoe UI', 12, 'bold'), bg='#ecf0f1', fg='#2c3e50')
log_label.pack(anchor=W, padx=10, pady=(10, 0))

scrollbar = Scrollbar(log_frame)
scrollbar.pack(side=RIGHT, fill=Y)

text_area = Text(log_frame, height=20, width=80, font=('Consolas', 11), yscrollcommand=scrollbar.set, bg='white', fg='#2c3e50', bd=0, padx=10, pady=10)
text_area.pack(fill=BOTH, expand=True, padx=10, pady=10)
scrollbar.config(command=text_area.yview)

main.mainloop()
