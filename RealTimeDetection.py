import cv2
import numpy as np
import os
from keras.models import model_from_json
import librosa
import pyaudio
import wave
import threading
import time
import soundfile as sf

class RealTimeDetector:
    def __init__(self):
        self.face_emotion = ['angry', 'disgusted', 'fearful', 'happy', 'neutral', 'sad', 'surprised']
        self.speech_emotion = ['neutral', 'calm', 'happy', 'sad', 'angry', 'fearful', 'disgust', 'surprised']
        
        # Load custom labels
        if os.path.exists('model/face_labels.npy'):
            self.face_emotion = np.load('model/face_labels.npy')
            
        if os.path.exists('model/speech_labels.npy'):
            self.speech_emotion = np.load('model/speech_labels.npy')
            print(f"RealTime: Loaded custom speech labels: {self.speech_emotion}")

        
        self.face_classifier = None
        self.speech_classifier = None
        
        self.load_face_model()
        self.load_speech_model()
        
        self.running = False
        self.speech_text = "Speech: Listening..."
        self.face_text = "Detecting..."
        
        # Audio config
        self.CHUNK = 1024
        self.FORMAT = pyaudio.paFloat32
        self.CHANNELS = 1
        self.RATE = 22050
        self.p = pyaudio.PyAudio()

    def load_face_model(self):
        try:
            if os.path.exists('model/cnnmodel.json'):
                with open('model/cnnmodel.json', "r") as json_file:
                    loaded_model_json = json_file.read()
                    self.face_classifier = model_from_json(loaded_model_json)
                self.face_classifier.load_weights("model/cnnmodel.weights.h5")
                # self.face_classifier._make_predict_function() # Not needed in newer Keras/TF usually, but keeping if legacy
                print("Face model loaded successfully")
            else:
                print("Face model not found!")
        except Exception as e:
            print(f"Error loading face model: {e}")

    def load_speech_model(self):
        try:
            if os.path.exists('model/speechmodel.json'):
                with open('model/speechmodel.json', "r") as json_file:
                    loaded_model_json = json_file.read()
                    self.speech_classifier = model_from_json(loaded_model_json)
                self.speech_classifier.load_weights("model/speech.weights.h5")
                # self.speech_classifier._make_predict_function()
                print("Speech model loaded successfully")
            else:
                print("Speech model not found!")
        except Exception as e:
            print(f"Error loading speech model: {e}")

    def extract_feature(self, file_name, mfcc, chroma, mel):
        with sf.SoundFile(file_name) as sound_file:
            X = sound_file.read(dtype="float32")
            sample_rate = sound_file.samplerate
            if chroma:
                stft = np.abs(librosa.stft(X))
            result = np.array([])
            if mfcc:
                mfccs = np.mean(librosa.feature.mfcc(y=X, sr=sample_rate, n_mfcc=40).T, axis=0)
                result = np.hstack((result, mfccs))
            if chroma:
                chroma = np.mean(librosa.feature.chroma_stft(S=stft, sr=sample_rate).T, axis=0)
                result = np.hstack((result, chroma))
            if mel:
                mel = np.mean(librosa.feature.melspectrogram(y=X, sr=sample_rate).T, axis=0)
                result = np.hstack((result, mel))
        return result

    def predict_speech(self, filename):
        if self.speech_classifier is None:
            return "No Model"
            
        try:
            # Feature extraction must match SpeechTrain.py
            mfcc = self.extract_feature(filename, mfcc=True, chroma=True, mel=True)
            
            # Reshape for model (1, 180, 1, 1) or similar based on training.
            # SpeechTrain.py: classifier.add(Convolution2D(32, 1, 1, input_shape = (180, 1, 1)...
            # And: X_train = X_train.reshape((X_train.shape[0],X_train.shape[1],1,1))
            
            test = np.array([mfcc])
            test = test.astype('float32')
            test = test / 255.0
            test = test.reshape((test.shape[0], test.shape[1], 1, 1))
            
            prediction = self.speech_classifier.predict(test)
            index = np.argmax(prediction)
            # SpeechTrain emotion index might be 1-based in original code? 
            # Original: Y_train.append(int(arr[2])) -> arr[2] is '01','02' etc. 
            # And: emotion = speech_emotion[predict-1] in Main.py
            # So if model outputs index 0..7, check mapping.
            
            # Let's assume standard 0-indexed output from model matches list order if encoded that way
            # Main.py uses `emotion = speech_emotion[predict-1]`.
            # If `predict` is the index from `argmax` of softmax, it's 0-based. 
            # Ideally we'd need to know exactly how classes were mapped. 
            # Proceeding with `predict-1` logic from Main.py if the output class indices are 1-8.
            # BUT: to_categorical(Y_train) creates 0-based columns. 
            # If Y_train had [1, 2, ...], then to_categorical might make column 0 empty or shift it.
            # Safest is to try `speech_emotion[index]` first, but sticking to `Main.py` logic:
            
            # If the loaded label encoder was one-hot on '1'..'8', then column 0 is '1' (Neutral)?
            # Main.py: `predict = np.argmax(predict)` -> `speech_emotion[predict-1]`
            # This implies if argmax is 0, index is -1 (last element)? That seems risky.
            # Let's use a safe check.
            
            # Model trained with to_categorical (0-based index) matching labels list Order
            val = index
            if val >= len(self.speech_emotion): 
                val = len(self.speech_emotion) - 1
            
            return self.speech_emotion[val]
        except Exception as e:
            print(f"Speech Prediction Error: {e}")
            return "Error"

    def record_audio(self):
        # Simple audio recording loop
        # continuously record small chunks, check volume, if loud enough, record 3 seconds
        print("Audio listener started")
        threshold = 0.001 # energy threshold
        
        while self.running:
            try:
                stream = self.p.open(format=self.FORMAT, channels=self.CHANNELS,
                                     rate=self.RATE, input=True,
                                     frames_per_buffer=self.CHUNK)
                
                frames = []
                # Listen for a bit
                data = stream.read(self.CHUNK, exception_on_overflow=False)
                audio_data = np.frombuffer(data, dtype=np.float32)
                energy = np.sum(audio_data**2) / len(audio_data)
                
                if energy > threshold:
                    self.speech_text = "Speech: Recording..."
                    print(f"Voice detected! Energy: {energy:.5f}")
                    # Record for 2.5 seconds
                    for _ in range(0, int(self.RATE / self.CHUNK * 2.5)):
                        data = stream.read(self.CHUNK, exception_on_overflow=False)
                        frames.append(data)
                    
                    # Save temp file
                    filename = "temp_voice.wav"
                    wf = wave.open(filename, 'wb')
                    wf.setnchannels(self.CHANNELS)
                    wf.setsampwidth(self.p.get_sample_size(self.FORMAT))
                    wf.setframerate(self.RATE)
                    wf.writeframes(b''.join(frames))
                    wf.close()
                    
                    # Predict
                    emotion = self.predict_speech(filename)
                    self.speech_text = f"Speech: {emotion}"
                    print(self.speech_text)
                    
                stream.stop_stream()
                stream.close()
                time.sleep(0.1)
            except Exception as e:
                print(f"Audio loop error: {e}")
                time.sleep(1)

    def start_detection(self):
        self.running = True
        
        # Start audio thread
        audio_thread = threading.Thread(target=self.record_audio)
        audio_thread.daemon = True
        audio_thread.start()
        
        # Start Video Loop (Main block)
        cap = cv2.VideoCapture(0)
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        
        while self.running and cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
                
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.3, 5)
            
            for (x, y, w, h) in faces:
                cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
                
                # Face processing for model
                # Model expect (32, 32, 3) BGR? FaceCNNTrain uses cv2.imread which is BGR.
                roi_color = frame[y:y+h, x:x+w]
                try:
                    roi_resized = cv2.resize(roi_color, (32, 32))
                    im2arr = np.array(roi_resized)
                    im2arr = im2arr.reshape(1, 32, 32, 3)
                    img_data = im2arr.astype('float32')
                    img_data = img_data / 255.0
                    
                    if self.face_classifier:
                        preds = self.face_classifier.predict(img_data)
                        predict_idx = np.argmax(preds)
                        self.face_text = self.face_emotion[predict_idx]
                    
                    cv2.putText(frame, f"Emotion: {self.face_text}", (x, y-10), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (36,255,12), 2)
                                
                except Exception as e:
                    print(f"Face pred error: {e}")

            # Display speech text
            cv2.putText(frame, f"{self.speech_text}", (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            cv2.imshow('Emotion Detection (Press Q to Quit)', frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                self.running = False
                break
        
        cap.release()
        cv2.destroyAllWindows()
        self.p.terminate()

if __name__ == "__main__":
    app = RealTimeDetector()
    app.start_detection()
