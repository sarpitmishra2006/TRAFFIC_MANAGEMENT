\# 🚦 AI Smart Traffic Management System



An AI-powered Real-Time Traffic Monitoring and Intelligent Signal Optimization System built using YOLOv5, SORT Tracker, Flask, and Machine Learning.



This system detects, classifies, tracks, and counts vehicles using a live camera feed and dynamically adjusts traffic signal timing based on congestion levels.



---



\# 🌟 Project Highlights



✔ Real-Time Vehicle Detection  

✔ Vehicle Classification (Car, Motorcycle, Bus, Truck)  

✔ Unique ID Tracking (SORT Algorithm)  

✔ Line-Crossing Vehicle Counting  

✔ CSV Vehicle Logging  

✔ Smart Traffic Signal Timer  

✔ Congestion Level Detection  

✔ Emergency Route Override  

✔ ML-Based Route Optimization  

✔ Web-Based Dashboard  



---



\# 🧠 Technologies Used



\- Python

\- YOLOv5

\- SORT Tracker

\- OpenCV

\- Flask

\- Pandas

\- NumPy

\- PyTorch

\- Machine Learning



---



\# 📂 Project Structure

TRAFFIC\_MANAGEMENT/

│

├── app.py

├── flow\_guardian\_engine.py

├── vehicle\_log.csv

├── yolov5m.pt

├── templates/

│ └── index.html

├── static/

│ └── styles.css

├── requirements.txt

└── README.md





---



\# 🚀 HOW TO RUN THIS PROJECT (STEP-BY-STEP)



\## 🔹 1️⃣ Clone This Repository from GitHub



Open CMD and run:



git clone https://github.com/sarpitmishra2006/TRAFFIC\_MANAGEMENT.git



cd TRAFFIC\_MANAGEMENT





---



\## 🔹 2️⃣ Create Virtual Environment



python -m venv yolov5env

yolov5env\\Scripts\\activate





---



\## 🔹 3️⃣ Install Required Libraries



If requirements.txt exists:



pip install -r requirements.txt



OR install manually:



pip install torch torchvision opencv-python flask pandas numpy filterpy openpyxl



---



\## 🔹 4️⃣ Download YOLO Model Weights

curl -L -o yolov5m.pt https://github.com/ultralytics/yolov5/releases/download/v7.0/yolov5m.pt



Place it in the project root folder.



---



\## 🔹 5️⃣ Run the Application

python app.py





---



\## 🔹 6️⃣ Open in Browser



Open this in your browser:

http://127.0.0.1:5000





Camera will start automatically.



---



\# 📊 Traffic Logic



Signal timer adjusts dynamically:



| Traffic Level      | Timer Duration |

|-------------------|---------------|

| Low Traffic       | 20 seconds    |

| Moderate Traffic  | 40 seconds    |

| Heavy Traffic     | 60 seconds    |



---



\# 🚨 Emergency Override



If emergency vehicle detected:

\- Route is prioritized

\- Signal time increases

\- Other routes delayed



---



\# 📈 Output



\- Real-time bounding boxes

\- Vehicle class labeling

\- Live vehicle count

\- Signal timer display

\- CSV file generation (`vehicle\_log.csv`)



---



\# 🛠 Future Improvements



\- YOLOv8 Integration

\- ByteTrack Integration

\- Custom Traffic Dataset Training

\- Multi-Camera Support

\- Cloud Deployment

\- Edge AI Optimization



---



\# 👨‍💻 Author



\*\*Sarpit Mishra\*\*



GitHub: https://github.com/sarpitmishra2006



---



\# 📜 License



This project is developed for educational and research purposes.

