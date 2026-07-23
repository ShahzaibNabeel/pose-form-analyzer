\# Real-Time Pose \& Form Analyzer 🏋️‍♂️



A computer vision application built with \*\*YOLOv8-Pose\*\* and \*\*OpenCV\*\* that tracks workout exercises in real time, evaluates posture and rep depth using joint trigonometry, and logs session performance analytics.



\## Features

\- \*\*Multi-Exercise Support:\*\* State-machine logic for tracking \*\*High Knees\*\* and \*\*Squats\*\*.

\- \*\*Real-Time Form Assessment:\*\* Calculates joint angles via vector trigonometry to provide live visual feedback.

\- \*\*Noise Filtering:\*\* Confidence score thresholds (`conf > 0.5`) to eliminate false counts from occluded keypoints.

\- \*\*Custom Skeleton Overlay:\*\* Renders clean, color-coded visual feedback (Green = Good Form, Red = Form Warning).

\- \*\*Session Data Persistence:\*\* Automatically logs workout statistics (valid reps, bad reps, accuracy rate) to structured JSON files.



\## Tech Stack

\- \*\*Language:\*\* Python 3.10+

\- \*\*Computer Vision:\*\* OpenCV, Ultralytics YOLOv8

\- \*\*Data Math:\*\* NumPy

\- \*\*Persistence:\*\* JSON



\## How to Run



1\. \*\*Clone the repository:\*\*

&#x20;  ```bash

&#x20;  git clone \[https://github.com/YOUR\_USERNAME/pose-form-analyzer.git](https://github.com/YOUR\_USERNAME/pose-form-analyzer.git)

&#x20;  cd pose-form-analyzer

\*1.Install dependencies:

\*pip install -r requirements.txt

\*2.Run the application:

\*python main.py

\*### Terminal Commands to Push to GitHub



Once you create a new empty repository on \[GitHub](https://github.com), run these commands inside your project terminal:



```bash

git init

git add .

git commit -m "Initial commit: Complete Pose \& Form Analyzer with multi-exercise state machine and JSON logging"

git branch -M main

git remote add origin https://github.com/YOUR\_USERNAME/pose-form-analyzer.git

git push -u origin main

