# 🎵 Rabindra Sangeet Parjaay Classifier

## 📌 About the Project

Rabindra Sangeet Parjaay Classifier is a web-based project that uses Machine Learning and Natural Language Processing (NLP) to analyze Bengali song lyrics.

The project performs two main tasks:

1. **Song Detection:** Checks whether a song is Rabindra Sangeet or Non-Tagore.
2. **Song Classification:** Identifies the category (Parjaay) of a Rabindra Sangeet song.

The four categories are:
- Puja
- Prakriti
- Prem
- Bichitra

The website also provides a song library, lyrics search, song comparison, quiz and model performance report.

**Note:** This is a machine learning project for educational purposes. Its predictions are not always correct.

---

## ✨ Features

| Feature | Description |
|---|---|
| Classify | Enter Bengali lyrics and predict their category. |
| Library | Browse and search the collection of 610 songs. |
| Explore | Find lyrics, explore words and view song statistics. |
| Compare | Compare two songs and check their similarities. |
| Quiz | Play a quiz and compare your answers with the model. |
| Batch | Upload a CSV file to classify multiple songs together. |
| Detector | Check whether a song is Tagore or Non-Tagore. |
| Model Report | View model accuracy and performance. |
| About | Learn about the four song categories. |

**Additional features:** Dark mode, mobile-friendly design, Bengali font support and API support.

---

## ⚙️ Technologies Used

**Frontend**
- HTML
- CSS
- JavaScript

**Backend**
- Python
- Flask

**Machine Learning**
- TF-IDF (Text Feature Extraction)
- Linear SVM
- Logistic Regression
- Natural Language Processing (NLP)

**Tools**
- Google Colab
- Visual Studio Code
- GitHub

---

## 🧠 How Does the Project Work?

The project uses two steps to analyze a song.

**Step 1: Song Detection**

First, the detector checks whether the given song belongs to Rabindra Sangeet.

It can identify:
- Tagore Song
- Non-Tagore Song

**Step 2: Song Classification**

If the song is identified as Rabindra Sangeet, the second model predicts its category.

It can predict:
- Puja
- Prakriti
- Prem
- Bichitra

### Simple Workflow

```text
       Enter Bengali Lyrics
                |
                v
          Text Cleaning
                |
                v
        Tagore Song Detector
                |
          +-----+------+
          |            |
          v            v
       Tagore      Non-Tagore
          |
          v
     Category Model
          |
     +----+----+-------+
     |    |    |       |
     v    v    v       v
   Puja Prakriti Prem Bichitra
```

If a song is detected as Non-Tagore, the website displays a warning instead of presenting an unreliable category prediction.

---

## 📊 Dataset Information

The main dataset contains **610 Rabindra Sangeet songs**.

The dataset is divided into:
- 488 training songs
- 122 testing songs

The songs are divided into four categories:

| Category | Number of Songs |
|---|---:|
| Puja | 242 |
| Prakriti | 184 |
| Prem | 127 |
| Bichitra | 57 |
| **Total** | **610** |

**Important:** The main Excel dataset is not included in the project. You need to place it inside the `data` folder.

Dataset filename:

`Rabindra_Sangeet_Dataset_MODIFIED_over40.xlsx`

---

## 🚀 Installation and Setup

Follow these steps to run the project on your computer.

### Requirements

- Python 3.12, 3.13 or 3.14
- Visual Studio Code
- Internet connection
- Approximately 2–3 GB free disk space

### Step 1: Download the Project

Clone the GitHub repository:

```bash
git clone https://github.com/AishiGhosh2006/Rabindra-Sangeet-Detection.git
```

Open the downloaded project folder in VS Code.

### Step 2: Add the Dataset

Place your Excel dataset inside the `data` folder.

### Step 3: Create a Virtual Environment

Open the VS Code terminal and run:

```bash
python -m venv venv
```

### Step 4: Activate the Environment

For Windows:

```bash
venv\Scripts\activate
```

### Step 5: Install Required Libraries

```bash
pip install -r requirements.txt
```

### Step 6: Train the Models

Train the main category classification model:

```bash
python train_model.py
```

Train the optional Tagore detector:

```bash
python train_detector.py
```

### Step 7: Run the Website

```bash
python app.py
```

Open your browser and visit:

`http://127.0.0.1:5000`

Your website is now running locally!

**Note:** If you already have a trained model file from Google Colab, place it in the `model` folder and follow the instructions about the scikit-learn version in the original training setup.

---

## 📁 Project Folder Structure

```text
rabindrasangeet-site/
│
├── app.py
├── detector.py
├── train_model.py
├── train_detector.py
├── textutil.py
├── requirements.txt
├── run.bat
│
├── colab/
│   └── model_training.ipynb
│
├── data/
│   ├── metrics.json
│   └── detector/
│
├── model/
│   ├── rabindrasangeet_model.joblib
│   └── tagore_detector.joblib
│
├── static/
│   ├── style.css
│   └── result.js
│
└── templates/
    ├── index.html
    ├── classify.html
    ├── library.html
    ├── explore.html
    ├── compare.html
    ├── quiz.html
    ├── batch.html
    ├── detector.html
    ├── report.html
    └── about.html
```

---

## 🎯 Training the Tagore / Non-Tagore Detector

The detector is optional. The website can also work as a normal Rabindra Sangeet category classifier without it.

You can train the detector directly from the website.

### Steps

1. Open the Detector page.
2. Download the CSV or Excel template.
3. Add Non-Tagore song information.
4. Upload the completed file.
5. Click **Upload and Train**.
6. Wait for the training process to finish.

### Dataset Format

Your file must contain these three columns:

| title | lyrics | type |
|---|---|---|
| Song 1 | Bengali song lyrics | non_tagore |
| Song 2 | Bengali song lyrics | non_tagore |
| Song 3 | Bengali song lyrics | non_tagore |

The `title` column is optional, but `lyrics` and `type` are required.

**Dataset requirements:**
- Minimum 30 Non-Tagore songs.
- 150 or more songs are recommended.
- Include songs from different composers and styles.
- Examples: Nazrul Geeti, Bengali folk songs and modern Bengali songs.

The main dataset is automatically treated as Tagore songs.

---

## 📈 Model Performance

The main category classification model was tested on 122 songs.

| Performance Measure | Result |
|---|---:|
| Training songs | 488 |
| Testing songs | 122 |
| Test Accuracy | 55.7% |
| Cross-validation Accuracy | 61.4% |
| Macro F1-score | 0.43 |

### Category-wise Performance

| Category | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Puja | 0.57 | 0.73 | 0.64 |
| Prakriti | 0.68 | 0.68 | 0.68 |
| Prem | 0.35 | 0.24 | 0.29 |
| Bichitra | 0.20 | 0.09 | 0.13 |

**What does this mean?**

- The model performs better for Puja and Prakriti.
- It needs improvement for Prem and Bichitra.
- The accuracy can improve with more training data and better features.

---

## ⚠️ Limitations

- The model only predicts four Rabindra Sangeet categories.
- The category prediction is not always correct.
- The model performs poorly on some Prem and Bichitra songs.
- Without the optional detector, even Non-Tagore lyrics may receive a category.
- Similarity scores are based on matching words, not the actual meaning of songs.
- More songs and better training data are needed to improve performance.

---

## 🌐 Future Improvements

- Improve model accuracy.
- Add more Bengali song datasets.
- Improve Non-Tagore song detection.
- Add audio-based song recognition.
- Support more Bengali music categories.
- Deploy the website online.

---

## 👩‍💻 Developed By

**Aishi Ghosh**

Computer Science and Engineering

GitHub: https://github.com/AishiGhosh2006

---

⭐ If you like this project, please give the repository a star!