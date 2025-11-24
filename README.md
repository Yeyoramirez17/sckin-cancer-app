# Skin Cancer AI Assistant

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.25%2B-orange.svg)](https://streamlit.io/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.10%2B-ff6f00.svg)](https://www.tensorflow.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Skin Cancer AI Assistant** is a web application that uses a Deep Learning model to classify 7 different types of skin lesions. It also includes an interactive chatbot powered by Google's Gemini to help users understand the results and answer questions about skin cancer.

This project was developed as part of an Artificial Intelligence course and is intended for educational purposes only.

## 📋 Features

-   **Image-Based Classification**: Upload a dermatoscopic image of a skin lesion and get a prediction of its type.
-   **7 Lesion Types**: The model can classify the following 7 types of skin lesions:
    1.  Actinic keratoses (AK)
    2.  Basal cell carcinoma (BCC)
    3.  Benign keratosis-like lesions (BKL)
    4.  Dermatofibroma (DF)
    5.  Melanoma (MEL)
    6.  Melanocytic nevi (NV)
    7.  Vascular lesions (VASC)
-   **Interactive Chatbot**: Ask questions about the prediction, skin cancer, prevention, and more. The chatbot is powered by Google's Gemini.
-   **Detailed Analysis**: View the prediction confidence, probability distribution, and detailed information about the predicted lesion type.
-   **Training Statistics**: Explore the model's architecture, performance metrics, and training history.
-   **User-Friendly Interface**: Built with Streamlit for an intuitive and easy-to-use experience.

## 📚 Dataset: HAM10000

The model was trained on the **HAM10000 ("Human Against Machine with 10000 training images")** dataset, which is a collection of 10,015 dermatoscopic images of common pigmented skin lesions.

-   **10,015** high-quality images
-   **7** different types of skin lesions
-   Images from multiple sources and equipment
-   Validated by expert dermatologists

## 🤖 Model

The classification model is a **Convolutional Neural Network (CNN)** built with TensorFlow and Keras.

### Architecture

```
Input (75x100x3)
   ↓
Conv2D(32) → Conv2D(32) → MaxPool → Dropout(0.25)
   ↓
Conv2D(64) → Conv2D(64) → MaxPool → Dropout(0.40)
   ↓
Flatten → Dense(128) → Dropout(0.5)
   ↓
Dense(7, softmax)
```

-   **Optimizer**: Adam
-   **Loss Function**: Categorical Crossentropy
-   **Accuracy**: ~77%

## 🛠️ Technologies Used

-   **Python 3.9+**
-   **Streamlit**: For the web application interface.
-   **TensorFlow / Keras**: For building and training the CNN model.
-   **Plotly**: For interactive visualizations.
-   **NumPy / Pandas**: For data manipulation.
-   **Pillow**: For image processing.
-   **Google Gemini**: For the AI chatbot.

## 🚀 Installation

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/your-username/skin-cancer-ai-assistant.git
    cd skin-cancer-ai-assistant
    ```

2.  **Create and activate a virtual environment:**
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
    ```

3.  **Install the required dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

4.  **Set up your Gemini API key:**
    -   Create a `.env` file in the root directory.
    -   Add your Gemini API key to the `.env` file:
        ```
        API_KEY="YOUR_GEMINI_API_KEY"
        ```

## ▶️ Usage

To run the application, use the following command:

```bash
streamlit run app.py
```

The application will open in your web browser. You can then upload an image of a skin lesion to get a classification and interact with the chatbot.

## ⚠️ Disclaimer

This application is for **educational and informational purposes only**. It is **not a substitute for professional medical advice, diagnosis, or treatment**.

-   **Do not** use this application for self-diagnosis.
-   The model's accuracy is **not 100%** and it can make mistakes.
-   Always consult with a qualified healthcare professional for any health concerns or before making any decisions related to your health.

## 📄 License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
