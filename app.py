"""
Aplicación Streamlit para Clasificación de Cáncer de Piel
Usando CNN entrenada con el dataset HAM10000

Autor: @Yeyo
Fecha: Noviembre 2025
"""

import streamlit as st
import tensorflow as tf
from tensorflow.keras.models import load_model
from PIL import Image
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import json
import os
from datetime import datetime

import google.generativeai as genai
from dotenv import load_dotenv
load_dotenv()

# ============================================================================
# CONFIGURACIÓN DE GEMINI
# ============================================================================

GEMINI_API_KEY = os.environ.get("API_KEY")

# Configurar Gemini
genai.configure(api_key=GEMINI_API_KEY)

# Crear modelo
gemini_model = genai.GenerativeModel('gemini-2.5-flash')

# ============================================================================
# CHATBOT CON GEMINI
# ============================================================================

def get_chatbot_response_gemini(question, prediction_data=None):
    """
    Chatbot inteligente usando Gemini de Google
    """
    
    # Construir contexto del sistema
    system_context = """
Eres un asistente médico especializado en dermatología y análisis de cáncer de piel.
Tu rol es ayudar a usuarios a entender diagnósticos de lesiones cutáneas generados por un modelo de Deep Learning.

INFORMACIÓN DEL SISTEMA:
- Modelo: CNN entrenado con dataset HAM10000
- Precisión: ~75%
- Clasifica 7 tipos de lesiones cutáneas
- NO es un diagnóstico médico definitivo

TIPOS DE LESIONES:
1. Actinic keratoses (AK): Pre-cancerosas, causadas por sol
2. Basal cell carcinoma (BCC): Cáncer común, crecimiento lento
3. Benign keratosis-like lesions (BKL): Benignas, parecen cáncer
4. Dermatofibroma (DF): Tumor benigno de tejido conectivo
5. Melanoma (MEL): El más peligroso, requiere atención urgente
6. Melanocytic nevi (NV): Lunares comunes, benignos
7. Vascular lesions (VASC): Relacionadas con vasos sanguíneos

REGLAS IMPORTANTES:
- SIEMPRE recomienda consultar a un dermatólogo
- Sé empático y claro
- Explica en términos sencillos
- Si no sabes algo, admítelo
- No hagas diagnósticos médicos definitivos
"""
    
    # Agregar información de la predicción actual si existe
    if prediction_data:
        pred_class = prediction_data['predicted_class']
        confidence = prediction_data['confidence']
        lesion_name = LESION_TYPES[pred_class]
        
        prediction_context = f"""
PREDICCIÓN ACTUAL DEL USUARIO:
- Tipo detectado: {lesion_name}
- Confianza: {confidence*100:.1f}%
- Descripción: {LESION_DESCRIPTIONS[pred_class]}
- Detalles: {LESION_DETAILS[pred_class]}
"""
        system_context += "\n" + prediction_context
    
    # Construir el prompt completo
    full_prompt = f"""{system_context}

PREGUNTA DEL USUARIO:
{question}

INSTRUCCIONES:
- Responde de forma clara, empática y profesional
- Usa emojis apropiados (🔬, ⚠️, ✅, 💡, etc.)
- Si hablas de la predicción actual, refiérete específicamente a ella
- Estructura tu respuesta con títulos y listas cuando sea apropiado
- Limita tu respuesta a 300 palabras máximo
"""
    
    try:
        # Llamar a Gemini
        response = gemini_model.generate_content(full_prompt)
        return response.text
        
    except Exception as e:
        return f"""
❌ **Error al conectar con el asistente IA:**

{str(e)}

**Intenta:**
- Verificar tu API key de Gemini
- Reformular tu pregunta
- Consultar las preguntas frecuentes en el sidebar

**Preguntas rápidas que puedo responder:**
- "¿Qué es el melanoma?"
- "¿Cómo prevenir cáncer de piel?"
- "Explícame esta predicción"
- "¿Qué tan preciso es el modelo?"
"""
    
# ============================================================================
# CONFIGURACIÓN DE LA PÁGINA
# ============================================================================

st.set_page_config(
    page_title="Skin Cancer AI Assistant",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================================
# CONSTANTES
# ============================================================================

LESION_TYPES = {
    0: 'Actinic keratoses',
    1: 'Basal cell carcinoma',
    2: 'Benign keratosis-like lesions',
    3: 'Dermatofibroma',
    4: 'Melanoma',
    5: 'Melanocytic nevi',
    6: 'Vascular lesions'
}

LESION_DESCRIPTIONS = {
    0: "Manchas ásperas y escamosas causadas por daño solar. Pre-cancerosas.",
    1: "Tipo de cáncer de piel que se desarrolla en las células basales.",
    2: "Lesiones benignas que pueden parecer cáncer pero no lo son.",
    3: "Tumor benigno de tejido conectivo en la piel.",
    4: "⚠️ Tipo más peligroso de cáncer de piel. Requiere atención urgente.",
    5: "Lunares comunes, generalmente benignos.",
    6: "Lesiones relacionadas con vasos sanguíneos, generalmente benignas."
}

LESION_DETAILS = {
    0: {
        "nombre_corto": "AK",
        "prevalencia": "Muy común en adultos >50 años",
        "tratamiento": "Crioterapia, cremas tópicas, terapia fotodinámica",
        "pronostico": "Excelente con tratamiento temprano",
        "riesgo": "Bajo (puede evolucionar a cáncer)"
    },
    1: {
        "nombre_corto": "BCC",
        "prevalencia": "Cáncer de piel más común",
        "tratamiento": "Cirugía, Mohs, crioterapia",
        "pronostico": "Excelente (rara vez hace metástasis)",
        "riesgo": "Moderado"
    },
    2: {
        "nombre_corto": "BKL",
        "prevalencia": "Común en adultos",
        "tratamiento": "Generalmente no requiere tratamiento",
        "pronostico": "Excelente (benigno)",
        "riesgo": "Muy bajo"
    },
    3: {
        "nombre_corto": "DF",
        "prevalencia": "Raro",
        "tratamiento": "Observación o extirpación quirúrgica",
        "pronostico": "Excelente (benigno)",
        "riesgo": "Muy bajo"
    },
    4: {
        "nombre_corto": "MEL",
        "prevalencia": "Menos común pero más peligroso",
        "tratamiento": "Cirugía, inmunoterapia, terapia dirigida",
        "pronostico": "Variable según etapa",
        "riesgo": "Alto"
    },
    5: {
        "nombre_corto": "NV",
        "prevalencia": "Muy común (lunares normales)",
        "tratamiento": "Observación, extirpación si cambia",
        "pronostico": "Excelente (benigno)",
        "riesgo": "Muy bajo"
    },
    6: {
        "nombre_corto": "VASC",
        "prevalencia": "Poco común",
        "tratamiento": "Láser, observación",
        "pronostico": "Excelente (generalmente benigno)",
        "riesgo": "Muy bajo"
    }
}

LESION_COLORS = {
    0: '#FFA500', 1: '#FF6347', 2: '#32CD32', 
    3: '#1E90FF', 4: '#DC143C', 5: '#9370DB', 6: '#FF69B4'
}

IMG_HEIGHT = 75
IMG_WIDTH = 100
IMG_CHANNELS = 3

# Cargar parámetros guardados
try:
    with open('normalization_params.json', 'r') as f:
        norm_params = json.load(f)
        TRAIN_MEAN = norm_params['train_mean']
        TRAIN_STD = norm_params['train_std']
except:
    TRAIN_MEAN = 0.0
    TRAIN_STD = 255.0

# ============================================================================
# FUNCIONES DE CACHÉ Y CARGA
# ============================================================================

@st.cache_resource
def load_model_cached():
    try:
        model = load_model('model.keras')
        return model
    except Exception as e:
        st.error(f"Error al cargar el modelo: {e}")
        st.stop()

@st.cache_data
def load_metrics():
    try:
        with open('model_metrics.json', 'r') as f:
            return json.load(f)
    except:
        return None

@st.cache_data
def load_training_history():
    try:
        with open('training_history.json', 'r') as f:
            return json.load(f)
    except:
        return None

# ============================================================================
# FUNCIONES DE PROCESAMIENTO
# ============================================================================

def preprocess_image(image, target_size=(IMG_WIDTH, IMG_HEIGHT)):
    img_resized = image.resize(target_size)
    img_array = np.array(img_resized)
    img_normalized = (img_array - TRAIN_MEAN) / TRAIN_STD
    img_batch = np.expand_dims(img_normalized, axis=0)
    return img_batch

def get_prediction(model, image):
    processed_image = preprocess_image(image)
    predictions = model.predict(processed_image, verbose=0)
    predicted_class = np.argmax(predictions[0])
    confidence = predictions[0][predicted_class]
    return predictions[0], predicted_class, confidence

def analyze_image_features(image):
    """Analiza características básicas de la imagen"""
    img_array = np.array(image)
    
    features = {
        "brillo_promedio": float(np.mean(img_array)),
        "contraste": float(np.std(img_array)),
        "canales": {
            "rojo": float(np.mean(img_array[:,:,0])),
            "verde": float(np.mean(img_array[:,:,1])),
            "azul": float(np.mean(img_array[:,:,2]))
        }
    }
    return features

# ============================================================================
# CHATBOT SIMPLE
# ============================================================================

def get_chatbot_response(question, prediction_data=None):
    """Chatbot simple basado en reglas"""
    
    question_lower = question.lower()
    
    # Respuestas sobre el modelo
    if "modelo" in question_lower or "cnn" in question_lower:
        return """🤖 **Sobre el Modelo:**
        
Mi arquitectura es una Red Neuronal Convolucional (CNN) entrenada con 10,015 imágenes dermatoscópicas del dataset HAM10000.

**Características:**
- 2 bloques convolucionales (32 y 64 filtros)
- Dropout para prevenir overfitting
- Clasificación en 7 tipos de lesiones
- Accuracy aproximado del 77%
        """
    
    # Respuestas sobre la predicción actual
    elif prediction_data and ("predicción" in question_lower or "resultado" in question_lower):
        pred_class = prediction_data['predicted_class']
        confidence = prediction_data['confidence']
        lesion_name = LESION_TYPES[pred_class]
        
        return f"""🔍 **Sobre tu predicción:**

La imagen fue clasificada como **{lesion_name}** con una confianza del {confidence*100:.1f}%.

{LESION_DESCRIPTIONS[pred_class]}

**Detalles adicionales:**
- Prevalencia: {LESION_DETAILS[pred_class]['prevalencia']}
- Tratamiento típico: {LESION_DETAILS[pred_class]['tratamiento']}
- Pronóstico: {LESION_DETAILS[pred_class]['pronostico']}
        """
    
    # Respuestas sobre tipos de cáncer
    elif "melanoma" in question_lower:
        return """🔴 **Melanoma:**

El melanoma es el tipo más peligroso de cáncer de piel, pero también el más tratable si se detecta temprano.

**Señales de advertencia (regla ABCDE):**
- **A**simetría: Una mitad diferente a la otra
- **B**ordes irregulares
- **C**olor: Varios colores o tonos
- **D**iámetro: Mayor a 6mm
- **E**volución: Cambios en el tiempo

⚠️ Si sospechas de melanoma, consulta inmediatamente a un dermatólogo.
        """
    
    elif "benigno" in question_lower or "nevi" in question_lower:
        return """✅ **Lesiones Benignas:**

La mayoría de lunares y lesiones cutáneas son benignos (no cancerosos):

- **Nevi melanocíticos**: Lunares normales, muy comunes
- **Queratosis benigna**: Lesiones que parecen cáncer pero no lo son
- **Dermatofibroma**: Bultos fibrosos benignos

Aunque sean benignos, siempre monitorea cambios y consulta a un especialista si notas algo inusual.
        """
    
    elif "tratamiento" in question_lower:
        return """💊 **Tratamientos Comunes:**

Dependiendo del tipo y etapa:

**Lesiones pre-cancerosas:**
- Crioterapia (congelamiento)
- Cremas tópicas (imiquimod, 5-FU)
- Terapia fotodinámica

**Cáncer de piel:**
- Cirugía de Mohs
- Extirpación quirúrgica
- Radioterapia
- Inmunoterapia (para melanoma avanzado)

⚠️ El tratamiento debe ser determinado por un dermatólogo u oncólogo.
        """
    
    elif "prevención" in question_lower or "protección" in question_lower:
        return """☀️ **Prevención del Cáncer de Piel:**

**Medidas clave:**
1. Usar protector solar SPF 30+ diariamente
2. Evitar el sol entre 10am-4pm
3. Usar ropa protectora y sombreros
4. Evitar camas de bronceado
5. Realizar autoexámenes mensuales
6. Chequeos dermatológicos anuales

💡 La prevención es la mejor herramienta contra el cáncer de piel.
        """
    
    elif "precisión" in question_lower or "confianza" in question_lower:
        return """📊 **Sobre la Precisión:**

Mi precisión general es de aproximadamente 77%, similar a la de un médico general, pero **inferior a un dermatólogo especializado** (85-95%).

**Limitaciones:**
- Puedo confundir lesiones similares visualmente
- No considero factores clínicos (historial, síntomas)
- Necesito imágenes de buena calidad

**Recomendación:** Úsame como herramienta de screening, no como diagnóstico definitivo.
        """
    
    elif "ayuda" in question_lower or "preguntas" in question_lower:
        return """❓ **Preguntas que puedes hacerme:**

- "¿Cómo funciona el modelo?"
- "¿Qué es el melanoma?"
- "¿Qué son lesiones benignas?"
- "¿Cuáles son los tratamientos?"
- "¿Cómo prevenir el cáncer de piel?"
- "¿Qué tan preciso eres?"
- "Explícame esta predicción"

También puedo responder preguntas sobre la imagen que subiste si ya tienes un resultado.
        """
    
    else:
        return """🤔 Lo siento, no entendí tu pregunta.

Intenta preguntar sobre:
- El modelo y cómo funciona
- Tipos de cáncer de piel
- Tratamientos y prevención
- Tu predicción actual (si ya subiste una imagen)

Escribe "ayuda" para ver todas las preguntas disponibles.
        """

# ============================================================================
# FUNCIONES DE VISUALIZACIÓN
# ============================================================================

def create_probability_chart(predictions):
    labels = [LESION_TYPES[i] for i in range(len(predictions))]
    colors = [LESION_COLORS[i] for i in range(len(predictions))]
    
    fig = go.Figure(data=[
        go.Bar(
            x=predictions * 100,
            y=labels,
            orientation='h',
            marker=dict(color=colors, line=dict(color='rgba(0,0,0,0.3)', width=1)),
            text=[f'{p*100:.2f}%' for p in predictions],
            textposition='auto',
        )
    ])
    
    fig.update_layout(
        title='Probabilidades de Cada Tipo de Lesión',
        xaxis_title='Probabilidad (%)',
        yaxis_title='Tipo de Lesión',
        height=400,
        showlegend=False,
        template='plotly_white'
    )
    
    return fig

def create_confidence_gauge(confidence):
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=confidence * 100,
        title={'text': "Confianza de la Predicción"},
        delta={'reference': 80},
        gauge={
            'axis': {'range': [None, 100]},
            'bar': {'color': "darkblue"},
            'steps': [
                {'range': [0, 50], 'color': "lightgray"},
                {'range': [50, 80], 'color': "gray"},
                {'range': [80, 100], 'color': "lightgreen"}
            ],
            'threshold': {'line': {'color': "red", 'width': 4}, 'thickness': 0.75, 'value': 90}
        }
    ))
    
    fig.update_layout(height=300)
    return fig

def create_training_history_chart(history):
    if not history:
        return None
    
    fig = go.Figure()
    
    epochs = list(range(1, len(history['accuracy']) + 1))
    
    fig.add_trace(go.Scatter(x=epochs, y=history['accuracy'], 
                             mode='lines+markers', name='Train Accuracy'))
    fig.add_trace(go.Scatter(x=epochs, y=history['val_accuracy'], 
                             mode='lines+markers', name='Val Accuracy'))
    
    fig.update_layout(
        title='Evolución del Accuracy durante el Entrenamiento',
        xaxis_title='Época',
        yaxis_title='Accuracy',
        height=400,
        template='plotly_white'
    )
    
    return fig

def create_image_analysis_chart(features):
    fig = go.Figure(data=[
        go.Bar(
            x=['Rojo', 'Verde', 'Azul'],
            y=[features['canales']['rojo'], 
               features['canales']['verde'], 
               features['canales']['azul']],
            marker_color=['red', 'green', 'blue']
        )
    ])
    
    fig.update_layout(
        title='Análisis de Canales de Color',
        yaxis_title='Intensidad Promedio',
        height=300,
        template='plotly_white'
    )
    
    return fig

# ============================================================================
# INTERFAZ DE USUARIO
# ============================================================================

def main():
    model = load_model_cached()
    metrics = load_metrics()
    history = load_training_history()
    
    if metrics:
        try:
            accuracy_display = f"{metrics.get('accuracy', 0.0) * 100:.1f}%"
        except Exception:
            accuracy_display = "N/A"

        # Preferir precision 'weighted avg' > 'macro avg' > None
        precision_val = None
        try:
            if isinstance(metrics.get('weighted avg'), dict) and 'precision' in metrics.get('weighted avg'):
                precision_val = metrics['weighted avg']['precision']
            elif isinstance(metrics.get('macro avg'), dict) and 'precision' in metrics.get('macro avg'):
                precision_val = metrics['macro avg']['precision']
        except Exception:
            precision_val = None

        precision_display = f"{precision_val * 100:.1f}%" if precision_val is not None else "N/A"
    else:
        accuracy_display = "~75%"
        precision_display = "~77%"
    
    # Inicializar session state
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = []
    
    # ========================================================================
    # SIDEBAR
    # ========================================================================
    
    with st.sidebar:
        st.image("./img/18196158.png", width=150)
        st.title("🔬 Skin Cancer AI")
        st.markdown("---")
        # Mostrar información del modelo usando métricas cargadas cuando estén disponibles
        st.markdown(f"""
        ### 📋 Info del Modelo
        - **Dataset**: HAM10000
        - **Imágenes**: 10,015
        - **Clases**: 7 tipos
        - **Precisión**: {accuracy_display}
        """)
        
        st.markdown("---")
        
        # Mini chatbot en sidebar
        st.markdown("### 💬 Pregúntame")
        quick_questions = st.selectbox(
            "Preguntas rápidas:",
            ["-- Selecciona --", 
             "¿Cómo funciona el modelo?",
             "¿Qué es el melanoma?",
             "¿Cómo prevenir cáncer de piel?",
             "¿Qué tan preciso eres?"]
        )
        
        if quick_questions != "-- Selecciona --":
            with st.expander("Ver respuesta", expanded=True):
                st.write(get_chatbot_response(quick_questions))
        
        st.markdown("---")
        
        st.markdown("""
        ### ⚠️ Advertencia
        Esta app es **solo educativa**.
        NO reemplaza el diagnóstico médico.
        Consulta a un dermatólogo.
        """)
        
        st.markdown("---")

    
    # ========================================================================
    # CONTENIDO PRINCIPAL
    # ========================================================================
    
    st.title("🔬 Skin Cancer AI Assistant")
    st.markdown("""
    Aplicación avanzada de Deep Learning para clasificación de lesiones cutáneas.
    **Incluye chatbot, análisis detallado y visualizaciones interactivas.**
    """)
    
    st.markdown("---")
    
    tabs = st.tabs([
        "🖼️ Clasificador", 
        "💬 Chatbot", 
        "📊 Estadísticas", 
        "📈 Historial Comparativo",
        "ℹ️ Acerca de"
    ])
    
    # ========================================================================
    # TAB 1: CLASIFICADOR
    # ========================================================================
    
    with tabs[0]:
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.subheader("📤 Subir Imagen")
            
            uploaded_file = st.file_uploader(
                "Selecciona una imagen dermatoscópica",
                type=["jpg", "jpeg", "png"],
                help="Formatos: JPG, JPEG, PNG"
            )
            
            if uploaded_file is not None:
                image = Image.open(uploaded_file)
                st.image(image, caption='Imagen Cargada', use_container_width=True)
                
                # Análisis de la imagen
                features = analyze_image_features(image)
                
                with st.expander("📊 Análisis de la Imagen"):
                    col_a, col_b = st.columns(2)
                    with col_a:
                        st.metric("Brillo Promedio", f"{features['brillo_promedio']:.1f}")
                        st.metric("Contraste", f"{features['contraste']:.1f}")
                    with col_b:
                        st.metric("Tamaño", f"{image.size[0]}x{image.size[1]} px")
                        st.metric("Formato", image.format)
                    
                    st.plotly_chart(create_image_analysis_chart(features), 
                                  use_container_width=True)
                
                if st.button("🔍 Clasificar Imagen", type="primary", use_container_width=True):
                    with st.spinner('Analizando imagen con IA...'):
                        predictions, predicted_class, confidence = get_prediction(model, image)
                        
                        st.session_state['predictions'] = predictions
                        st.session_state['predicted_class'] = predicted_class
                        st.session_state['confidence'] = confidence
                        st.session_state['image_features'] = features
                        st.session_state['timestamp'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                        
                        # Guardar en historial
                        if 'history_data' not in st.session_state:
                            st.session_state.history_data = []
                        
                        st.session_state.history_data.append({
                            'timestamp': st.session_state['timestamp'],
                            'prediction': LESION_TYPES[predicted_class],
                            'confidence': confidence,
                            'image_name': uploaded_file.name
                        })
                        
                        st.success("✅ Análisis completado!")
        
        with col2:
            st.subheader("🎯 Resultados")
            
            if 'predicted_class' in st.session_state:
                predicted_class = st.session_state['predicted_class']
                confidence = st.session_state['confidence']
                predictions = st.session_state['predictions']
                
                st.success(f"""
                ### {LESION_TYPES[predicted_class]}
                **Confianza:** {confidence*100:.2f}%
                """)
                
                st.info(f"**Descripción:** {LESION_DESCRIPTIONS[predicted_class]}")
                
                # Detalles adicionales
                with st.expander("📋 Información Detallada", expanded=True):
                    details = LESION_DETAILS[predicted_class]
                    col_d1, col_d2 = st.columns(2)
                    with col_d1:
                        st.write(f"**Prevalencia:** {details['prevalencia']}")
                        st.write(f"**Riesgo:** {details['riesgo']}")
                    with col_d2:
                        st.write(f"**Tratamiento:** {details['tratamiento']}")
                        st.write(f"**Pronóstico:** {details['pronostico']}")
                
                # Indicador de riesgo
                if predicted_class == 4:
                    st.error("⚠️ ATENCIÓN: Posible melanoma. Consulta urgente recomendada.")
                elif predicted_class in [1, 0]:
                    st.warning("⚡ Requiere evaluación médica.")
                else:
                    st.success("✅ Lesión aparentemente benigna. Monitorea cambios.")
                
                st.plotly_chart(create_confidence_gauge(confidence), use_container_width=True)
            else:
                st.info("👆 Sube una imagen para comenzar el análisis")
        
        if 'predictions' in st.session_state:
            st.markdown("---")
            st.subheader("📊 Distribución de Probabilidades")
            st.plotly_chart(
                create_probability_chart(st.session_state['predictions']),
                use_container_width=True
            )
            
            with st.expander("📋 Tabla Detallada"):
                import pandas as pd
                df = pd.DataFrame({
                    'Tipo': [LESION_TYPES[i] for i in range(7)],
                    'Probabilidad': [f"{p*100:.2f}%" for p in st.session_state['predictions']],
                    'Riesgo': [LESION_DETAILS[i]['riesgo'] for i in range(7)]
                })
                st.dataframe(df, use_container_width=True)
    
    # ========================================================================
    # TAB 2: CHATBOT
    # ========================================================================
    
    with tabs[1]:
        st.subheader("💬 Asistente Virtual con IA")
        
        # Información del chatbot
        col_info1, col_info2 = st.columns([3, 1])
        
        with col_info1:
            st.markdown("""
            Pregúntame sobre:
            - 🤖 Cómo funciona el modelo
            - 🔬 Tipos de cáncer de piel
            - 💊 Tratamientos y prevención
            - 📊 Tu predicción actual
            - 🩺 Recomendaciones médicas
            """)
        
        with col_info2:
            st.info("🤖 Powered by\n**Gemini AI**")
        
        st.markdown("---")
        
        # Input del usuario
        user_question = st.text_area(
            "Escribe tu pregunta:",
            placeholder="Ej: ¿Qué es el melanoma y cuáles son sus síntomas?",
            height=100
        )
        
        col_btn1, col_btn2, col_btn3 = st.columns([1, 1, 4])
        
        with col_btn1:
            send_button = st.button("📤 Enviar", type="primary", use_container_width=True)
        
        with col_btn2:
            clear_button = st.button("🗑️ Limpiar", use_container_width=True)
        
        # Procesar pregunta
        if send_button and user_question:
            with st.spinner('🤔 Pensando...'):
                prediction_data = None
                if 'predicted_class' in st.session_state:
                    prediction_data = {
                        'predicted_class': st.session_state['predicted_class'],
                        'confidence': st.session_state['confidence']
                    }
                
                # Obtener respuesta de Gemini
                response = get_chatbot_response_gemini(user_question, prediction_data)
                
                # Guardar en historial
                st.session_state.chat_history.append({
                    'question': user_question,
                    'response': response,
                    'timestamp': datetime.now().strftime("%H:%M:%S"),
                    'ai_powered': True
                })
                
                st.rerun()
        
        if clear_button:
            st.session_state.chat_history = []
            st.rerun()
        
        # Mostrar historial de chat
        st.markdown("---")
        
        if st.session_state.chat_history:
            # Mostrar desde el más reciente
            for i, chat in enumerate(reversed(st.session_state.chat_history)):
                with st.container():
                    # Pregunta del usuario
                    st.markdown(f"**👤 Tú ({chat['timestamp']}):**")
                    st.info(chat['question'])
                    
                    # Respuesta del asistente
                    ai_badge = "🤖 Gemini AI" if chat.get('ai_powered', False) else "🤖 Asistente"
                    st.markdown(f"**{ai_badge}:**")
                    st.markdown(chat['response'])
                    
                    # Botones de feedback (opcional)
                    col_fb1, col_fb2, col_fb3 = st.columns([1, 1, 8])
                    with col_fb1:
                        if st.button("👍", key=f"like_{i}"):
                            st.toast("¡Gracias por tu feedback!")
                    with col_fb2:
                        if st.button("👎", key=f"dislike_{i}"):
                            st.toast("Gracias, mejoraremos")
                    
                    st.markdown("---")
        else:
            st.info("""
            👋 **¡Hola! Soy tu asistente virtual con IA.**
            
            Estoy aquí para ayudarte a entender:
            - Los resultados de tu análisis
            - Información sobre cáncer de piel
            - Recomendaciones de prevención
            - Detalles sobre el modelo de IA
            
            ¡Pregúntame lo que quieras! 😊
            """)
                    
    # ========================================================================
    # TAB 3: ESTADÍSTICAS
    # ========================================================================
    
    with tabs[2]:
        st.subheader("📊 Estadísticas del Modelo")
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Imágenes", "10,015")
        with col2:
            st.metric("Clases", "7")
        with col3:
            st.metric("Accuracy", accuracy_display)
        with col4:
            st.metric("Parámetros", "~500K")
        
        st.markdown("---")
        
        if history:
            st.plotly_chart(create_training_history_chart(history), use_container_width=True)
        
        if metrics:
            st.subheader("📈 Métricas por Clase")
            
            # Crear DataFrame con métricas
            import pandas as pd
            
            metrics_data = []
            for lesion_name in LESION_TYPES.values():
                if lesion_name in metrics:
                    metrics_data.append({
                        'Tipo de Lesión': lesion_name,
                        'Precision': f"{metrics[lesion_name]['precision']*100:.1f}%",
                        'Recall': f"{metrics[lesion_name]['recall']*100:.1f}%",
                        'F1-Score': f"{metrics[lesion_name]['f1-score']*100:.1f}%",
                        'Soporte': int(metrics[lesion_name]['support'])
                    })
            
            df_metrics = pd.DataFrame(metrics_data)
            st.dataframe(df_metrics, use_container_width=True)
        
        st.markdown("---")
        
        st.markdown("""
        ### 🏗️ Arquitectura del Modelo
        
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
        
        **Características:**
        - Filtros: 32 → 32 → 64 → 64
        - Regularización: Dropout en cada bloque
        - Optimizador: Adam
        - Loss: Categorical Crossentropy
        """)
    
    # ========================================================================
    # TAB 4: HISTORIAL COMPARATIVO
    # ========================================================================
    
    with tabs[3]:
        st.subheader("📈 Historial de Predicciones")
        
        if 'history_data' in st.session_state and st.session_state.history_data:
            import pandas as pd
            
            df_history = pd.DataFrame(st.session_state.history_data)
            
            # Métricas generales
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Análisis", len(df_history))
            with col2:
                avg_conf = df_history['confidence'].mean() * 100
                st.metric("Confianza Promedio", f"{avg_conf:.1f}%")
            with col3:
                most_common = df_history['prediction'].mode()[0]
                st.metric("Más Común", most_common)
            
            st.markdown("---")
            
            # Gráfico de distribución
            prediction_counts = df_history['prediction'].value_counts()
            
            fig_dist = px.bar(
                x=prediction_counts.index,
                y=prediction_counts.values,
                labels={'x': 'Tipo de Lesión', 'y': 'Cantidad'},
                title='Distribución de Predicciones en esta Sesión'
            )
            st.plotly_chart(fig_dist, use_container_width=True)
            
            # Gráfico de confianza en el tiempo
            fig_conf = px.line(
                df_history,
                x=list(range(len(df_history))),
                y='confidence',
                markers=True,
                title='Evolución de Confianza',
                labels={'x': 'Número de Análisis', 'confidence': 'Confianza'}
            )
            fig_conf.update_yaxes(range=[0, 1])
            st.plotly_chart(fig_conf, use_container_width=True)
            
            # Tabla de historial
            with st.expander("📋 Ver Historial Completo"):
                st.dataframe(df_history, use_container_width=True)
            
            # Exportar historial
            col_exp1, col_exp2 = st.columns([1, 5])
            with col_exp1:
                csv = df_history.to_csv(index=False)
                st.download_button(
                    "💾 Descargar CSV",
                    csv,
                    "historial_predicciones.csv",
                    "text/csv"
                )
            with col_exp2:
                if st.button("🗑️ Limpiar Historial"):
                    st.session_state.history_data = []
                    st.rerun()
        else:
            st.info("""
            📊 Aún no hay historial de predicciones.
            
            Sube y analiza algunas imágenes en la pestaña **Clasificador** 
            para ver estadísticas comparativas aquí.
            """)
    
    # ========================================================================
    # TAB 5: ACERCA DE
    # ========================================================================
    
    with tabs[4]:
        st.subheader("ℹ️ Acerca de esta Aplicación")
        
        col_about1, col_about2 = st.columns([2, 1])
        
        with col_about1:
            st.markdown("""
            ### 🎓 Proyecto Académico
            
            Esta aplicación fue desarrollada como parte del curso de **Inteligencia Artificial**.
            Combina Deep Learning con una interfaz interactiva para la clasificación de lesiones cutáneas.
            
            ### 📚 Dataset: HAM10000
            
            El dataset HAM10000 ("Human Against Machine with 10000 training images") es una 
            colección de imágenes dermatoscópicas que incluye:
            
            - 10,015 imágenes de alta calidad
            - 7 tipos diferentes de lesiones cutáneas
            - Imágenes de múltiples fuentes y equipos
            - Validación por expertos dermatólogos
            
            ### 🔬 Tipos de Lesiones
            
            **1. Melanocytic nevi (nv):** Lunares comunes, generalmente benignos. 
            Representan la mayoría de las lesiones pigmentadas.
            
            **2. Melanoma (mel):** El tipo más peligroso de cáncer de piel. 
            Se origina en los melanocitos y puede hacer metástasis.
            
            **3. Benign keratosis-like lesions (bkl):** Incluye queratosis seborreicas 
            y liquen plano-like keratosis. Benignas pero pueden parecerse al cáncer.
            
            **4. Basal cell carcinoma (bcc):** El cáncer de piel más común. 
            Crecimiento lento y rara vez hace metástasis.
            
            **5. Actinic keratoses (akiec):** Lesiones precancerosas causadas por 
            exposición solar crónica. Pueden evolucionar a cáncer.
            
            **6. Vascular lesions (vasc):** Incluye angiomas y granulomas. 
            Relacionadas con vasos sanguíneos, generalmente benignas.
            
            **7. Dermatofibroma (df):** Nódulos fibrosos benignos en la piel. 
            Comunes en piernas, especialmente en mujeres.
            """)
        
        with col_about2:
            st.image("https://cdn-icons-png.flaticon.com/512/2913/2913133.png", width=200)
            
            st.markdown("""
            ### 🎯 Características
            
            ✅ Clasificación en 7 tipos  
            ✅ Análisis de confianza  
            ✅ Chatbot interactivo  
            ✅ Historial de predicciones  
            ✅ Visualizaciones avanzadas  
            ✅ Análisis de características  
            ✅ Exportación de datos  
            
            ### 🛠️ Tecnologías
            
            - Python 3.x
            - TensorFlow / Keras
            - Streamlit
            - Plotly
            - NumPy / Pandas
            - Pillow
            """)
        
        st.markdown("---")
        
        st.warning("""
        ### ⚠️ Disclaimer Legal Importante
        
        Esta herramienta es **exclusivamente para fines educativos y de investigación**.
        
        **NO debe utilizarse como:**
        - Diagnóstico médico definitivo
        - Sustituto de consulta con dermatólogo
        - Herramienta de auto-diagnóstico sin supervisión médica
        
        **El modelo tiene limitaciones:**
        - Precisión aproximada del 75,6% (inferior a dermatólogos especializados)
        - Puede confundir lesiones visualmente similares
        - No considera historial clínico, síntomas o evolución
        - Requiere imágenes dermatoscópicas de calidad
        
        **Siempre consulta con un dermatólogo certificado** para cualquier 
        preocupación relacionada con lesiones cutáneas. La detección temprana 
        salva vidas, especialmente en casos de melanoma.
        """)
        
        st.markdown("---")
        
        with st.expander("📖 Referencias y Recursos"):
            st.markdown("""
            **Dataset:**
            - Tschandl, P., Rosendahl, C. & Kittler, H. The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions. Sci. Data 5, 180161 (2018).
            
            **Recursos Adicionales:**
            - [American Cancer Society - Skin Cancer](https://www.cancer.org/cancer/skin-cancer.html)
            - [Skin Cancer Foundation](https://www.skincancerfoundation.org/)
            - [ISIC Archive](https://www.isic-archive.com/)
            - [Melanoma Research Foundation](https://www.melanoma.org/)
            
            **Papers Relacionados:**
            - Esteva et al. (2017). Dermatologist-level classification of skin cancer with deep neural networks.
            - Codella et al. (2018). Skin lesion analysis toward melanoma detection.
            """)
        
        st.markdown("""
        ---
        <div style='text-align: center; color: gray;'>
            <p>© 2025 - Inteligencia Artificial</p>
        </div>
        """, unsafe_allow_html=True)

# ============================================================================
# PUNTO DE ENTRADA
# ============================================================================

if __name__ == "__main__":
    main()