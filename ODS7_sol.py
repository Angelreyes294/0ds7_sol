
# Importar librerías necesarias
import streamlit as st
import pandas as pd

# Insertamos título
st.write(''' # ODS 7: Energía asequible y no contaminante ''')

# Insertamos texto con formato
st.markdown("""
Esta aplicacion utiliza Machine Learning para predecir la energía de salida
de una planta fotovoltaica industrial a partir de la intensidad de radiación solar.

El proyecto esta relacionado con el ODS 7: Energía asequible y no contaminante,
ya que analiza cómo la energía solar puede contribuir a la generación de energía limpia.
""")

# insertar imagen
st.image("energia_solar.jpg", caption="Producción de energía limpia mediante paneles solares.")

# Cargamos el archivo con los datos
df = pd.read_csv('energia_nuevo.csv')


# Seleccionamos las variables
X = df[['VAR_2']]
y = df['VAR_4']

# Creamos y entrenamos el modelo
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=1612969
)

LR = LinearRegression()
LR.fit(X_train, y_train)

# Definimos cómo ingresará los datos el usuario
st.sidebar.header("Parámetros de radiación solar")

radiacion_input = st.sidebar.slider(
    "Intensidad de radiación solar",
    200.0,
    1050.0,
    615.0)
# Cargamos el archivo con los datos (.csv)
df = pd.read_csv('energia_nueva.csv')

# Hacemos la predicción con el modelo
b1 = LR.coef_
b0 = LR.intercept_
prediccion = b0 + b1[0] * radiacion_input

# Presentamos los resultados
st.subheader('Predicción de energía de salida')

st.write(f'Intensidad de radiación solar seleccionada: {radiacion_input:.2f}')

st.write(
    f'El modelo estima una energía de salida aproximada de {prediccion:.2f}.'
)

st.caption(
    "Nota: este resultado es una estimación basada en un modelo de regresión lineal simple."
)

# Clasificación sencilla del resultado
if prediccion < 50:
    st.warning("Estado: Producción energética baja")
elif prediccion < 80:
    st.info("Estado: Producción energética moderada")
else:
    st.success("Estado: Producción energética alta")
