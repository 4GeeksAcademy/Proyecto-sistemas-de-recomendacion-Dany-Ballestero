#from utils import db_connect
#engine = db_connect()

# your code here
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics.pairwise import cosine_similarity

# ==========================================
# 1. CARGA DE DATOS (URL OFICIAL UCI)
# ==========================================
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data"
column_names = [
    'age', 'workclass', 'fnlwgt', 'education', 'educational-num', 
    'marital-status', 'occupation', 'relationship', 'race', 'gender', 
    'capital-gain', 'capital-loss', 'hours-per-week', 'native-country', 'income'
]

try:
    # skipinitialspace elimina los espacios en blanco después de las comas
    df = pd.read_csv(url, names=column_names, sep=',', skipinitialspace=True)
    print("✓ Datos cargados exitosamente.")
except Exception as e:
    print(f"Error al cargar: {e}")

# ==========================================
# 2. PREPROCESAMIENTO Y LIMPIEZA
# ==========================================

# Limpiar valores nulos ocultos
df.replace('?', np.nan, inplace=True)
df.dropna(inplace=True)

# Convertir objetivo 'income' a binario (1 si >50K, 0 si <=50K)
df['income'] = df['income'].apply(lambda x: 1 if '>50K' in x else 0)

# Diccionario para guardar encoders y poder "traducir" los números a palabras después
encoders = {}
categorical_cols = ['workclass', 'education', 'marital-status', 'occupation', 
                    'relationship', 'race', 'gender', 'native-country']

for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le

# Guardar una copia de los datos originales para mostrar las recomendaciones legibles
df_legible = df.copy()

# Normalización de variables numéricas
scaler = StandardScaler()
numeric_cols = ['age', 'fnlwgt', 'educational-num', 'capital-gain', 'capital-loss', 'hours-per-week']
df[numeric_cols] = scaler.fit_transform(df[numeric_cols])

# ==========================================
# 3. MOTOR DEL SISTEMA DE RECOMENDACIÓN
# ==========================================

# Separamos el grupo de "éxito" (>50K) del que aprenderemos las trayectorias
exitosos = df[df['income'] == 1].reset_index(drop=True)
exitosos_legibles = df_legible[df_legible['income'] == 1].reset_index(drop=True)

def obtener_recomendaciones(perfil_usuario, n=3):
    """
    Calcula la similitud de coseno entre un usuario y los perfiles de altos ingresos.
    """
    # Seleccionamos las características (todas menos income)
    features = [c for c in df.columns if c != 'income']
    
    # Convertir el perfil a formato de matriz para la similitud
    user_vec = pd.DataFrame([perfil_usuario])[features]
    
    # Calcular similitud de coseno
    sims = cosine_similarity(user_vec, exitosos[features])
    
    # Obtener los top N índices más parecidos
    indices_top = sims[0].argsort()[-n:][::-1]
    
    return exitosos_legibles.iloc[indices_top]

# ==========================================
# 4. PRUEBA CON UN CASO SIMULADO
# ==========================================

# Simulamos un usuario: 25 años, Secundaria (HS-grad=9), trabaja 40h, etc.
# Usamos un perfil existente en el dataset que gana <=50K como base de prueba
usuario_base = df[df['income'] == 0].iloc[0].drop('income')

print("\n--- PERFIL ACTUAL DEL USUARIO ---")
for col in ['age', 'education', 'occupation', 'hours-per-week']:
    val = usuario_base[col]
    # Si es categórica, la traducimos para que sea entendible
    if col in encoders:
        # Nota: Des-escalamos la edad para el print si fuera necesario, 
        # pero aquí usamos los datos del usuario_base directamente
        print(f"{col.capitalize()}: {encoders[col].inverse_transform([int(val)])[0]}")
    else:
        print(f"{col.capitalize()}: {val}")

# Ejecutar recomendación
recomendaciones = obtener_recomendaciones(usuario_base)

print("\n--- TRAYECTORIAS RECOMENDADAS (Basado en perfiles similares >50K) ---")
for i, (idx, row) in enumerate(recomendaciones.iterrows()):
    educ = encoders['education'].inverse_transform([int(row['education'])])[0]
    ocupa = encoders['occupation'].inverse_transform([int(row['occupation'])])[0]
    horas = row['hours-per-week']
    print(f"Opción {i+1}: Podrías alcanzar el umbral como {ocupa} con educación {educ} ({horas} hrs/semana).")