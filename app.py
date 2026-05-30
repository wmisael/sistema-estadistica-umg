import streamlit as st
import pandas as pd
import numpy as np
from scipy.stats import chi2_contingency, binomtest
import matplotlib.pyplot as plt
import seaborn as sns

# --- CONFIGURACIÓN DE LA PÁGINA ---
st.set_page_config(page_title="Sistema de Análisis Estadístico", layout="wide")
sns.set_style("whitegrid")
plt.rcParams['font.size'] = 10

# --- ENCABEZADOS ---
st.title("SISTEMA INTELIGENTE DE ANÁLISIS DE DATOS")
st.subheader("Proyecto Final - Estadística II | Universidad Mariano Gálvez de Guatemala")
st.markdown("**TEMA:** Relación entre sueño, redes sociales y rendimiento académico en estudiantes")
st.divider()

# --- CARGA DE DATOS ---
@st.cache_data
def cargar_datos():
    return pd.read_csv('Formulario_sin_título.csv')

try:
    df = cargar_datos()
except Exception as e:
    st.error(f"Error al cargar el archivo CSV. Verifica que 'Formulario_sin_título.csv' esté en la misma carpeta. Detalle: {e}")
    st.stop()

# --- RESUMEN DE DATOS ---
col1, col2, col3 = st.columns(3)
with col1:
    st.success(f"✓ Datos cargados: {len(df)} respuestas")
with col2:
    st.info(f"Edad promedio: {df['Edad'].mean():.1f} años")
with col3:
    st.info(f"Rango de edad: {df['Edad'].min()} - {df['Edad'].max()} años")

st.divider()

# --- PRUEBAS ESTADÍSTICAS ---
st.header("Pruebas de Hipótesis")
tab1, tab2, tab3 = st.tabs(["Prueba 1: Sueño vs Cansancio", "Prueba 2: Redes Sociales", "Prueba 3: Estudio vs Promedio"])

with tab1:
    st.subheader("CHI-CUADRADO: ¿Existe relación entre horas de sueño y cansancio en clases?")
    sueño_col = '  ¿Cuántas horas duerme al día?  '
    cansancio_col = '  ¿Se siente cansado durante clases?  '
    
    tabla1 = pd.crosstab(df[sueño_col], df[cansancio_col])
    st.write("**Tabla de Contingencia:**")
    st.dataframe(tabla1)
    
    chi2, p_value, dof, expected = chi2_contingency(tabla1)
    st.write(f"- **Estadístico Chi-cuadrado:** {chi2:.4f}")
    st.write(f"- **P-valor:** {p_value:.4f}")
    
    if p_value < 0.05:
        st.error(f"**DECISIÓN: SE RECHAZA H0**\n\n✓ SÍ existe relación estadísticamente significativa entre dormir poco y sentirse cansado en clases.")
    else:
        st.warning(f"**DECISIÓN: NO SE RECHAZA H0**\n\n• No se encontró relación significativa entre horas de sueño y cansancio.")

with tab2:
    st.subheader("PRUEBA DE PROPORCIONES: Impacto de las Redes Sociales")
    redes_col = '¿Ha dormido menos por usar redes sociales o celular?  '
    
    respuestas_si = (df[redes_col].str.strip() == 'Sí').sum()
    total = len(df)
    p_hipotesis = 0.5
    
    resultado_binomial = binomtest(respuestas_si, total, p_hipotesis, alternative='greater')
    p_value2 = resultado_binomial.pvalue
    
    st.write(f"- **Estudiantes afectados:** {respuestas_si} de {total} ({respuestas_si/total:.2%})")
    st.write(f"- **P-valor:** {p_value2:.4f}")
    
    if p_value2 < 0.05:
        st.error(f"**DECISIÓN: SE RECHAZA H0**\n\n✓ Más del 50% de estudiantes ha dormido menos por usar redes sociales/celular.")
    else:
        st.warning(f"**DECISIÓN: NO SE RECHAZA H0**\n\n• La proporción no es significativamente diferente del 50%.")

with tab3:
    st.subheader("CHI-CUADRADO: ¿Existe relación entre horas de estudio y promedio académico?")
    estudio_col = '  ¿Cuántas horas estudia al día?  '
    promedio_col = '  Promedio académico aproximado  '
    
    tabla3 = pd.crosstab(df[estudio_col], df[promedio_col])
    st.write("**Tabla de Contingencia:**")
    st.dataframe(tabla3)
    
    chi2_3, p_value3, dof3, expected3 = chi2_contingency(tabla3)
    st.write(f"- **Estadístico Chi-cuadrado:** {chi2_3:.4f}")
    st.write(f"- **P-valor:** {p_value3:.4f}")
    
    if p_value3 < 0.05:
        st.error(f"**DECISIÓN: SE RECHAZA H0**\n\n✓ Los estudiantes que estudian más horas presentan mejores promedios académicos.")
    else:
        st.warning(f"**DECISIÓN: NO SE RECHAZA H0**\n\n• No se encontró relación significativa entre horas de estudio y promedio académico.")

st.divider()

# --- GRÁFICAS ---
st.header("Visualización de Datos")

fig = plt.figure(figsize=(14, 10))

plt.subplot(2, 3, 1)
sueño_counts = df[sueño_col].value_counts()
plt.bar(range(len(sueño_counts)), sueño_counts.values, color='#3498db', edgecolor='black')
plt.xticks(range(len(sueño_counts)), sueño_counts.index, rotation=45, ha='right')
plt.title('Distribución de Horas de Sueño', fontweight='bold', fontsize=11)
plt.ylabel('Cantidad de Estudiantes')

plt.subplot(2, 3, 2)
cansancio_counts = df[cansancio_col].value_counts()
plt.pie(cansancio_counts.values, labels=cansancio_counts.index, autopct='%1.1f%%', colors=['#e74c3c', '#2ecc71'], startangle=90)
plt.title('¿Cansancio durante las clases?', fontweight='bold', fontsize=11)

plt.subplot(2, 3, 3)
redes_counts = df[redes_col].value_counts()
plt.pie(redes_counts.values, labels=redes_counts.index, autopct='%1.1f%%', colors=['#e74c3c', '#2ecc71'], startangle=90)
plt.title('¿Afectado por Redes Sociales?', fontweight='bold', fontsize=11)

plt.subplot(2, 3, 4)
estudio_counts = df[estudio_col].value_counts()
plt.bar(range(len(estudio_counts)), estudio_counts.values, color='#9b59b6', edgecolor='black')
plt.xticks(range(len(estudio_counts)), estudio_counts.index, rotation=45, ha='right')
plt.title('Distribución de Horas de Estudio', fontweight='bold', fontsize=11)
plt.ylabel('Cantidad de Estudiantes')

plt.subplot(2, 3, 5)
promedio_counts = df[promedio_col].value_counts()
plt.bar(range(len(promedio_counts)), promedio_counts.values, color='#f39c12', edgecolor='black')
plt.xticks(range(len(promedio_counts)), promedio_counts.index, rotation=45, ha='right')
plt.title('Distribución de Promedio Acad.', fontweight='bold', fontsize=11)
plt.ylabel('Cantidad de Estudiantes')

plt.subplot(2, 3, 6)
impacto_col = '¿Considera que dormir poco afecta su rendimiento?  '
impacto_counts = df[impacto_col].value_counts()
plt.pie(impacto_counts.values, labels=impacto_counts.index, autopct='%1.1f%%', colors=['#2ecc71', '#e74c3c'], startangle=90)
plt.title('¿Percibe impacto del sueño?', fontweight='bold', fontsize=11)

plt.tight_layout()
st.pyplot(fig) # Aquí enviamos la gráfica a la web

st.divider()

# --- CONCLUSIONES AUTOMÁTICAS ---
st.header("Recomendaciones del Sistema")
porcentaje_redes = (df[redes_col].str.strip() == 'Sí').sum() / len(df)
if porcentaje_redes > 0.7:
    st.warning(" **ALERTA:** El 70% o más de los estudiantes ha sido afectado por redes sociales.\n\n **RECOMENDACIÓN:** Implementar talleres sobre gestión del tiempo digital.")

menos_7_horas = (df[sueño_col] != '7 - 8 horas').sum() / len(df)
if menos_7_horas > 0.6:
    st.warning(" **ALERTA:** Más del 60% de estudiantes duerme menos de 7 horas.\n\n **RECOMENDACIÓN:** Promover campañas de higiene del sueño en la institución.")

porcentaje_cansancio = (df[cansancio_col].str.strip() == 'Si').sum() / len(df)
if porcentaje_cansancio > 0.75:
    st.warning(" **ALERTA:** Más del 75% de estudiantes se siente cansado en clases.\n\n **RECOMENDACIÓN:** Revisar horarios de clases e implementar recesos activos.")