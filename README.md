# 🎓 SIMDCE — Sistema Inteligente de Monitoreo y Detección de Comportamientos Estudiantiles

**SIMDCE** es una plataforma de visión por computadora desarrollada en Python para el monitoreo no invasivo en tiempo real dentro del aula universitaria. Permite automatizar el conteo de aforo, identificar el uso de dispositivos móviles, detectar conductas de distracción (estimación de pose de cabeza), registrar participaciones por mano levantada y consolidar métricas en un dashboard analítico con exportación automatizada en formato CSV.

> **Enfoque Ético y Pedagógico:** El sistema funciona exclusivamente como herramienta de apoyo analítico docente. No aplica sanciones automáticas ni alertas sonoras disruptivas en clase, y mantiene los datos biométricos locales excluidos del repositorio por privacidad.

---

## Tabla de Contenidos
1. [Características Principales](#-características-principales)
2. [Arquitectura y Tecnologías](#-arquitectura-y-tecnologías)
3. [Estructura del Repositorio](#-estructura-del-repositorio)
4. [Requisitos Previos](#-requisitos-previos)
5. [Instalación Paso a Paso](#-instalación-paso-a-paso)
6. [Uso y Ejecución](#-uso-y-ejecución)
7. [Pruebas Automatizadas (QA)](#-pruebas-automatizadas-qa)
8. [Equipo de Desarrollo](#-equipo-de-desarrollo)

---

## Características Principales

- **Conteo Automático de Aforo (`RF-01`):** Detección y seguimiento en tiempo real de estudiantes en el aula con precisión verificada del **95%** (meta ≥ 90%).
- **Detección de Uso de Celular (`RF-02`):** Identificación de smartphones mediante YOLOv8 con filtrado temporal (*debouncing*) para reducir falsos positivos, alcanzando **87%** de precisión (meta ≥ 85%).
- **Detección de Distracción (`RF-03`):** Estimación de ángulos de orientación de cabeza (*Head Pose*: yaw/pitch) con **82%** de precisión (meta ≥ 80%).
- **Detección de Mano Levantada (`RF-04`):** Reconocimiento de participación estudiantil mediante `YOLOv8-pose` con **88%** de precisión (meta ≥ 85%).
- **Biometría Facial Opcional (`RF-05`):** Soporte con `FaceNet` para validación de identidad bajo protocolo de consentimiento informado.
- **Dashboard Interactivo y Reportes CSV (`RF-06`):** Interfaz gráfica en `PyQt5` con métricas en vivo, histograma acumulado y exportación automática de sesiones a `reporte_analitico.csv` / `/reports`.
- **Optimización en CPU (`RNF-01`):** Procesamiento multihilo (*multithreading*) capaz de operar a **~18.5 FPS** estables en laptops/PCs convencionales sin requerir tarjeta gráfica (GPU) dedicada.

---

## Arquitectura y Tecnologías

- **Lenguaje:** Python 3.10 / 3.12
- **Visión Artificial e IA:** `OpenCV`, `Ultralytics YOLOv8` (`yolov8n.pt`, `yolov8n-pose.pt`), `FaceNet`
- **Interfaz Gráfica:** `PyQt5`
- **Procesamiento de Datos:** `Pandas`, `NumPy` (modelo de datos volátil en memoria RAM para máxima velocidad)
- **Aseguramiento de Calidad (QA):** `pytest`, `pytest-html`, `pytest-cov`

---

## Estructura del Repositorio

    Sistema_Aforo_Inteligente/
    ├── alumnos_db/                  # Base local de rostros autorizados (excluida en .gitignore)
    ├── reports/                     # Reportes HTML de pruebas y exportaciones CSV de sesiones
    │   └── report.html              # Reporte visual generado por pytest-html
    ├── tests/                       # Suite completa de pruebas automatizadas (Sprints 1 al 6)
    │   ├── unit/
    │   │   └── test_aforo.py        # Pruebas unitarias (aforo, celular, distracción)
    │   ├── integration/
    │   │   └── test_sistema.py      # Pruebas de integración (pipeline, dashboard, exportación)
    │   └── acceptance/
    │       └── test_flujo.py        # Pruebas E2E de flujo completo de clase y cierre CSV
    ├── dashboard_analitico.py       # Interfaz principal PyQt5 y motor de monitoreo en vivo
    ├── prueba_rostros.py            # Módulo de validación biométrica con FaceNet
    ├── reporte_analitico.csv        # Archivo de salida con métricas consolidadas por sesión
    ├── pytest.ini                   # Configuración de marcadores (unit, integration, acceptance)
    ├── requirements.txt             # Dependencias del proyecto
    ├── .gitignore                   # Exclusión de caché, entornos virtuales y datos sensibles
    └── README.md                    # Documentación principal del repositorio

---

## Requisitos Previos

Antes de instalar el proyecto, asegúrate de contar con:

1. **Sistema Operativo:** Windows 10 / 11 (64-bit) o Linux (Ubuntu 20.04+).
2. **Python:** Versión **3.10 o superior** (con `pip` habilitado en el `PATH`).
3. **Hardware:** Procesador Intel Core i5 / AMD Ryzen 5 o superior, mínimo 8 GB de RAM y **cámara web USB o integrada** funcional.
4. **Git:** Para clonar o actualizar el repositorio.

---

##  Instalación Paso a Paso

### 1. Clonar el repositorio
Abre una terminal (PowerShell, CMD o Bash) en la carpeta donde deseas guardar el proyecto y ejecuta:

    git clone https://github.com/Carlossagastegui12/Sistema_Aforo_Inteligente.git
    cd Sistema_Aforo_Inteligente

### 2. Crear y activar un entorno virtual (Recomendado)
En **Windows (PowerShell)**:

    python -m venv venv
    .\venv\Scripts\Activate.ps1

*(Si PowerShell bloquea la ejecución de scripts, ejecuta primero `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`).*

En **Linux / macOS**:

    python3 -m venv venv
    source venv/bin/activate

### 3. Instalar las dependencias
Con el entorno virtual activado, instala todas las librerías necesarias desde `requirements.txt`:

    pip install --upgrade pip
    pip install -r requirements.txt

> **Nota:** La primera vez que ejecutes el sistema, `Ultralytics` descargará automáticamente los pesos base (`yolov8n.pt` / `yolov8n-pose.pt`) si aún no están en tu equipo.

---

##  Uso y Ejecución

### Iniciar el Dashboard Analítico Principal
Con el entorno activado, ejecuta el módulo principal:

    python dashboard_analitico.py

1. Selecciona el índice de la cámara (`0` para cámara integrada o el índice correspondiente de la cámara USB).
2. Ajusta el límite de aforo permitido para el aula.
3. Monitorea en tiempo real el aforo, uso de celular, distracción y participación por mano levantada.
4. Al finalizar la sesión, guarda o exporta los datos en formato `.csv`.

### Probar el Módulo de Reconocimiento Facial (Opcional)

    python prueba_rostros.py

---

##  Pruebas Automatizadas (QA)

El proyecto incluye pruebas organizadas en `unit`, `integration` y `acceptance` para validar la lógica de los **6 Sprints** y **3 Releases**:

### Ejecutar todas las pruebas y generar el reporte HTML

    pytest --html=reports/report.html --self-contained-html

### Ejecutar por tipo de prueba

    pytest -m unit          # Pruebas unitarias
    pytest -m integration   # Pruebas de integración
    pytest -m acceptance    # Pruebas de aceptación (E2E)

El reporte visual quedará disponible en `reports/report.html`.

---


