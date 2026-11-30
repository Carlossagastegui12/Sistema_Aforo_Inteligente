SIMDCE — Sistema Inteligente de Monitoreo y Detección de Comportamientos Estudiantiles en el Aula

Aplicación de escritorio en Python que usa una webcam para mostrar en tiempo real el aforo, las manos levantadas, las posibles distracciones y el uso de celular. Es una herramienta de apoyo para el docente: **no califica ni sanciona** a los estudiantes.

Proyecto del curso *Administración de Proyectos de Software* — Universidad Privada del Norte (UPN), 2026-2.

Repositorio: https://github.com/Carlossagastegui12/Sistema_Aforo_Inteligente

## Características

- Conteo y seguimiento de personas (YOLOv8 pose y ByteTrack).
- Detección de celulares superpuestos con una persona (YOLOv8).
- Posible distracción, según la distancia vertical entre la nariz y los hombros.
- Participación por mano levantada.
- Reconocimiento facial con FaceNet, solo si hay fotos en `alumnos_db/`.
- Panel PyQt5 con métricas en vivo, gráfico acumulado y exportación manual a CSV.

## Estado de validación

Las metas vienen del Acta de Constitución. La precisión y la velocidad (cuadros por segundo) aún no están medidas con evidencia en este repositorio.

| Detección | Meta de precisión | Medido |
|---|---|---|
| Conteo de personas | ≥ 90 % | Pendiente |
| Uso de celular | ≥ 85 % | Pendiente |
| Distracción | ≥ 80 % | Pendiente |
| Mano levantada | ≥ 85 % | Pendiente |

## Tecnologías

Python · OpenCV · Ultralytics YOLOv8 (`yolov8m.pt` para celulares, `yolov8n-pose.pt` para personas y postura) · ByteTrack · FaceNet · PyQt5 · pytest, pytest-html y pytest-cov.

## Estructura

```
Sistema_Aforo_Inteligente/
├── alumnos_db/              # Fotos locales (datos sensibles, no subir)
├── reports/report.html      # Informe de pytest
├── tests/
│   ├── unit/                # Pruebas unitarias
│   ├── integration/         # Pruebas de integración
│   └── acceptance/          # Pruebas de aceptación
├── dashboard_analitico.py   # Aplicación principal
├── prueba_rostros.py        # Prueba aislada de reconocimiento facial
├── pytest.ini
├── requirements.txt
├── yolov8m.pt               # Detección de celulares
└── yolov8n-pose.pt          # Personas y postura
```

## Requisitos

- Windows 10/11 de 64 bits (Linux no se ha probado).
- Python 3.11 o superior.
- Webcam y Git.
- No requiere GPU.
- Internet en la instalación y en el primer arranque (se descargan los modelos si faltan).

## Instalación (PowerShell)

```powershell
git clone https://github.com/Carlossagastegui12/Sistema_Aforo_Inteligente.git
cd Sistema_Aforo_Inteligente
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
pip install facenet-pytorch --no-deps
pip install pytest pytest-html pytest-cov
```

- Si PowerShell bloquea la activación del entorno, ejecuta antes `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.
- Los tres últimos paquetes no figuran en `requirements.txt`.
- Esta secuencia aún debe probarse en un equipo limpio.

## Uso

```powershell
python dashboard_analitico.py
```

1. **Iniciar Clase**: usa la cámara 0 del equipo.
2. **Pausar / Reanudar**.
3. **Exportar Reporte Final (CSV)**: agrega filas a `reporte_analitico.csv` en la carpeta desde donde se ejecuta. Púlsalo una sola vez por sesión.
4. **Cerrar**.

Prueba de reconocimiento facial (salir con `q`):

```powershell
python prueba_rostros.py
```

## Pruebas

```powershell
pytest                  # genera reports/report.html
pytest -m unit
pytest -m integration
pytest -m acceptance
```

Las pruebas actuales usan valores simulados y todavía no importan el código de la aplicación.

## Privacidad y uso ético

- Las fotos de alumnos_db/ y los reportes CSV contienen datos personales: úsalos solo con consentimiento y mantén el repositorio en privado mientras contenga información de alumnos.

- El sistema es un apoyo analítico para el docente; no aplica sanciones ni evalúa a los estudiantes.
- `.gitignore` debe incluir `alumnos_db/` y `*.csv`.

## Limitaciones conocidas

- Posible falsa participación si una muñeca no es visible (por verificar).
- Si la cámara falla, no se muestra un mensaje de error.
- Exportar varias veces duplica filas en el CSV.
- La regla de distracción depende de la distancia a la cámara; no estima el ángulo de la cabeza.
- No permite elegir la cámara ni fijar un límite de aforo.

## Equipo

| Integrante | Rol |
|---|---|
| Jhan Carlos Calvanapon Sagastegui | Director del proyecto, Product Owner y Scrum Master |
| Jair André Plasencia Uriol | Analista |
| Isabella Alejandra Guevara Cruz | Desarrolladora |
| Carmencita Valle Sandoval | Desarrolladora |
| Valeria Jazmín Malca Saldaña | QA |

## Licencia

MIT License

Copyright (c) 2026 Equipo SIMDCE - Universidad Privada del Norte (UPN)
