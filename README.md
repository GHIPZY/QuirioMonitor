# Quirio Monitor

Prototipo web académico para monitoreo hidrometeorológico histórico y detección experimental de anomalías de precipitación en el contexto de la quebrada Quirio.

## Requisitos
- Windows 10/11 (o Linux/macOS)
- Python 3.10 o superior
- Conexión a internet durante la primera instalación de dependencias
- Aproximadamente 1 GB de espacio libre recomendado

## Inicio rápido en Windows
1. Descomprime la carpeta completa.
2. Instala Python 3.10+ desde https://www.python.org/downloads/ y activa la opción **Add Python to PATH**.
3. Abre la carpeta `Quirio_Monitor`.
4. Haz doble clic en `INICIAR_QUIRIO_MONITOR.bat`.
5. Espera a que se instalen las librerías. Streamlit abrirá el navegador automáticamente; si no, visita http://localhost:8501.
6. Para cerrar el sistema, vuelve a la ventana negra y presiona `Ctrl + C`.

## Inicio manual
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python -m streamlit run app.py
```

## Estructura
```text
Quirio_Monitor/
├── app.py
├── requirements.txt
├── INICIAR_QUIRIO_MONITOR.bat
├── README.md
├── docs/
│   └── GUIA_DE_USO_Y_EXPOSICION.md
└── data/
    └── dataset_maestro_horario_47278214.csv
```

## Notas técnicas
- El aplicativo utiliza el dataset maestro horario preparado para la estación 47278214.
- La variable que utiliza el detector es la precipitación; genera acumulados de 1, 3, 6 y 24 horas.
- Los acumulados se reinician cuando existe un salto temporal mayor a una hora; así no se suman registros separados por huecos de años o días.
- Isolation Forest es un detector de anomalías, no un clasificador de huaicos.
- El nivel de agua se visualiza cuando está disponible, pero no participa en el modelo en esta versión por problemas de faltantes y valores que requieren validación.
- No se muestran límites de quebrada ni nodos físicos/virtuales con coordenadas inventadas.
