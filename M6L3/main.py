"""
=========================================================
Proyecto: SafetyAI - Detección de Actores Viales
Autor: Grupo 2
=========================================================
"""

from ultralytics import YOLO
import cv2
import os

# =========================================================
# CONFIGURACIÓN
# =========================================================

COLORES = {
    "person":     (50, 50, 220),
    "bicycle":    (50, 200, 50),
    "car":        (220, 80, 30),
    "motorcycle": (200, 50, 200),
    "bus":        (30, 200, 220),
    "truck":      (0, 140, 255),
}

ACTORES_VIALES = {
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "bus",
    "truck"
}

# =========================================================
# DETECCIÓN
# =========================================================

def detect_objects_on_road(ruta_imagen, modelo_path="yolov8m.pt"):
    """
    Carga el modelo YOLO y realiza la detección.
    """

    print("\nCargando modelo YOLO...")

    modelo = YOLO(modelo_path)

    print("Analizando imagen...")

    resultados = modelo(
        ruta_imagen,
        conf=0.60
    )

    print("Detección completada.\n")

    return resultados


# =========================================================
# ANÁLISIS
# =========================================================

def analyze_objects(resultados, ruta_imagen, carpeta_salida, ruta_salida_img):

    if not os.path.exists(carpeta_salida):
        os.makedirs(carpeta_salida)

    imagen = cv2.imread(ruta_imagen)

    if imagen is None:
        print("❌ No fue posible abrir la imagen.")
        return

    conteo = 0

    print("Procesando actores viales...\n")

    for resultado in resultados:

        for caja in resultado.boxes:

            clase_id = int(caja.cls[0])
            nombre_clase = resultado.names[clase_id]
            confianza = float(caja.conf[0])

            if nombre_clase in ACTORES_VIALES:

                conteo += 1

                x1, y1, x2, y2 = map(int, caja.xyxy[0])

                # -------------------------------
                # Recortar objeto
                # -------------------------------

                recorte = imagen[y1:y2, x1:x2]

                nombre_archivo = f"{nombre_clase}_{conteo}.jpg"

                ruta_recorte = os.path.join(
                    carpeta_salida,
                    nombre_archivo
                )

                cv2.imwrite(ruta_recorte, recorte)

                # -------------------------------
                # Dibujar caja
                # -------------------------------

                color = COLORES.get(
                    nombre_clase,
                    (255, 255, 255)
                )

                cv2.rectangle(
                    imagen,
                    (x1, y1),
                    (x2, y2),
                    color,
                    3
                )

                etiqueta = f"{nombre_clase} {confianza*100:.1f}%"

                cv2.putText(
                    imagen,
                    etiqueta,
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2
                )

                print(f"[{conteo}] {etiqueta}")

    # =====================================================
    # Guardar resultado final
    # =====================================================

    cv2.imwrite(ruta_salida_img, imagen)

    print("\n====================================")
    print("        RESUMEN DEL ANÁLISIS")
    print("====================================")
    print(f"Actores viales encontrados : {conteo}")
    print(f"Imagen guardada en         : {ruta_salida_img}")
    print(f"Recortes guardados en      : {carpeta_salida}")
    print("====================================")


# =========================================================
# PROGRAMA PRINCIPAL
# =========================================================

if __name__ == "__main__":

    print("=" * 50)
    print("      SafetyAI")
    print(" Sistema de Detección de Actores Viales")
    print("=" * 50)

    carpeta_actual = os.path.dirname(os.path.abspath(__file__))

    ruta_img = os.path.join(
        carpeta_actual,
        "sample_1.jpg"
    )

    ruta_salida = os.path.join(
        carpeta_actual,
        "resultado.jpg"
    )

    carpeta_recortes = os.path.join(
        carpeta_actual,
        "Recortes_Actores_Viales"
    )

    if os.path.exists(ruta_img):

        resultados = detect_objects_on_road(ruta_img)

        if resultados:
            analyze_objects(
                resultados,
                ruta_img,
                carpeta_recortes,
                ruta_salida
            )

        print("\n✅ Proceso finalizado correctamente.")

    else:
        print(f"\n❌ No se encontró la imagen: {ruta_img}")