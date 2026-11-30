# Deep Vision in Classification Tasks

Este repositorio contiene el desarrollo del proyecto de programación de la asignatura **Redes Neuronales y Deep Learning (07MIAR)**, cuyo objetivo es abordar un problema de clasificación de imágenes mediante técnicas de aprendizaje profundo (*Deep Learning*), utilizando redes neuronales convolucionales (CNN).

El proyecto contempla la implementación, entrenamiento y comparación de dos estrategias: el diseño de una CNN desde cero (*From Scratch*) y el uso de arquitecturas preentrenadas mediante *Transfer Learning* y *Fine-Tuning*. Se aplican diferentes técnicas de regularización y optimización para evaluar el rendimiento de los modelos y determinar cuál ofrece los mejores resultados en la tarea de clasificación.

## Grupo 3

- Cristian David Pedraza Hoyos
- Anthony Patricio Pombosa Burgos
- Jose Fernando Sarmiento Sarmiento
- Maria Jose Vargas Navarro

## Dataset

[Shoe vs Sandal vs Boot Image Dataset (15K Images)](https://www.kaggle.com/datasets/hasibalmuzdadid/shoe-vs-sandal-vs-boot-dataset-15k-images): 15.000 imágenes RGB de calzado repartidas en tres clases equilibradas (*Shoe*, *Sandal* y *Boot*, 5.000 por clase).

Las imágenes se dividen de forma estratificada en entrenamiento (70 %), validación (15 %) y test (15 %) con semilla 42. Todas las soluciones usan la misma partición, por lo que sus resultados en test son comparables.

## Soluciones

| Estrategia | Solución | Responsable | Test accuracy | Test F1 macro |
|---|---|---|---|---|
| 1. From scratch | S1 - CNN tipo VGG | Cristian David Pedraza Hoyos | 0.9671 | 0.97 |
| 1. From scratch | S2 - CNN tipo ResNet-50 | Jose Fernando Sarmiento Sarmiento | 0.9747 | 0.97 |
| 2. Transfer learning | S3 - MobileNetV2 | Anthony Patricio Pombosa Burgos | 0.9889 | 0.9889 |
| 2. Transfer learning | S4 - DenseNet121 | Maria Jose Vargas Navarro | 0.9827 | 0.9827 |
| 2. Transfer learning | S5 - ResNet50 preentrenada | Jose Fernando Sarmiento Sarmiento | **0.9942** | **0.99** |

El análisis detallado de cada solución y las conclusiones finales se encuentran en el notebook.

## Estructura del repositorio

```
07MIAR_Proyecto_Programacion.ipynb   Notebook principal con todas las soluciones ejecutadas
resnet50_build_pretrained.py         Construcción del modelo ResNet50 preentrenado (S5)
resnet50_train_pretrained.py         Entrenamiento del modelo ResNet50 preentrenado (S5)
```

## Ejecución

1. Abrir `07MIAR_Proyecto_Programacion.ipynb` en Google Colab con un entorno de GPU.
2. Ejecutar las celdas en orden. El dataset se descarga automáticamente desde Kaggle mediante `kagglehub`.
3. La solución S5 importa las funciones de `resnet50_build_pretrained.py` y `resnet50_train_pretrained.py`, que deben estar en el directorio de trabajo de Colab.
