"""
ENTRENAMIENTO TRANSFER LEARNING - Función train_pretrained_model
Entrena modelos preentrenados con gráficos y evaluación automática
"""

from tensorflow.keras import callbacks
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np


def train_pretrained_model(model, techniques, X_train, y_train, X_val, y_val,
                           epochs=20, batch_size=32, verbose=1,
                           da_params=None, es_params=None,
                           auto_plot=True, auto_evaluate=True):
    """
    Entrena un modelo preentrenado con gráficos y evaluación automática.
    
    Parámetros:
    -----------
    model : keras.Model
        Modelo construido con build_pretrained_model()
        
    techniques : list
        Lista de strings indicando técnicas a aplicar. Ej: ['da', 'es']
        - 'da': Data Augmentation
        - 'es': Early Stopping
        
    X_train, y_train : numpy.ndarray
        Datos de entrenamiento (ya preprocesados con preprocess_input)
        
    X_val, y_val : numpy.ndarray
        Datos de validación (ya preprocesados con preprocess_input)
        
    epochs : int
        Número de épocas (default: 20)
        
    batch_size : int
        Tamaño del batch (default: 32)
        
    verbose : int
        Nivel de verbosidad (default: 1)
        
    da_params : dict, optional
        Parámetros para Data Augmentation. Si None, usa defaults:
        {
            'rotation_range': 20,
            'width_shift_range': 0.2,
            'height_shift_range': 0.2,
            'horizontal_flip': True,
            'zoom_range': 0.2,
            'fill_mode': 'nearest'
        }
        
    es_params : dict, optional
        Parámetros para Early Stopping. Si None, usa defaults:
        {
            'monitor': 'val_loss',
            'patience': 5,
            'restore_best_weights': True,
            'verbose': 1
        }
        
    auto_plot : bool
        Si True, genera gráficos automáticamente (default: True)
        
    auto_evaluate : bool
        Si True, muestra métricas automáticamente (default: True)
    
    Returns:
    --------
    history : keras.callbacks.History
        Objeto History con el historial de entrenamiento
    """
    
    # Normalizar técnicas a minúsculas
    techniques = [t.lower() for t in techniques]
    
    # Verificar técnicas de entrenamiento
    use_da = 'da' in techniques
    use_es = 'es' in techniques
    
    # Configurar Data Augmentation
    train_datagen = None
    if use_da:
        if da_params is None:
            da_params = {
                'rotation_range': 20,
                'width_shift_range': 0.2,
                'height_shift_range': 0.2,
                'horizontal_flip': True,
                'zoom_range': 0.2,
                'fill_mode': 'nearest'
            }
        train_datagen = ImageDataGenerator(**da_params)
    
    # Configurar callbacks
    callback_list = []
    if use_es:
        if es_params is None:
            es_params = {
                'monitor': 'val_loss',
                'patience': 5,
                'restore_best_weights': True,
                'verbose': 1
            }
        early_stopping = callbacks.EarlyStopping(**es_params)
        callback_list.append(early_stopping)
    
    # Entrenar modelo
    print(f"\n{'='*70}")
    print(f"INICIANDO ENTRENAMIENTO - {model.name}")
    print(f"{'='*70}")
    print(f"Técnicas activas: {', '.join([t.upper() for t in techniques])}")
    print(f"Épocas: {epochs}")
    print(f"Batch size: {batch_size}")
    print(f"Data Augmentation: {'SÍ' if use_da else 'NO'}")
    print(f"Early Stopping: {'SÍ' if use_es else 'NO'}")
    print(f"{'='*70}\n")
    
    if use_da:
        # Entrenamiento con Data Augmentation
        history = model.fit(
            train_datagen.flow(X_train, y_train, batch_size=batch_size),
            steps_per_epoch=len(X_train) // batch_size,
            validation_data=(X_val, y_val),
            epochs=epochs,
            callbacks=callback_list if callback_list else None,
            verbose=verbose
        )
    else:
        # Entrenamiento sin Data Augmentation
        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callback_list if callback_list else None,
            verbose=verbose
        )
    
    # ═══════════════════════════════════════════════════════════════════
    # GRÁFICOS AUTOMÁTICOS
    # ═══════════════════════════════════════════════════════════════════
    
    if auto_plot:
        # Extraer métricas
        acc = history.history['accuracy']
        val_acc = history.history['val_accuracy']
        loss = history.history['loss']
        val_loss = history.history['val_loss']
        epochs_range = range(len(acc))
        
        # Crear gráficas
        plt.figure(figsize=(14, 5))
        
        # Subplot 1: Accuracy
        plt.subplot(1, 2, 1)
        plt.plot(epochs_range, acc, label='Training Accuracy', linewidth=2)
        plt.plot(epochs_range, val_acc, label='Validation Accuracy', linewidth=2)
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.title(f'Training and Validation Accuracy - {model.name}')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Subplot 2: Loss
        plt.subplot(1, 2, 2)
        plt.plot(epochs_range, loss, label='Training Loss', linewidth=2)
        plt.plot(epochs_range, val_loss, label='Validation Loss', linewidth=2)
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title(f'Training and Validation Loss - {model.name}')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    # ═══════════════════════════════════════════════════════════════════
    # EVALUACIÓN AUTOMÁTICA
    # ═══════════════════════════════════════════════════════════════════
    
    if auto_evaluate:
        # Predicciones
        y_val_pred_prob = model.predict(X_val, verbose=0)
        y_val_pred = (y_val_pred_prob > 0.5).astype(int).flatten()
        
        # Reporte de clasificación
        print("\n" + "="*70)
        print(f"REPORTE DE CLASIFICACIÓN - {model.name}")
        print("="*70)
        print(classification_report(y_val, y_val_pred, target_names=['Non-Smile', 'Smile']))
        
        # Matriz de confusión
        cm = confusion_matrix(y_val, y_val_pred)
        print("\nMATRIZ DE CONFUSIÓN:")
        print(cm)
        print(f"\nVerdaderos Negativos (Non-Smile correctos): {cm[0,0]}")
        print(f"Falsos Positivos (Non-Smile predichos como Smile): {cm[0,1]}")
        print(f"Falsos Negativos (Smile predichos como Non-Smile): {cm[1,0]}")
        print(f"Verdaderos Positivos (Smile correctos): {cm[1,1]}")
        
        # Métricas finales
        acc = history.history['accuracy']
        val_acc = history.history['val_accuracy']
        loss = history.history['loss']
        val_loss = history.history['val_loss']
        
        print(f"\n{'='*70}")
        print(f"MÉTRICAS FINALES DEL ENTRENAMIENTO")
        print(f"{'='*70}")
        print(f"\nTraining Accuracy: {acc[-1]:.4f}")
        print(f"Validation Accuracy: {val_acc[-1]:.4f}")
        print(f"Training Loss: {loss[-1]:.4f}")
        print(f"Validation Loss: {val_loss[-1]:.4f}")
        print(f"Épocas completadas: {len(acc)}")
        print(f"{'='*70}\n")
    
    return history
