"""
CONSTRUCCIÓN DE MODELOS PREENTRENADOS - Función build_pretrained_model
Construye modelos con Transfer Learning usando arquitecturas preentrenadas de ImageNet
"""

from tensorflow.keras import models, layers, optimizers, regularizers
from tensorflow.keras.applications import ResNet50, Xception


def build_pretrained_model(architecture, techniques, input_shape=(224, 224, 3),
                           num_classes=3, dense_units=256, dropout_rate=0.5,
                           dropout_rate_dense=0.6, l1_reg=0.01, l2_reg=0.01,
                           trainable_base=False, loss_type='sparse_categorical_crossentropy'):
    """
    Construye un modelo con Transfer Learning usando arquitecturas preentrenadas.
    
    Parámetros:
    -----------
    architecture : str
        Arquitectura a utilizar: 'resnet50' o 'xception'
        
    techniques : list
        Lista de strings indicando técnicas a aplicar. Ej: ['bn', 'do', 'l1']
        - 'bn': Batch Normalization
        - 'do': Dropout
        - 'l1': Regularización L1
        - 'l2': Regularización L2
        
    input_shape : tuple
        Shape de entrada de las imágenes (height, width, channels)
        Para ResNet50 y Xception se recomienda (224, 224, 3) o mayor

    num_classes : int
        Número de clases a predecir (default: 3)
        
    dense_units : int
        Unidades en la capa densa del clasificador (default: 256)
        
    dropout_rate : float
        Tasa de dropout después de GlobalAveragePooling (default: 0.5)
        
    dropout_rate_dense : float
        Tasa de dropout para capas densas (default: 0.6)
        
    l1_reg : float
        Factor de regularización L1 (default: 0.01)
        
    l2_reg : float
        Factor de regularización L2 (default: 0.01)
        
    trainable_base : bool
        Si True, permite entrenar la base preentrenada (Fine-tuning)
        Si False, congela la base (Transfer Learning)
        (default: False)

    loss_type : str
        Función de pérdida: 'sparse_categorical_crossentropy' (etiquetas enteras 0, 1, 2)
        o 'categorical_crossentropy' (etiquetas one-hot [1, 0, 0])
    
    Returns:
    --------
    model : keras.Model
        Modelo compilado con la arquitectura especificada
    """
    
    # Normalizar técnicas a minúsculas
    techniques = [t.lower() for t in techniques]
    architecture = architecture.lower()
    
    # Verificar técnicas
    use_bn = 'bn' in techniques
    use_dropout = 'do' in techniques
    use_l1 = 'l1' in techniques
    use_l2 = 'l2' in techniques
    
    # Configurar regularizer
    kernel_reg = None
    if use_l1 and use_l2:
        kernel_reg = regularizers.L1L2(l1=l1_reg, l2=l2_reg)
    elif use_l1:
        kernel_reg = regularizers.L1(l1_reg)
    elif use_l2:
        kernel_reg = regularizers.L2(l2_reg)
    
    # ===== CARGAR BASE PREENTRENADA =====
    if architecture == 'resnet50':
        base_model = ResNet50(
            weights='imagenet',
            include_top=False,
            input_shape=input_shape
        )
        model_name_prefix = 'ResNet50'
    elif architecture == 'xception':
        base_model = Xception(
            weights='imagenet',
            include_top=False,
            input_shape=input_shape
        )
        model_name_prefix = 'Xception'
    else:
        raise ValueError(f"Arquitectura '{architecture}' no soportada. Use 'resnet50' o 'xception'")
    
    # Congelar o descongelar base según parámetro
    base_model.trainable = trainable_base
    
    # Crear nombre del modelo
    tech_str = '_'.join([t.upper() for t in techniques]) if techniques else 'BASE'
    mode_str = 'FT' if trainable_base else 'TL'  # FT=Fine-Tuning, TL=Transfer-Learning
    model_name = f'{model_name_prefix}_{mode_str}_{tech_str}'
    
    # ===== CONSTRUIR MODELO =====
    model = models.Sequential(name=model_name)
    
    # Base preentrenada
    model.add(base_model)
    
    # Global Average Pooling (reduce dimensiones espaciales)
    model.add(layers.GlobalAveragePooling2D())
    
    # Dropout después de pooling
    if use_dropout:
        model.add(layers.Dropout(dropout_rate))
    
    # Capa densa intermedia
    model.add(layers.Dense(
        dense_units,
        kernel_regularizer=kernel_reg
    ))
    
    # Aplicar Activation y BN en capa densa
    if use_bn:
        model.add(layers.Activation('relu'))
        model.add(layers.BatchNormalization())
    else:
        model.add(layers.Activation('relu'))
    
    # Dropout en capa densa
    if use_dropout:
        model.add(layers.Dropout(dropout_rate_dense))
    
    # Capa de salida (clasificación multiclase)
    if num_classes == 2:
        model.add(layers.Dense(1, activation='sigmoid'))
        selected_loss = 'binary_crossentropy'
    else:
        model.add(layers.Dense(num_classes, activation='softmax'))
        selected_loss = loss_type
    
    # Compilación
    model.compile(
        optimizer=optimizers.Adam(learning_rate=0.0001),  # LR más bajo para fine-tuning
        loss=selected_loss,
        metrics=['accuracy']
    )
    
    return model


def unfreeze_model(model, layers_to_unfreeze=20, loss_type='sparse_categorical_crossentropy'):
    """
    Descongela las últimas capas de un modelo para Fine-Tuning.
    
    Parámetros:
    -----------
    model : keras.Model
        Modelo con base congelada
        
    layers_to_unfreeze : int
        Número de capas a descongelar desde el final de la base
        (default: 20)

    loss_type : str
        Función de pérdida acorde al modelo original
        (default: 'sparse_categorical_crossentropy')
    
    Returns:
    --------
    model : keras.Model
        Modelo con capas descongeladas
    """
    # Obtener la base preentrenada (primera capa del Sequential)
    base_model = model.layers[0]
    
    # Descongelar la base
    base_model.trainable = True
    
    # Congelar todas excepto las últimas 'layers_to_unfreeze'
    for layer in base_model.layers[:-layers_to_unfreeze]:
        layer.trainable = False
    
    # Recompilar con learning rate más bajo para fine-tuning
    model.compile(
        optimizer=optimizers.Adam(learning_rate=0.00001),  # LR 10x más bajo
        loss=loss_type,
        metrics=['accuracy']
    )
    
    print(f"\n{'='*70}")
    print(f"MODELO DESCONGELADO PARA FINE-TUNING")
    print(f"{'='*70}")
    print(f"Capas descongeladas: {layers_to_unfreeze}")
    print(f"Learning rate: 0.00001")
    print(f"{'='*70}\n")
    
    return model