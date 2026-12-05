
"""
Fault-Aware SafeNet Model - Complete implementation with FARA attention.
"""

import os
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
try:
    from .fault_aware_attention_corrected import FARACorrectedBlock as FARABlock
    try:
        from .config_fault_aware import *
    except ImportError:
        from .config_production import *
except ImportError:
    from fault_aware_attention_corrected import FARACorrectedBlock as FARABlock
    try:
        from config_fault_aware import *
    except ImportError:
        from config_production import *


class ClassWeightLayer(layers.Layer):
    """
    Layer to hold the learnable beta for class weighting.
    """
    def __init__(self, initial_value=0.1, **kwargs):
        super(ClassWeightLayer, self).__init__(**kwargs)
        self.initial_value = initial_value

    def build(self, input_shape):
        self.beta = self.add_weight(
            name='beta_class_weight',
            shape=(),
            initializer=keras.initializers.Constant(self.initial_value),
            trainable=True
        )
        super(ClassWeightLayer, self).build(input_shape)

    def call(self, inputs):
        # Pass inputs through unchanged
        # The beta is used by the loss function, not the forward pass directly
        return inputs

    def get_config(self):
        config = super(ClassWeightLayer, self).get_config()
        config.update({'initial_value': self.initial_value})
        return config


@keras.utils.register_keras_serializable(package="models")
class SpatialPositionalEmbedding(layers.Layer):
    """
    Explicitly tracked learnable spatial positional embedding for regions.
    Adds a learnable (num_regions, projection_dim) tensor to the temporal features.
    """
    def __init__(self, num_regions: int = 110, projection_dim: int = 128, trainable: bool = True, **kwargs):
        super(SpatialPositionalEmbedding, self).__init__(trainable=trainable, **kwargs)
        self.num_regions = num_regions
        self.projection_dim = projection_dim

    def build(self, input_shape):
        self.pos_emb = self.add_weight(
            name='pos_embedding',
            shape=(self.num_regions, self.projection_dim),
            initializer=keras.initializers.RandomUniform(minval=-0.05, maxval=0.05),
            trainable=self.trainable
        )
        super(SpatialPositionalEmbedding, self).build(input_shape)

    def call(self, inputs):
        # inputs shape: (batch, num_regions, projection_dim)
        return inputs + self.pos_emb

    def get_config(self):
        config = super(SpatialPositionalEmbedding, self).get_config()
        config.update({
            'num_regions': self.num_regions,
            'projection_dim': self.projection_dim,
            'trainable': self.trainable,
        })
        return config



def identity_block(X, f, filters, stage, block):
    """
    ResNet Identity Block
    """
    conv_name_base = 'res' + str(stage) + block + '_branch'
    bn_name_base = 'bn' + str(stage) + block + '_branch'
    F1, F2, F3 = filters

    X_shortcut = X

    X = layers.Conv2D(filters=F1, kernel_size=(1, 1), strides=(1, 1), padding='valid', name=conv_name_base + '2a')(X)
    X = layers.BatchNormalization(axis=3, name=bn_name_base + '2a')(X)
    X = layers.Activation('relu')(X)

    X = layers.Conv2D(filters=F2, kernel_size=(f, f), strides=(1, 1), padding='same', name=conv_name_base + '2b')(X)
    X = layers.BatchNormalization(axis=3, name=bn_name_base + '2b')(X)
    X = layers.Activation('relu')(X)

    X = layers.Conv2D(filters=F3, kernel_size=(1, 1), strides=(1, 1), padding='valid', name=conv_name_base + '2c')(X)
    X = layers.BatchNormalization(axis=3, name=bn_name_base + '2c')(X)

    X = layers.Add()([X, X_shortcut])
    X = layers.Activation('relu')(X)
    return X


def convolutional_block(X, f, filters, stage, block, s=2):
    """
    ResNet Convolutional Block
    """
    conv_name_base = 'res' + str(stage) + block + '_branch'
    bn_name_base = 'bn' + str(stage) + block + '_branch'
    F1, F2, F3 = filters

    X_shortcut = X

    X = layers.Conv2D(filters=F1, kernel_size=(1, 1), strides=(s, s), name=conv_name_base + '2a')(X)
    X = layers.BatchNormalization(axis=3, name=bn_name_base + '2a')(X)
    X = layers.Activation('relu')(X)

    X = layers.Conv2D(filters=F2, kernel_size=(f, f), strides=(1, 1), padding='same', name=conv_name_base + '2b')(X)
    X = layers.BatchNormalization(axis=3, name=bn_name_base + '2b')(X)
    X = layers.Activation('relu')(X)

    X = layers.Conv2D(filters=F3, kernel_size=(1, 1), strides=(1, 1), name=conv_name_base + '2c')(X)
    X = layers.BatchNormalization(axis=3, name=bn_name_base + '2c')(X)

    X_shortcut = layers.Conv2D(F3, (1, 1), strides=(s, s), name=conv_name_base + '1')(X_shortcut)
    X_shortcut = layers.BatchNormalization(axis=3, name=bn_name_base + '1')(X_shortcut)

    X = layers.Add()([X, X_shortcut])
    X = layers.Activation('relu')(X)
    return X


def _load_legacy_checkpoint_weights(model, ckpt_path):
    """Load compatible weights from a legacy TF1 checkpoint using per-layer name matching."""
    checkpoint_prefix = ckpt_path
    if ckpt_path and not os.path.exists(ckpt_path):
        checkpoint_candidates = [
            ckpt_path + '.index',
            ckpt_path + '.meta',
            ckpt_path + '.data-00000-of-00001',
        ]
        if not any(os.path.exists(candidate) for candidate in checkpoint_candidates):
            print(f"[MODEL] No checkpoint files found at prefix {ckpt_path}")
            return 0
        checkpoint_prefix = ckpt_path

    try:
        reader = tf.compat.v1.train.NewCheckpointReader(checkpoint_prefix)
        var_to_shape_map = reader.get_variable_to_shape_map()
    except Exception as e:
        print(f"[MODEL] ❌ Unable to open checkpoint reader: {e}")
        return 0

    loaded_layers = 0
    matched_weight_count = 0
    mismatched_layers = []

    for layer in model.layers:
        if not layer.weights:
            continue

        candidate_weights = []
        missing = False

        for weight in layer.weights:
            local_name = weight.name.split(':')[0]
            param_name = local_name.split('/')[-1]

            # Build a few common legacy TF checkpoint naming patterns.
            candidates = []
            if layer.name:
                candidates.append(f"{layer.name}/{param_name}")
            candidates.extend([
                local_name,
                param_name,
                f"{layer.name}/{local_name}",
            ])

            tensor = None
            for candidate in candidates:
                if candidate in var_to_shape_map:
                    val = reader.get_tensor(candidate)
                    if val.shape == weight.shape:
                        tensor = val
                        break
            if tensor is None:
                missing = True
                mismatched_layers.append((layer.name, local_name, weight.shape))
                break
            candidate_weights.append(tensor)
            matched_weight_count += 1

        if not missing and len(candidate_weights) == len(layer.weights):
            layer.set_weights(candidate_weights)
            loaded_layers += 1

    if loaded_layers > 0:
        print(f"[MODEL] ✅ Loaded compatible weights for {loaded_layers} layers from checkpoint ({matched_weight_count} variables matched).")
    else:
        print("[MODEL] ❌ No compatible layers matched the checkpoint; continuing with random initialization.")

    if mismatched_layers:
        preview = mismatched_layers[:5]
        print("[MODEL] Unmatched layers (first few):")
        for layer_name, var_name, shape in preview:
            print(f"   - {layer_name}/{var_name} -> {shape}")

    return loaded_layers


def create_fault_aware_safenet(num_regions, load_pretrained=True, matrices=None, initial_beta=0.1, enable_projection=False, projection_dim=128, enable_binary_head=False, use_fara=True):
    """
    Create Fault-Aware SafeNet model with optional FARA attention.
    
    Args:
        num_regions: Number of spatial regions
        load_pretrained: Whether to load China pretrained weights
        matrices: Optional dict {'D': D, 'F': F} to set graph matrices during build
        initial_beta: Initial value for learnable beta class weight
        enable_projection: If True, adds contrastive projection head and returns [classifier_output, z_proj]
        projection_dim: Dimensionality of contrastive projection head (default 128)
        enable_binary_head: If True, adds a binary Class 3 detector head (is_high_risk)
        use_fara: If False, skip FARA blocks and build a plain SafeNet baseline
    
    Returns:
        model: Keras Model
        fara_blocks: List of FARA blocks for setting graph matrices
    """
    # Input layers
    input_maps = layers.Input(shape=(WINDOW_SIZE, num_regions, MAP_HEIGHT, MAP_WIDTH, MAP_CHANNELS), name='maps')
    input_feats = layers.Input(shape=(WINDOW_SIZE, num_regions, FEATURE_SIZE), name='features')
    
    # ========== CNN Branch (Process Maps) ==========
    # ========== CNN Branch (ResNet Backbone) ==========
    # Reshape to (batch * window * regions, h, w, c)
    # We use Lambda to merge batch and time/region dimensions because Keras Reshape preserves batch dim
    maps_reshaped = layers.Reshape((WINDOW_SIZE * num_regions, MAP_HEIGHT, MAP_WIDTH, MAP_CHANNELS))(input_maps)
    
    # (batch, T, H, W, C) -> (batch * T, H, W, C)
    x = layers.Lambda(lambda y: tf.reshape(y, (-1, MAP_HEIGHT, MAP_WIDTH, MAP_CHANNELS)), name='flatten_batch_time')(maps_reshaped)
    
    # Initial Conv
    x = layers.Conv2D(32, (7, 7), strides=(2, 2), name='conv1', padding='valid')(x)
    x = layers.BatchNormalization(axis=3, name='bn_conv1')(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D((3, 3), strides=(2, 2))(x)
    
    # Stage 2
    x = convolutional_block(x, f=3, filters=[16, 16, 64], stage=2, block='a', s=1)
    x = identity_block(x, f=3, filters=[16, 16, 64], stage=2, block='b')
    x = identity_block(x, f=3, filters=[16, 16, 64], stage=2, block='c')
    
    # Stage 3
    x = convolutional_block(x, f=3, filters=[32, 32, 128], stage=3, block='a', s=2)
    x = identity_block(x, f=3, filters=[32, 32, 128], stage=3, block='b')
    x = identity_block(x, f=3, filters=[32, 32, 128], stage=3, block='c')
    x = identity_block(x, f=3, filters=[32, 32, 128], stage=3, block='d')
    
    # Pooling & Flatten
    x = layers.AveragePooling2D((2, 2), strides=(2, 2))(x)
    x = layers.Flatten()(x)
    x = layers.Dense(32, activation='relu')(x)
    
    # Reshape back: (batch * T, 32) -> (batch, window, regions, 32)
    # We need to explicitly use the batch size from input if possible, or -1
    # But to reshape back to (batch, window, regions, 32), we can use (-1, WINDOW_SIZE, num_regions, 32)
    x_cnn = layers.Lambda(lambda y: tf.reshape(y, (-1, WINDOW_SIZE, num_regions, 32)), name='restore_batch_time')(x)
    
    # ========== Feature Branch (Process Catalog Features) ==========
    x_feat = layers.Dense(128, activation='relu', name='feat_dense1')(input_feats)
    x_feat = layers.Dense(128, activation='relu', name='feat_dense2')(x_feat)
    x_feat = layers.Dropout(DROPOUT_RATE)(x_feat)
    
    # ========== Fusion ==========
    x = layers.Concatenate(axis=-1)([x_cnn, x_feat])  # (batch, window, regions, 256)
    
    # ========== Temporal Processing (LSTM) ==========
    # Permute to (batch, regions, window, 256)
    x_temporal = layers.Permute((2, 1, 3))(x)
    
    # Apply LSTM to each region's sequence
    x_temporal = layers.TimeDistributed(layers.LSTM(PROJECTION_DIM, return_sequences=False))(x_temporal)
    
    # Reshape back: (batch, regions, projection_dim)
    x = x_temporal
    x = layers.Dropout(DROPOUT_RATE)(x)
    
    # ========== Positional Encoding ==========
    x = SpatialPositionalEmbedding(
        num_regions=num_regions,
        projection_dim=PROJECTION_DIM,
        trainable=True,
        name='spatial_position_embedding'
    )(x)
    x = layers.LayerNormalization(epsilon=1e-6)(x)

    # ========== FARA Transformer Blocks ==========
    fara_blocks = []
    attention_weights_list = []
    
    if use_fara:
        for i in range(TRANSFORMER_LAYERS):
            fara_block = FARABlock(
                num_heads=NUM_HEADS,
                projection_dim=PROJECTION_DIM,
                mlp_units=[PROJECTION_DIM * 2, PROJECTION_DIM],
                dropout_rate=DROPOUT_RATE,
                name=f'fara_block_{i}'
            )
            
            # Set matrices immediately if provided
            if matrices is not None:
                fara_block.set_graph_matrices(matrices['D'], matrices['F'])
                
            fara_blocks.append(fara_block)
            
            x, attn_weights = fara_block(x, training=True)
            attention_weights_list.append(attn_weights)
    else:
        print("[MODEL] Plain SafeNet ablation: FARA blocks disabled.")
    
    # ========== Classification & Representation Head ==========
    x = layers.LayerNormalization(epsilon=1e-6)(x)
    latent_embedding = layers.Dense(256, activation='relu', name='latent_embedding')(x)
    x = layers.Dropout(DROPOUT_RATE)(latent_embedding)
    outputs = layers.Dense(NUM_CLASSES, activation='softmax', name='classifier')(x)

    # Optional binary Class 3 detector head
    if enable_binary_head:
        class3_head = layers.Dense(1, activation='sigmoid', name='class3_head')(latent_embedding)
    else:
        class3_head = None
    
    # Optional Contrastive Projection Head (for SupCon loss)
    if enable_projection:
        z_dense = layers.Dense(projection_dim, activation='relu', name='proj_dense')(latent_embedding)
        z_norm = layers.Lambda(lambda t: tf.math.l2_normalize(t, axis=-1), name='proj_normalized')(z_dense)
    else:
        z_norm = None
    
    # Create initial model to load weights
    model = keras.Model(
        inputs=[input_maps, input_feats],
        outputs=outputs,
        name='FaultAwareSafeNet_Base'
    )

    # Load pretrained weights if requested
    if load_pretrained:
        checkpoint_path = CHINA_CKPT_PATH if 'CHINA_CKPT_PATH' in globals() else CHINA_MODEL_PATH
        print(f"[MODEL] Loading pretrained weights from {checkpoint_path}...")
        try:
            # Attempt 1: Standard load_weights (works only for Keras-native formats)
            model.load_weights(checkpoint_path, by_name=True)
            print("[MODEL] ✅ Pretrained weights loaded (standard method)")
        except Exception as e:
            print(f"[MODEL] ⚠️ Standard load failed: {e}")
            print("[MODEL] Attempting legacy checkpoint restore for matching layers...")
            loaded_layers = _load_legacy_checkpoint_weights(model, checkpoint_path)
            if loaded_layers == 0:
                print("[MODEL] Continuing with random initialization...")

    # Add learnable beta for class weighting
    # We wrap the output in the ClassWeightLayer to ensure it's part of the graph
    cw_layer = ClassWeightLayer(initial_value=initial_beta, name='class_weight_layer')
    outputs = cw_layer(outputs)
    
    # Re-create model with new output(s)
    if enable_projection and enable_binary_head:
        final_outputs = {'classifier': outputs, 'class3_head': class3_head, 'proj_normalized': z_norm}
        model_name = 'FaultAwareSafeNet_DualHead_SupCon'
    elif enable_binary_head:
        final_outputs = {'classifier': outputs, 'class3_head': class3_head}
        model_name = 'FaultAwareSafeNet_DualHead'
    elif enable_projection:
        final_outputs = {'classifier': outputs, 'proj_normalized': z_norm}
        model_name = 'FaultAwareSafeNet_SupCon'
    else:
        final_outputs = outputs
        model_name = 'FaultAwareSafeNet'

    model = keras.Model(
        inputs=[input_maps, input_feats],
        outputs=final_outputs,
        name=model_name
    )
    
    # Attach variables and intermediate layers to model for easy access
    model.beta_class_weight = cw_layer.beta
    model.latent_embedding = latent_embedding
    if enable_projection:
        model.z_projection = z_norm
    if enable_binary_head:
        model.class3_head = class3_head

    return model, fara_blocks


def freeze_backbone(model):
    """
    Freeze convolutional and LSTM layers, keep only FARA and classifier trainable.
    """
    print("[MODEL] Freezing backbone layers...")
    
    frozen_count = 0
    trainable_count = 0
    
    for layer in model.layers:
        layer_name = layer.name.lower()
        
        # Freeze CNN (ResNet) and LSTM layers
        if any(keyword in layer_name for keyword in ['conv', 'batch', 'lstm', 'feat_dense', 'res', 'bn']):
            layer.trainable = False
            frozen_count += 1
        # Keep FARA, position embedding, and classifier trainable
        elif any(keyword in layer_name for keyword in ['fara', 'position', 'classifier', 'layer_normalization', 'dense', 'class_weight']):
            layer.trainable = True
            trainable_count += 1
    
    print(f"[MODEL] Frozen layers: {frozen_count}")
    print(f"[MODEL] Trainable layers: {trainable_count}")
    
    # Print trainable parameters
    trainable_params = sum([tf.size(w).numpy() for w in model.trainable_weights])
    total_params = sum([tf.size(w).numpy() for w in model.weights])
    
    print(f"[MODEL] Trainable parameters: {trainable_params:,} / {total_params:,} "
          f"({100*trainable_params/total_params:.1f}%)")


def set_graph_matrices_for_model(fara_blocks, matrices):
    """
    Set graph matrices for all FARA blocks in the model.
    
    Args:
        fara_blocks: List of FARABlock layers
        matrices: Dict with keys 'D', 'F'
    """
    print("[MODEL] Setting graph matrices for FARA blocks...")
    
    for i, fara_block in enumerate(fara_blocks):
        fara_block.set_graph_matrices(
            matrices['D'],
            matrices['F']
        )
        print(f"[MODEL] Set matrices for FARA block {i}")


def get_fusion_weights_from_model(fara_blocks):
    """
    Extract learned fusion weights from all FARA blocks.
    
    Returns:
        List of dicts containing fusion weights for each block
    """
    all_weights = []
    
    for i, fara_block in enumerate(fara_blocks):
        weights = fara_block.fara_attention.get_fusion_weights()
        all_weights.append(weights)
    
    return all_weights


if __name__ == "__main__":
    # Test model creation
    print("Testing Fault-Aware SafeNet model...")
    
    num_regions = NUM_REGIONS
    
    # Create model
    model, fara_blocks = create_fault_aware_safenet(num_regions, load_pretrained=False)
    
    # Print summary
    print("\n" + "="*80)
    model.summary()
    print("="*80)
    
    # Freeze backbone
    freeze_backbone(model)
    
    # Test forward pass
    batch_size = 2
    dummy_maps = tf.random.normal((batch_size, WINDOW_SIZE, num_regions, MAP_HEIGHT, MAP_WIDTH, MAP_CHANNELS))
    dummy_feats = tf.random.normal((batch_size, WINDOW_SIZE, num_regions, FEATURE_SIZE))
    
    # Set dummy graph matrices
    D = np.random.rand(num_regions, num_regions).astype(np.float32)
    F = (np.random.rand(num_regions, num_regions) > 0.8).astype(np.float32)
    
    matrices = {'D': D, 'F': F}
    set_graph_matrices_for_model(fara_blocks, matrices)
    
    # Forward pass
    outputs = model([dummy_maps, dummy_feats], training=True)
    
    print(f"\nOutput shape: {outputs.shape}")
    print(f"Expected: ({batch_size}, {num_regions}, {NUM_CLASSES})")
    
    # Check fusion weights
    fusion_weights = get_fusion_weights_from_model(fara_blocks)
    print(f"\nFusion weights from {len(fusion_weights)} FARA blocks:")
    for i, weights in enumerate(fusion_weights):
        print(f"  Block {i}:")
        for k, v in weights.items():
            print(f"    {k}: {v:.4f}")
    
    print("\n✅ Model test passed!")
