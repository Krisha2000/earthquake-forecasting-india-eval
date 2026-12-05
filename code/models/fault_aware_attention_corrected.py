"""
Fault-Aware Region-Adaptive Attention (FARA) Layer - Corrected Implementation.

This module provides the mathematically and computationally corrected FARA layer.
Fix: Prevents the zero-distance diagonal (D_ii = 0) from blowing up the inverse-distance
matrix (inv_dist_ii = 1 / epsilon = 1e6) and saturating softmax into the identity matrix.

Structural priors (distance decay and fault connectivity) strictly govern inter-regional
relationships (i != j), while intra-regional self-attention (i == j) is learned via
data-driven Query-Key dot products.
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


class FARACorrectedAttention(layers.Layer):
    """
    Fault-Aware Region-Adaptive Attention (Corrected).
    
    Mathematical formulation:
    
    b_ij = beta_0 + beta_1 * ((1 - delta_ij) / (d_ij + epsilon)) + beta_2 * c_ij
    
    scores = (Q @ K^T) / sqrt(d_k) + b_ij
    alpha = softmax(scores)
    output = alpha @ V
    
    where:
      - d_ij: Great-circle distance between regions (D matrix)
      - c_ij: Fault connectivity between regions (F matrix, c_ii = 0)
      - delta_ij: Kronecker delta (delta_ii = 1, delta_ij = 0 for i != j)
      - beta_0, beta_1, beta_2: Trainable scalar coefficients
    """
    
    def __init__(self, num_heads, key_dim, **kwargs):
        super(FARACorrectedAttention, self).__init__(**kwargs)
        
        self.num_heads = num_heads
        self.key_dim = key_dim
        
        # Standard Q, K, V projections
        self.q_proj = layers.Dense(num_heads * key_dim, name='q_proj')
        self.k_proj = layers.Dense(num_heads * key_dim, name='k_proj')
        self.v_proj = layers.Dense(num_heads * key_dim, name='v_proj')
        self.output_proj = layers.Dense(num_heads * key_dim, name='output_proj')
        
        # Trainable coefficients (Initialized to small values)
        # beta_0: Global bias
        self.beta_0 = self.add_weight(
            name='beta_0',
            shape=(),
            initializer='zeros',
            trainable=True
        )
        
        # beta_1: Distance weight
        self.beta_1 = self.add_weight(
            name='beta_1',
            shape=(),
            initializer=keras.initializers.Constant(0.1),
            trainable=True
        )
        
        # beta_2: Fault weight
        self.beta_2 = self.add_weight(
            name='beta_2',
            shape=(),
            initializer=keras.initializers.Constant(0.1),
            trainable=True
        )
        
        # Graph matrices (set externally)
        self.D = None  # Distance
        self.F = None  # Fault connectivity
    
    def set_graph_matrices(self, D, F):
        """
        Set the graph matrices for geological bias.
        
        Args:
            D: Distance matrix (num_regions, num_regions)
            F: Fault connectivity matrix (num_regions, num_regions)
        """
        self.D = tf.constant(D, dtype=tf.float32)
        self.F = tf.constant(F, dtype=tf.float32)
    
    def get_fusion_weights(self):
        """
        Get current learned coefficients.
        """
        return {
            'beta_0 (bias)': float(keras.backend.get_value(self.beta_0)),
            'beta_1 (dist)': float(keras.backend.get_value(self.beta_1)),
            'beta_2 (fault)': float(keras.backend.get_value(self.beta_2))
        }
    
    def call(self, x, training=False):
        """
        Forward pass.
        """
        batch_size = tf.shape(x)[0]
        num_regions = tf.shape(x)[1]
        
        # Project to Q, K, V
        Q = self.q_proj(x)  # (batch, regions, num_heads * key_dim)
        K = self.k_proj(x)
        V = self.v_proj(x)
        
        # Reshape for multi-head attention
        Q = tf.reshape(Q, [batch_size, num_regions, self.num_heads, self.key_dim])
        Q = tf.transpose(Q, [0, 2, 1, 3])  # (batch, heads, regions, key_dim)
        
        K = tf.reshape(K, [batch_size, num_regions, self.num_heads, self.key_dim])
        K = tf.transpose(K, [0, 2, 1, 3])
        
        V = tf.reshape(V, [batch_size, num_regions, self.num_heads, self.key_dim])
        V = tf.transpose(V, [0, 2, 1, 3])
        
        # Scaled dot-product attention scores
        scores = tf.matmul(Q, K, transpose_b=True)  # (batch, heads, regions, regions)
        scores = scores / tf.math.sqrt(tf.cast(self.key_dim, tf.float32))
        
        # Add geological bias if matrices are set
        if self.D is not None:
            epsilon = 1e-6
            
            # Mask out diagonal so D_ii = 0 does not produce infinite inverse-distance bias.
            # Structural spatial prior applies strictly to inter-regional pairs (i != j).
            mask_off_diag = 1.0 - tf.eye(tf.shape(self.D)[0], dtype=self.D.dtype)
            inv_dist = mask_off_diag / (self.D + epsilon)
            
            bias = self.beta_0 + (self.beta_1 * inv_dist) + (self.beta_2 * self.F)
            
            # Broadcast to (batch, heads, regions, regions)
            bias = tf.expand_dims(bias, 0)  # (1, regions, regions)
            bias = tf.expand_dims(bias, 0)  # (1, 1, regions, regions)
            
            # Add to attention scores
            scores = scores + bias
        
        # Softmax to get attention weights
        attention_weights = tf.nn.softmax(scores, axis=-1)  # (batch, heads, regions, regions)
        
        # Apply attention to values
        output = tf.matmul(attention_weights, V)  # (batch, heads, regions, key_dim)
        
        # Reshape back
        output = tf.transpose(output, [0, 2, 1, 3])  # (batch, regions, heads, key_dim)
        output = tf.reshape(output, [batch_size, num_regions, self.num_heads * self.key_dim])
        
        # Output projection
        output = self.output_proj(output)
        
        return output, attention_weights


class FARACorrectedBlock(layers.Layer):
    """
    Complete FARA Transformer Block (Corrected).
    """
    
    def __init__(self, num_heads, projection_dim, mlp_units, dropout_rate=0.1, **kwargs):
        super(FARACorrectedBlock, self).__init__(**kwargs)
        
        self.num_heads = num_heads
        self.projection_dim = projection_dim
        self.key_dim = projection_dim // num_heads
        
        # Corrected FARA attention
        self.fara_attention = FARACorrectedAttention(
            num_heads=num_heads,
            key_dim=self.key_dim,
            name='fara_attention'
        )
        
        # Layer normalization
        self.norm1 = layers.LayerNormalization(epsilon=1e-6, name='norm1')
        self.norm2 = layers.LayerNormalization(epsilon=1e-6, name='norm2')
        
        # MLP
        self.mlp = keras.Sequential([
            layers.Dense(mlp_units[0], activation='relu', name='mlp_dense1'),
            layers.Dropout(dropout_rate),
            layers.Dense(mlp_units[1], name='mlp_dense2'),
            layers.Dropout(dropout_rate)
        ], name='mlp')
    
    def set_graph_matrices(self, D, F):
        """Pass graph matrices to FARA attention."""
        self.fara_attention.set_graph_matrices(D, F)
    
    def call(self, x, training=False):
        """Forward pass."""
        # FARA attention with residual
        x_norm = self.norm1(x)
        attn_output, attn_weights = self.fara_attention(x_norm, training=training)
        x = x + attn_output
        
        # MLP with residual
        x_norm = self.norm2(x)
        mlp_output = self.mlp(x_norm, training=training)
        x = x + mlp_output
        
        return x, attn_weights


# Backwards compatibility aliases
FARAAttention = FARACorrectedAttention
FARABlock = FARACorrectedBlock
