import numpy as np
from tensorflow import keras

class FaultAwareDataGenerator(keras.utils.Sequence):
    """Generates data for Keras on the fly to avoid memory issues."""
    
    def __init__(self, X_static, X_dynamic, X_feats, y, batch_size, window_size=10, shuffle=True, custom_indices=None, exclude_classes=None, dual_target=False, supcon_target=False, seed=None):
        self.X_static = X_static   # (H, W, 4) - Geology + Faults
        self.X_dynamic = X_dynamic # (T, H, W, 1) - Earthquake Density
        self.X_feats = X_feats
        self.y = y
        self.batch_size = batch_size
        self.window_size = window_size
        self.shuffle = shuffle
        self._rng = np.random.RandomState(seed) if seed is not None else np.random
        self.exclude_classes = exclude_classes
        self.dual_target = dual_target
        self.supcon_target = supcon_target
        
        if custom_indices is not None:
            self.indices = np.asarray(custom_indices).copy()
            print(f"   [Generator] Using custom indices (Length: {len(self.indices)})")
        else:
            # Generate all valid start indices
            all_indices = np.arange(len(self.y) - self.window_size + 1)
            
            if self.exclude_classes:
                print(f"   [Generator] Filtering out classes: {self.exclude_classes}")
                filtered_indices = []
                for i in all_indices:
                    # Get label for this window (label is at the last step of the window)
                    label_idx = i + self.window_size - 1
                    # Label is (Regions, 1). We check if ANY region has the excluded class?
                    # Or usually we classify the whole window based on the max magnitude.
                    # Let's assume y contains class labels (0, 1, 2, 3).
                    # We check the max class in the frame.
                    max_class = np.max(self.y[label_idx])
                    
                    if max_class not in self.exclude_classes:
                        filtered_indices.append(i)
                
                self.indices = np.array(filtered_indices)
                print(f"   [Generator] Filtered indices: {len(all_indices)} -> {len(self.indices)}")
            else:
                self.indices = all_indices
            
        self.on_epoch_end()

    def __len__(self):
        """Denotes the number of batches per epoch (including partial remainder batch)"""
        return int(np.ceil(len(self.indices) / self.batch_size))

    def __getitem__(self, index):
        """Generate one batch of data"""
        # Generate indexes of the batch
        batch_indices = self.indices[index*self.batch_size:(index+1)*self.batch_size]

        # Generate data
        X, y = self.__data_generation(batch_indices)

        if self.dual_target:
            binary_y = (y.astype(np.int32) > 2).astype(np.float32)
            binary_y = np.expand_dims(binary_y, axis=-1)
            return X, {'classifier': y, 'class3_head': binary_y, 'proj_normalized': y}
        elif self.supcon_target:
            return X, {'classifier': y, 'proj_normalized': y}
        return X, y

    def on_epoch_end(self):
        """Updates indexes after each epoch"""
        if self.shuffle:
            self._rng.shuffle(self.indices)

    def __data_generation(self, batch_indices):
        """Generates data containing batch_size samples"""
        # Initialization
        X_maps_batch = []
        X_feats_batch = []
        y_batch = []

        # X_static is (Regions, H, W, 4). We need (Window, Regions, H, W, 4) for each sample.
        
        # Expand dims to (1, Regions, H, W, 4)
        static_expanded = np.expand_dims(self.X_static, axis=0)
        
        for i in batch_indices:
            # Dynamic part: (Window, Regions, H, W, 1)
            dynamic_window = self.X_dynamic[i:i+self.window_size]
            
            # Static part: Repeat (1, R, H, W, 4) -> (Window, R, H, W, 4)
            static_repeated = np.tile(static_expanded, (self.window_size, 1, 1, 1, 1))
            
            # Concatenate: (Window, R, H, W, 5)
            combined_map = np.concatenate([static_repeated, dynamic_window], axis=-1)
            
            X_maps_batch.append(combined_map)
            X_feats_batch.append(self.X_feats[i:i+self.window_size])
            y_batch.append(self.y[i+self.window_size-1])

        # Return as dictionary matching input layer names
        X_batch = {
            'maps': np.array(X_maps_batch),
            'features': np.array(X_feats_batch)
        }
        
        return X_batch, np.array(y_batch)
