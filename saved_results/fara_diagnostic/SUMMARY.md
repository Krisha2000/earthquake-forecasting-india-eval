# FARA diagnostic

GPU: /physical_device:GPU:0 (NVIDIA GeForce RTX 5090)
Versions: {'python': '3.13.3', 'tensorflow': '2.21.0', 'keras': '3.15.1', 'numpy': '2.5.3'}
Input: origin 2020-01-01, cache index 5844, test origin index 0
Input SHA-256: f9b1f6438118363856996f9aa7b9f9f954b25325e8b94ea4d059b00456280b9c

All six requested artifact SHA-256 checks passed.
Exactly three model forward passes were made.

## pass1 vs pass2

- final softmax: max absolute difference 0; argmax discrepancies 0.
- fara_block_0: max absolute difference 0; argmax discrepancies 0.
- fara_block_1: max absolute difference 0; argmax discrepancies 0.
- fara_block_2: max absolute difference 0; argmax discrepancies 0.

## pass1 vs pass3

- final softmax: max absolute difference 0.731572509; argmax discrepancies 22.
- fara_block_0: max absolute difference 3.54031706; argmax discrepancies 88.
- fara_block_1: max absolute difference 3.86603212; argmax discrepancies 107.
- fara_block_2: max absolute difference 3.36172748; argmax discrepancies 101.

## Dropout training arguments

- Pass 1 (outer training=False): {'fara_block_0/dropout_0': False, 'fara_block_0/dropout_1': False, 'fara_block_1/dropout_0': False, 'fara_block_1/dropout_1': False, 'fara_block_2/dropout_0': False, 'fara_block_2/dropout_1': False}
- Pass 2 (outer training=False): {'fara_block_0/dropout_0': False, 'fara_block_0/dropout_1': False, 'fara_block_1/dropout_0': False, 'fara_block_1/dropout_1': False, 'fara_block_2/dropout_0': False, 'fara_block_2/dropout_1': False}
- Pass 3 (outer training=True): {'fara_block_0/dropout_0': True, 'fara_block_0/dropout_1': True, 'fara_block_1/dropout_0': True, 'fara_block_1/dropout_1': True, 'fara_block_2/dropout_0': True, 'fara_block_2/dropout_1': True}

## Interpretation limits

- Pass 1 versus 3 changes all layers controlled by outer training, including batch normalization and other dropout; output differences do not isolate FARA dropout.
- Pass 1 versus 2 detects realized stochastic variation but identical outputs alone do not prove dropout is disabled.
- Dropout training arguments are reported as observed during eager calls. In-memory batch-normalization state may change on the final training=True pass; no weights are saved.
