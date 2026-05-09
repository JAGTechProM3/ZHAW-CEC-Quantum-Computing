import torch
import torch.nn as nn
import torch.optim as optim
import sys

import numpy as np
from numpy import genfromtxt
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from numpy.linalg import norm
import math
from termcolor import colored

from sklearn.preprocessing import MinMaxScaler
import time
import seaborn as sns

# for Autoencoder
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.models import load_model
from tensorflow.keras.callbacks import EarlyStopping

if torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"

from sklearn.decomposition import PCA

from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2 as Sampler, Batch
from qiskit import transpile

#-----------------------------------------------------
# Constants:
# With 16 qbits the simulator tracks a vector[] of size 2^16 = 65'536, 65k amplitudes ɑ
# Going to 25 qbits gives 33'554'432, 33m amplitudes ɑ to track (512 x)
# 16 for simulator and e.g. 25 for quantum hardware (IBM)
#-----------------------------------------------------
QBITS = 16 # 36, use 16, 64 for simulation, 25 only for real hardware use
SHOTS = 1024 # 1024, 2048 10 digit[0..9] templates x 30 images x 512 shots = 153'600 circuit evaluations
USEQUANTUMCOMPUTER = 0
# Train samples used from autoencoder (28x28=784)
TRAIN_ITEMSUSED = 25000  # 80000, 15625, 1600, 900
# Test samples with quantum circuits processed (QBITS features input from autoencoder)
TEST_ITEMSUSED = 900 # 121, 10000, 900, 100 * 100, use power of two and even number e.g. 16, 36, 64 or 100 for 6x6 or 10x10 displaying

# -----------------------------------------------------
# Stored some results
# -----------------------------------------------------
# Quantum(36) classified score = 45.22%, Baseline: Cosine similarity(36 features) classified score = 40.89%
# Qubits = 36, Shots = 1024, Train items used =80000, Test items used = 900

# Quantum(24) classified score = 48.67%, Baseline: Cosine similarity(24 features) classified score = 40.78%
# Qubits = 24, Shots = 1024, Train items used =80000, Test items used = 900

# Quantum(16) classified score = 50.89%, Baseline: Cosine similarity(16 features) classified score = 41.67%
# Qubits = 16, Shots = 1024, Train items used =80000, Test items used = 900
# Quantum(16) classified score = 48.11%, Baseline: Cosine similarity(16 features) classified score = 41.22%
# Qubits = 16, Shots = 1024, Train items used =80000, Test items used = 900

# Quantum(8) classified score = 45.22%, Baseline: Cosine similarity(8 features) classified score = 42.00%
# Qubits = 8, Shots = 1024, Train items used =80000, Test items used = 900



# -----------------------------------------------------
# Quantum simulator specifically optimized for high qubit counts
# by using Tensor Networks (MPS) - Matrix Product State
# -----------------------------------------------------
if USEQUANTUMCOMPUTER == 0:
    mps_sim = AerSimulator(method='matrix_product_state', matrix_product_state_max_bond_dimension=128, device="CPU", max_parallel_threads=0)
#-----------------------------------------------------
# Quantum real hardware; get token from IBM Q Webpage
# (no credits left)
#-----------------------------------------------------
else:
    # Speichern der Anmeldedaten lokal mit diesem Code
    QiskitRuntimeService.save_account(channel="ibm_quantum_platform", overwrite=True, token="pBWFakIFyonYVnHdAoJ8_QLjHQ2otmVTBLzhLIadPymF")
    # Run every time you need the service - Initialize Service
    service = QiskitRuntimeService()
    # backend = service.backend("ibm_fez")  # or any available backend
    backend = service.least_busy(simulator=False, operational=True, min_num_qubits=QBITS)
    print(f"Backend running on {backend.name}")

#-----------------------------------------------------
# Implemented a Quantum Nearest-Centroid Classifier
#
# - test digit images → compare to 10 digit templates (average of train data)
#
# - Image (28x28 = 784 pixel values i.e. features)
#    ↓
# - Autoencoder  → latent z
# + ---------------------- + --------------------- +
# | PCA                    | Autoencoder (AE)      |
# | ---------------------- | --------------------- |
# | Linear                 | Nonlinear             |
# | Orthogonal axes        | Learned features      |
# | No feature interaction | Encodes correlations  |
# | Bad for entanglement   | Better for entangl.   |
# +------------------------------------------------+
#    ↓
# - e.g. 16 features
#    ↓
# - Dual qauantum feature maps for entanglement
#   (ring, fabric or data adaptive topology - corr(z-features), outer(freatures, features)
#    ↓
# - Template circuits (digits 0–9)
#    ↓
# - Fidelity kernel (Hilbert space)
#    ↓
# - argmax classifier - nearest Centroid Classifier
#
# Nearest-Centroid Kernel Classifier Method in Hilbert space
#  - Classical: k(x,y) = x*y
#  - Quantum: k(x,y)=∣⟨ψ(x)∣ψ(y)⟩∣^2
#
# digit(x) = argmax(d) ∣⟨ψ(x)∣ψ(μd)⟩∣^2 (of inner product)
# - x = Autoencoder features of the input image (test with e.g. 30 images [0..9])
# - μd = average Autoencoder vector for digit d, the template (trained on e.g. 30 images [0..9])
# - ∣ψ(x)⟩ = quantum state encoding of features
#   - feature map embeds digits into a Hilbert space: x → ∣ψ(x)⟩
#   - choose the nearest template in Hilbert space: d(x,y) = 1 − ∣⟨ψ(x)∣ψ(y)⟩∣^2
#
# (Hilbert space: an abstract, typically infinite-dimensional,
# vector space equipped with an inner product that allows for measuring lengths and angles.)
#
# Quantum circuit implementation: |0> --U(x)----U(μd)†----measure
# - Rz feature encoding using H|0> and rotations; 0 → |0⟩, π → |1⟩
# - Fabric like CNOT() links creates interactions: RZ(θi) ⊗ RZ(θj)
# - Low input impedance (-> phase kickback)#
# - Prob.(0...0) = ∣⟨ψ(μd)∣ψ(x)⟩∣^2 is the quantum fidelity
# -----------------------------------------------------

#-----------------------------------------------------
# DATA: 30 images, 784 pixel grey-scale values 0...255 in [] each
# need to reshape into (28 * 28) matrix for display
#-----------------------------------------------------
# train_images = genfromtxt('./train_images.csv', delimiter=',')
# array([   0.,    0.,    0.,    0.,    0.,    8.,  658., 1248., 1387.,
#        1597., 2274., 2460., 1468., 1401., 1737., 1677., 1797., 1981.,
#        1653., 1293., 1263., 1663., 1565.,  543.,    6.,    0.,    0.,
#           0.]) shape=(30, 784))
# train_labels = genfromtxt('./train_labels.csv', delimiter=',')
# array([1., 0., 1., 4., 0., 0., 7., 3., 5., 3., 8., 9., 1., 3., 3., 1., 2.,
#        # 0., 7., 5., 8., 6., 2., 0., 2., 3., 6., 9., 9., 7.])

#-----------------------------------------------------
# INPUT MNIST: 60k train and 10k test images, 784 pixels (28 * 28)
#-----------------------------------------------------
# train_images = genfromtxt('./mnist_train_images.csv', delimiter=',') #  (60000, 784)!
# train_labels = genfromtxt('./mnist_train_labels.csv', delimiter=',')
# test_images = genfromtxt('./mnist_test_images.csv', delimiter=',') # (10000, 784)!
# test_labels = genfromtxt('./mnist_test_labels.csv', delimiter=',')

#-----------------------------------------------------
# INPUT fashionMNIST: 60k train and 10k test images, 784 pixels (28 * 28)
#-----------------------------------------------------
# test_images = genfromtxt('./fashionMNIST_train_images.csv', delimiter=',') #  (60000, 784)!
# test_labels = genfromtxt('./fashionMNIST_train_labels.csv', delimiter=',')
# train_images = genfromtxt('./fashionMNIST_test_images.csv', delimiter=',') # (10000, 784)!
# train_labels = genfromtxt('./fashionMNIST_test_labels.csv', delimiter=',')
# print(f"train_images.shape = {train_images.shape}({train_images.shape[1]**0.5}x{train_images.shape[1]**0.5})")
# print(f"test_images.shape = {test_images.shape}({test_images.shape[1]**0.5}x{test_images.shape[1]**0.5})")

#----------------------------------------------------------------------
# INPUT download once: dataset = BloodMNIST(split = "test", download=True, size = 128)
#----------------------------------------------------------------------
from torchvision import transforms

# Define transforms (important!)
transform = transforms.Compose([transforms.ToTensor(),transforms.Normalize(mean=[0.5], std=[0.5])])
# Load dataset

from medmnist import BloodMNIST
from medmnist import PathMNIST
# dataset = PathMNIST(split='test', size = 28,transform=transform,download=True,root='/Users/juerggutzwiller/PycharmProjects/WBKQuantumZHAW/CEC_QuantumComputing_Project/medMNIST')

# Load data from directcry (That .npz file contains everything: train images, test images and labels
data_root = './medMNIST'

# train_dataset = PathMNIST(split='train',transform=transform,download=False,root=data_root)
# test_dataset = PathMNIST(split='test',transform=transform,download=False,root=data_root)
train_dataset = PathMNIST(split='train',transform=transform,download=True,root=data_root)
test_dataset = PathMNIST(split='test',transform=transform,download=True,root=data_root)
print(len(train_dataset)); print(train_dataset.imgs.shape)
print(len(test_dataset)); print(test_dataset.imgs.shape)

train_images = train_dataset.imgs
train_labels = train_dataset.labels
test_images = test_dataset.imgs
test_labels = test_dataset.labels

# Convert to Pytorch if needed
train_images = torch.tensor(train_images).permute(0,3,1,2).float() / 255.0
test_images  = torch.tensor(test_images).permute(0,3,1,2).float() / 255.0

# Path labels
label_map = {'0': 'adipose',
             '1': 'background',
             '2': 'debris',
             '3': 'lymphocytes',
             '4': 'mucus',
             '5': 'smooth muscle',
             '6': 'normal colon mucosa',
             '7': 'cancer-associated stroma',
             '8': 'colorectal adenocarcinoma epithelium'}

EXP = lambda x: np.exp(x)

#-----------------------------------------------------
# a) NORM: Absolute value (Betrag) of vector[] (∑ values^2)^0.5
# e.g. norm([1,2,3] = 3.7416 (==> not used)
#-----------------------------------------------------
def compare_norm(image1_features, image2_features):
    return norm(image1_features - image2_features)

#-----------------------------------------------------
# b) NORM: Classify an image (digit): Compare an new image (digit) with the feature_dict{key=0..9, values=features[]}
# built based on average features for image, based on min norm difference (not used)
#-----------------------------------------------------
def classify_image_norm(feature_dict, label_indexed, image_feature_indexed):  # 3rd arg.: get_features(train_images[i].reshape((28, 28)))
    max_norm = np.inf
    for ll, ii in zip(feature_dict.keys(), feature_dict.values()):  # 00:[], 01: [], 02:[], 03: [], 11: [], 12: [], ...
        norm_diff = compare_norm(ii, image_feature_indexed)  # feature_dict[i]
        print(f"comparing {label_indexed} with {ll}, norm_diff={norm_diff:.3f}")
        if norm_diff < max_norm:
            max_norm = norm_diff
            result_label = ll
            print(f"norm_diff={max_norm}, result_label={ll}")
    return result_label, max_norm, 1.0

#-----------------------------------------------------
# a) COSINE SIMILARITY: Calc. cosine similarity = a.b/(|a|*|b|) used in below fct.
# for comparison of images
#-----------------------------------------------------
def compare_cos_sim(image1_features, image2_features):
    cos_sim = np.dot(image1_features, image2_features) / (norm(image1_features) * norm(image2_features))
    return np.array(cos_sim)

#-----------------------------------------------------
# b) COSINE SIMILARITY:
# Classify an image (digit): Compare an new image (digit) with the feature_dict{key=0..9, values=features[]}
# built based on average features for a digit, based on max cosine similarity.
#-----------------------------------------------------
def classify_image_cos_sim(feature_dict, label_indexed, image_feature_indexed):
    min_cos = 0.0
    digit_cos_similarity = []
    # Lookup through feature dictionary{key: value}: {0: array([...]), 1: array([...]), 2: array([...]), ..., 9: array([...])}
    for digit, image_dict_features in zip(feature_dict.keys(), feature_dict.values()):
        # Compare feature_dict{values} with features vector[] of train / test image
        cos_similarity = compare_cos_sim(image_dict_features, image_feature_indexed)
        digit_cos_similarity.append(cos_similarity)
        # print(f"comparing {label_indexed} with {digit}, cos_similarity={cos_similarity:.3f} digit_cos_similarity: {digit_cos_similarity}")
        if cos_similarity > min_cos: # Max cos similarity = 1
            min_cos = cos_similarity
            result_label = digit
            # Apply softmax: EXP(norm([2,4,5])) / sum(map(EXP,[10,20,30,40]))
            softmax_prob = EXP(digit_cos_similarity[digit]) / sum(map(EXP, digit_cos_similarity))
            # print(f"min_cos={min_cos}, result_label={digit}, softmax={softmax_prob:.2%}")
        else:
            pass # skip weaker comparisons
    # Returns the digit classified, cosine similarity and softmax probability
    return result_label, min_cos, softmax_prob

#-----------------------------------------------------
# a) QUANTUM KERNEL:
# Maps Autoencoder (QBIT) features into a quantum circuit created using superposition and phase shift encoding.
# Values are mapped to z-axis rotations between 0 and +/-𝛑, in the complex number plane.
#-----------------------------------------------------
def convert_featurevector_to_rotation_gates(feature_vector):
    features = feature_vector.flatten()
    num_qubits = len(features)
    qc = QuantumCircuit(num_qubits)
    for i in range(num_qubits):
        qc.h(i)
        qc.rz(np.pi * feature_vector[i], i)
        qc.barrier()
    return qc

#-----------------------------------------------------
# b) QUANTUM KERNEL:
# create feature pairs for entanglement based on correlation of features
# Threshold ∈ {0.1, 0.25, 0.5}
#-----------------------------------------------------
def get_top_k_pairs(corr_matrix, k, threshold=0.0, use_absolute=True):
    n = corr_matrix.shape[0]
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    if use_absolute:
        pairs = [ij for ij in pairs if abs(corr_matrix[ij]) >= threshold]
        pairs = sorted(pairs, key=lambda ij: abs(corr_matrix[ij]), reverse=True)
    else:
        pairs = [ij for ij in pairs if corr_matrix[ij] >= threshold]
        pairs = sorted(pairs, key=lambda ij: corr_matrix[ij], reverse=True)
    return pairs[:k] # number of pairs

#-----------------------------------------------------
# c) QUANTUM KERNEL:
# Entanglement layer based on data combined with latent features correlation
# k ∈ {0, 5, 10, 20}
#-----------------------------------------------------
def add_entanglement_layer(qc, feature_vector, pairs, corr_matrix):
    alpha = 0.35
    for i, j in pairs:
        # injects learned structure from data
        theta = alpha * np.pi * corr_matrix[i,j]*(feature_vector[i]) * feature_vector[j]
        qc.rzz(theta, i, j)
    return qc 

#-----------------------------------------------------
# a) AE set-up for producing latent(z):
# Architecture with tensorflow
# (PCA and patch & pooling approach tested in other programs)
#-----------------------------------------------------
# Build the Encoder using Conv and Pooling layers
encoder_input = layers.Input(shape=(28, 28, 3))
x = layers.Conv2D(QBITS, (3, 3), activation='relu', padding='same')(encoder_input)
x = layers.MaxPooling2D((2, 2), padding='same')(x)
x = layers.Conv2D(8, (3, 3), activation='relu', padding='same')(x)
x = layers.MaxPooling2D((2, 2), padding='same')(x)
x = layers.Flatten()(x)
# The Bottleneck: 16 features
latent_space = layers.Dense(QBITS, name="bottleneck")(x)
encoder = models.Model(encoder_input, latent_space, name="Encoder")
# Build the Decoder
decoder_input = layers.Input(shape=(QBITS,))
x = layers.Dense(7 * 7 * 8, activation='relu')(decoder_input)
x = layers.Reshape((7, 7, 8))(x)
x = layers.Conv2DTranspose(int(QBITS/2), (3, 3), strides=2, activation='relu', padding='same')(x)
x = layers.Conv2DTranspose(QBITS, (3, 3), strides=2, activation='relu', padding='same')(x)
decoder_output = layers.Conv2D(3, (3, 3), activation='sigmoid', padding='same')(x) # RGB
decoder = models.Model(decoder_input, decoder_output, name="Decoder")
# Combine into Autoencoder
autoencoder = models.Model(encoder_input, decoder(latent_space))
autoencoder.compile(optimizer='adam', loss='mse')
autoencoder.summary()
# ┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━┓
# ┃ Layer (type)                    ┃ Output Shape           ┃       Param # ┃
# ┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━┩
# │ input_layer (InputLayer)        │ (None, 28, 28, 1)      │             0 │
# ├─────────────────────────────────┼────────────────────────┼───────────────┤
# │ conv2d (Conv2D)                 │ (None, 28, 28, 16)     │           160 │
# ├─────────────────────────────────┼────────────────────────┼───────────────┤
# │ max_pooling2d (MaxPooling2D)    │ (None, 14, 14, 16)     │             0 │
# ├─────────────────────────────────┼────────────────────────┼───────────────┤
# │ conv2d_1 (Conv2D)               │ (None, 14, 14, 8)      │         1,160 │
# ├─────────────────────────────────┼────────────────────────┼───────────────┤
# │ max_pooling2d_1 (MaxPooling2D)  │ (None, 7, 7, 8)        │             0 │
# ├─────────────────────────────────┼────────────────────────┼───────────────┤
# │ flatten (Flatten)               │ (None, 392)            │             0 │
# ├─────────────────────────────────┼────────────────────────┼───────────────┤
# │ bottleneck (Dense)              │ (None, 16)             │         6,288 │
# ├─────────────────────────────────┼────────────────────────┼───────────────┤
# │ Decoder (Functional)            │ (None, 28, 28, 1)      │         8,561 │
# └─────────────────────────────────┴────────────────────────┴───────────────┘

#-----------------------------------------------------
# Assemble train- and test features lists and labels
#-----------------------------------------------------
train_features_list = []; train_label_list = []
for trainlabel, trainimage in zip(train_labels[0:TRAIN_ITEMSUSED], train_images[0:TRAIN_ITEMSUSED]):
    train_features_list.append(trainimage)
    train_label_list.append(int(trainlabel[0]))
train_features_list = np.array(train_features_list)

test_features_list = []; test_label_list = []
for testlabel, testimage in zip(test_labels[0:TEST_ITEMSUSED], test_images[0:TEST_ITEMSUSED]):
    test_features_list.append(testimage)
    test_label_list.append(int(testlabel[0]))
test_features_list = np.array(test_features_list)

train_features_list_normed = train_features_list
test_features_list_normed = test_features_list
train_features_list_normed = np.transpose(train_features_list, (0, 2, 3, 1))
test_features_list_normed  = np.transpose(test_features_list,  (0, 2, 3, 1))

#-----------------------------------------------------
# b) Run AE: Training to create QBITS of information per image (z-features)
#-----------------------------------------------------
# a = input("Creating and store new latent features with autoencoder (yes) or use current set-up (no):")
a = "yes"
if a == "yes":
    early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
    autoencoder.fit(train_features_list_normed, train_features_list_normed, epochs=60, batch_size=128, shuffle=True, validation_data=(test_features_list_normed, test_features_list_normed), callbacks=[early_stop])
    scaler = MinMaxScaler(feature_range=(0,1))
    z_train = scaler.fit_transform(encoder.predict(train_features_list_normed)) # N x QBITS
    z_test  = scaler.transform(encoder.predict(test_features_list_normed)) # N x QBITS
    # Create class/template specific correlation matrix dictionary{} of z-features
    z_train_class_dict = {}
    for label in train_label_list:
        z_train_class_dict[label] = []
    for label, z_values in zip(train_label_list, z_train):
        z_train_class_dict[label].append(z_values)
    corr_matrix_class_dict = {}
    for key, values in zip(z_train_class_dict.keys(), z_train_class_dict.values()):
        corr_matrix_class_dict[key] = np.corrcoef(values, rowvar=False)
    # Save latent z_train- and z_test features created from autoencoder
    # t = time.asctime(time.gmtime()); t = t.split()
    # fln = "./modelstore/" + sys.argv[0].split('/')[-1][:-3] + "_" + str(TRAIN_ITEMSUSED) + "_" + t[2] + t[1] + t[4] + "_" + t[3].split(":")[0] + t[3].split(":")[1]+ "z_train"
    # np.savetxt(fln + ".csv", z_train, delimiter=","); print(f"z_train stored in{fln}")
    # fln = "./modelstore/" + sys.argv[0].split('/')[-1][:-3] + "_" + str(TEST_ITEMSUSED) + "_" + t[2] + t[1] + t[4] + "_" + t[3].split(":")[0] + t[3].split(":")[1] + "z_test"
    # np.savetxt(fln + ".csv", z_test, delimiter=","); print(f"z_test stored in{fln}")
    # Save autoencoder models
    # autoencoder.save(fln + "autoencoder.keras")
    # encoder.save(fln + "encoder.keras")
    # decoder.save(fln + "decoder.keras")
else:
    # Load z_train- and z_test features and autoencoder models
    z_train = np.loadtxt("./modelstore/zhaw_quantum_AutoEncGemRz_kernel_cosine_batch_PathMNIST_16000_8May2026_2117z_train.csv", delimiter=",")
    z_test = np.loadtxt("./modelstore/zhaw_quantum_AutoEncGemRz_kernel_cosine_batch_PathMNIST_900_8May2026_2117z_test.csv",delimiter=",")
    autoencoder = load_model("./modelstore/zhaw_quantum_AutoEncGemRz_kernel_cosine_batch_PathMNIST_900_8May2026_2117z_testautoencoder.keras")
    encoder = load_model("./modelstore/zhaw_quantum_AutoEncGemRz_kernel_cosine_batch_PathMNIST_900_8May2026_2117z_testencoder.keras")
    decoder = load_model("./modelstore/zhaw_quantum_AutoEncGemRz_kernel_cosine_batch_PathMNIST_900_8May2026_2117z_testdecoder.keras")
    # Create class/template specific correlation matrix dictionary{} of z-features
    z_train_class_dict = {}
    for label in train_label_list:
        z_train_class_dict[label] = []
    for label, z_values in zip(train_label_list, z_train):
        z_train_class_dict[label].append(z_values)
    corr_matrix_class_dict = {}
    for key, values in zip(z_train_class_dict.keys(), z_train_class_dict.values()):
        corr_matrix_class_dict[key] = np.corrcoef(values, rowvar=False)

#-----------------------------------------------------
# a) Quantum circuit train-data templates[0..9] i.e. quantum feature maps U(𝜇d)
# Assemble averaged templates dict{} from train data with
# autoencoder features (z-train), QBITS values per image
#-----------------------------------------------------
train_digit_features_autoencoder_dict = {}; digit_count = {}
for i in range(len(label_map)):
    digit_count[i] =0
qc_dict = {}  # Quantum dictionary with circuits 0..9
for i in range(len(label_map)):
    average_vector = np.array([0.0 for i in range(int(QBITS))])
    train_digit_features_autoencoder_dict[i] = average_vector
for label, autoenc_vector in zip(train_label_list, z_train):
    train_digit_features_autoencoder_dict[label] += np.array(autoenc_vector)
    digit_count[label] += 1
# Average the z_train feature vectors and map mean into quantum circuit templates [0..9] used for classification vs test data
for digit in range(len(label_map)):
    train_digit_features_autoencoder_dict[digit] = np.array(train_digit_features_autoencoder_dict[digit])/ float(digit_count[digit])
    qc = convert_featurevector_to_rotation_gates(train_digit_features_autoencoder_dict[digit])  # Encode 16 features per digit
    # Define feature pairs(feature(i), feature(j)) for entaglement based on features correlation
    pairs = get_top_k_pairs(corr_matrix_class_dict[digit], k=10, threshold=0.25, use_absolute=False)
    qc = add_entanglement_layer(qc, train_digit_features_autoencoder_dict[digit], pairs, corr_matrix_class_dict[digit]) # Plus add entanglement in between qbits
    qc_dict[digit] = qc # Quantum circuit dictionary - train templates {0..9}

#-----------------------------------------------------
# b) Produces inverse quantum circuit with above template train data
# dd={i: i**2 for i in range(5)} => {0: 0, 1: 1, 2: 4, 3: 9, 4: 16}
#-----------------------------------------------------
qc_dict_inv = {d: qc_dict[d].inverse() for d in qc_dict}

#-----------------------------------------------------
# Cosine similarity train-data templates[0..9]:
# Assemble averaged templates (means) dict{} from train data with
# image features, 3*784 values per image
#-----------------------------------------------------
train_digit_features_CosineSim_dict = {}
for digit in range(len(label_map)): # for digits: 0..9
    average_vector = np.array([0.0 for i in range(int(3*784))]) # Number of features 784 28**2
    train_digit_features_CosineSim_dict[digit] = average_vector
    # Scroll through all train labels & images
    digit_count = 0
    for trainlabel, trainimage in zip(train_label_list[0:TRAIN_ITEMSUSED], train_features_list[0:TRAIN_ITEMSUSED]):  # train data, or test on the worse test data ;)
        # print(f"trainlabel={trainlabel}, trainimage={trainimage}")
        if digit == int(trainlabel):
            digit_count += 1
            train_digit_features_CosineSim_dict[digit] += np.array(trainimage.flatten()) # Addition of image values
    # Create (train) average feature (mean) vector
    train_digit_features_CosineSim_dict[digit] = np.array(train_digit_features_CosineSim_dict[digit]) / float(digit_count)

#-----------------------------------------------------
# Display sample train image, feature vector image 28x28 (the same),
# z_train (autoencoder features) and train templates (autoencoder)
#-----------------------------------------------------
def show_image(img):
    if img.ndim == 3:
        if img.shape[0] == 3:  # CHW
            img = img.transpose(1, 2, 0)
    elif img.ndim == 1:  # flattened
        img = img.reshape(28, 28, 3)
    plt.imshow(img)
    plt.axis('off')

plt.figure(figsize=(20, 5)); ROWS=5; COLS = 12
plt.title(f"Original digits (28x28)  ==>  digit templates (averages) for cosine similarity  ==>  autoencoder applied ({QBITS})  ==>  autoencoder Grid({int(QBITS**0.5)}x{int(QBITS**0.5)}) ==> autoencoder template (averages) Grid({int(QBITS**0.5)}x{int(QBITS**0.5)})\n", fontsize=12)
for i in range(COLS):
    RANDOM_IMAGE = np.random.randint(TRAIN_ITEMSUSED)
    plt.subplot(ROWS, COLS, i + 1 )  # rows, columns, index
    plt.title(f"testlabel:{train_label_list[RANDOM_IMAGE]}", fontsize=8, color='black')
    show_image(train_features_list[RANDOM_IMAGE]); plt.axis('off')
    plt.subplot(ROWS, COLS, i + 1 + COLS)  # rows, columns, index
    show_image(train_digit_features_CosineSim_dict[train_label_list[RANDOM_IMAGE]].reshape((3,28,28))); plt.axis('off')
    plt.subplot(ROWS, COLS, i + 1 + 2 * COLS)
    plt.bar(range(QBITS), z_train[RANDOM_IMAGE])
    plt.subplot(ROWS, COLS, i + 1 + 3 * COLS)  # rows, columns, index
    if QBITS ** 0.5 % 1 == 0:
        plt.imshow(z_train[RANDOM_IMAGE].reshape(int(QBITS**0.5), int(QBITS**0.5)), cmap="winter", vmin=0, vmax=1); plt.axis('off')
    else:
        plt.imshow(z_train[RANDOM_IMAGE].reshape(1, QBITS), cmap="winter", vmin=0, vmax=1); plt.axis('off')
    plt.subplot(ROWS, COLS, i + 1 + 4 * COLS)  # rows, columns, index
    if QBITS**0.5 % 1 == 0:
        plt.imshow(train_digit_features_autoencoder_dict[train_label_list[RANDOM_IMAGE]].reshape(int(QBITS ** 0.5), int(QBITS ** 0.5)), cmap="winter", vmin=0,vmax=1); plt.axis('off')
    else:
        plt.imshow(train_digit_features_autoencoder_dict[train_label_list[RANDOM_IMAGE]].reshape(1, QBITS), cmap="winter", vmin=0,vmax=1); plt.axis('off')
plt.show()

#-----------------------------------------------------
# Main program loop section:
#
# Classification of test-data features vs train-data features (templates) using themethods
#
# - quantum kernel
# - cosine similarity
# - (norm() methods)
#-----------------------------------------------------
# Some initializations
plt.figure(figsize=(20, 6)); index = 0; i = 0
Q_classified = 0; C_classified = 0; A_classified = 0; N_classified = 0; test_autoencoder_index = 0
C_digit = -1; N_digit = -1
fidelity_matrix = np.zeros((len(test_images), len(label_map))); heatmap_labels = []
class_fidelity_sum = np.zeros((len(label_map),len(label_map))); class_counts = np.zeros(len(label_map))
# Foreach test image do the classification (fidelity) with the trained templates e.g. [0..9] for digits
for testlabel, testimage in zip(test_labels[0:TEST_ITEMSUSED], test_images[0:TEST_ITEMSUSED]):
    if np.mod(i, 100) == 0:
        print(f"testlabel No.: {i}")
    i += 1
    # Reporting dashboard: Plots single images with labelling
    plt.subplot(int(TEST_ITEMSUSED**0.5), int(TEST_ITEMSUSED**0.5), index + 1) # rows, columns, index
    plt.imshow(np.transpose(testimage, (1, 2, 0)))
    plt.axis('off')
    # Input used for heatmap
    heatmap_labels.append(int(testlabel))
    # Some initializations
    best_fidelity = -1
    Q_digit = -1;
    fidelities = []
    shots = SHOTS
    grid_size = int(QBITS**0.5)
    # The AE-compressed representation of a single image - latent(z)
    autoenc_vector = z_test[test_autoencoder_index]
    #------------------------------------------------------
    # Build sample-specific correlation / interaction matrix
    # with outer(), raw interaction strength, not statistical correlation
    # -----------------------------------------------------
    corr_test = np.outer(autoenc_vector, autoenc_vector)
    # Select the e.g. 10 strongest interacting feature pairs
    pairs = get_top_k_pairs(corr_test, k=10, threshold=0.25, use_absolute=False)
    # -----------------------------------------------------
    # Data encoding: create quantum circuit and do Rz H |0> phase rotations on superpositions |+>
    # and entanglement(test); returns quantum circuit
    # -----------------------------------------------------
    qc_test = convert_featurevector_to_rotation_gates(autoenc_vector)
    qc_test = add_entanglement_layer(qc_test, autoenc_vector, pairs, corr_test)
    # -----------------------------------------------------
    # Prepare quantum circuits to iterate through test data with templates 0..9 (inverse quantum circuit)
    # Create batch with 10 circuits for comparison of test with templates[0..9]
    # -----------------------------------------------------
    qc_combined_test_batch = [] # Test circuits batch list
    for dict_digit in range(len(label_map)):
        # Quantum circuit to execute: Combine test and template circuits: qc_train + qc_dictInverse[dict] ==> ∣⟨ψ template∣ ψimage⟩∣2
        qc_combined_test = qc_test.compose(qc_dict_inv[dict_digit])
        qc_combined_test.measure_all()
        qc_combined_test_batch.append(qc_combined_test) # Combined circuits batch list
    # -----------------------------------------------------
    # a) Run batch on optimized simulator or
    # -----------------------------------------------------
    if USEQUANTUMCOMPUTER == 0:
        result = mps_sim.run(qc_combined_test_batch, shots=SHOTS).result() # Sends all circuits at once
        counts_list = result.get_counts()
        for dict_digit, counts in enumerate(counts_list):
            fidelity = counts.get('0' * QBITS, 0) / SHOTS
            fidelities.append(fidelity)
            fidelity_matrix[index, dict_digit] = fidelity
            class_fidelity_sum[int(testlabel), dict_digit] += fidelity
            if fidelity > best_fidelity:
                best_fidelity = fidelity
                Q_digit = dict_digit
    # -----------------------------------------------------
    # b) Run batch on real hardware
    # -----------------------------------------------------
    else:
        transpiled_batch = [transpile(qc, backend=backend) for qc in qc_combined_test_batch]
        with Batch(backend=backend):
            sampler = Sampler()
            job = sampler.run(transpiled_batch, shots=SHOTS) # Sends all circuits at once
            print(f"IBM Quantum Computer Job Id: {job.job_id()}")
            result = job.result()
            for dict_digit, pub_result in enumerate(result):
                counts = pub_result.data.meas.get_counts()
                fidelity = counts.get('0' * QBITS, 0) / SHOTS
                fidelities.append(fidelity)
                fidelity_matrix[index, dict_digit] = fidelity
                class_fidelity_sum[int(testlabel), dict_digit] += fidelity
                if fidelity > best_fidelity:
                    best_fidelity = fidelity
                    Q_digit = dict_digit

    class_counts[int(testlabel)] += 1 #

    # Count correct classified
    if testlabel == Q_digit:
        Q_classified += 1

    # -----------------------------------------------------
    # Success = seeing '000...0' (all 16 qubits returned to zero)
    # Fidelity is the probability of measuring all zeros '000...000'
    # Quantum mechanically: They are orthogonal basis states representing
    # completely different outcomes => Quantum mechanics is not “almost matching bits”
    # Physically correct, mathematically aligned with kernel, consistent with QSVM theory
    # -----------------------------------------------------

    #-----------------------------------------------------
    # not used for comparison - cos_sim(train image, test label, test image) ==> for Path MNIST no fair baseline
    #-----------------------------------------------------
    # C_digit, cos_sim, prob = classify_image_cos_sim(train_digit_features_CosineSim_dict, testlabel, np.array(testimage).flatten())
    # # Count correct classified
    # if testlabel == C_digit:
    #     C_classified += 1

    #-----------------------------------------------------
    # Cosine similarity of train autoencoder feature/template with test label, test autoencoder feature
    #-----------------------------------------------------
    A_digit, cos_sim, prob = classify_image_cos_sim(train_digit_features_autoencoder_dict, testlabel,np.array(autoenc_vector))
    # Count correct classified
    if testlabel == A_digit:
        A_classified += 1

    #-----------------------------------------------------
    # not used for comparison - norm(f1[]- f2[])
    #-----------------------------------------------------
    # N_digit, max_norm, prob = classify_image_norm(train_digit_features_CosineSim_dict, test_labels[index],np.array(get_features(test_images[index].reshape((28, 28)))))
    # label = test_labels[index]
    # # Count correct classified
    # if label == N_digit:
    #     N_classified += 1

    # Color black
    if testlabel == Q_digit:
        plt.title(f"testlabel:{testlabel}\n quantum:{Q_digit}\n fidelity:{best_fidelity:.3f}", fontsize=8, color='black')
    # Color red
    else:
        plt.title(f"testlabel:{testlabel}\n quantum:{Q_digit}\n fidelity:{best_fidelity:.3f}", fontsize=8, color='red')
    index += 1
    test_autoencoder_index += 1

# print(f"Cosine similarity(784) classified score = {C_classified/(index):.2%}, Quantum({QBITS}) classified score = {Q_classified/(index):.2%}, Cosine similarity({QBITS}) classified score = {A_classified/(index):.2%}")
print(f"Quantum({QBITS}) classified score = {Q_classified/(index):.2%}, Baseline: Cosine similarity({QBITS} features) classified score = {A_classified/(index):.2%}")
print(f"Qubits = {QBITS}, Shots = {SHOTS}, Train items used ={TRAIN_ITEMSUSED}, Test items used = {TEST_ITEMSUSED}")
plt.subplots_adjust(wspace=-0.1, hspace=0.5)
plt.show()

#-----------------------------------------------------
# Post processing section:
#
# Reporting results:
#
# - Fideliy heatmap
# - Fidelity heatmaps summarized by class
# - Draw full quantum circuit
# - AE test samples with latent(z)
# - Correlation matrices of latent(z) by class
#
#-----------------------------------------------------
# Fidelity heatmap list to understand what the quantum kernel is actually doing.
# The heatmap ist will show how strongly each image overlaps with each template.
#-----------------------------------------------------
class_fidelity_avg = np.zeros((len(label_map),len(label_map)))
class_softmax = np.zeros((len(label_map), len(label_map)))
for digit in range(len(label_map)):
    if class_counts[digit] > 0:
        # Average fidelity
        class_fidelity_avg[digit] = class_fidelity_sum[digit] / class_counts[digit]
        # Softmax to print number within heatmap
        row = class_fidelity_avg[digit]
        exp_vals = np.exp(row - np.max(row))  # stability trick
        softmax = exp_vals / np.sum(exp_vals)
        class_softmax[digit] = softmax
plt.figure(figsize=(8,7))
im = plt.imshow(class_fidelity_avg,cmap="pink",vmin=0,vmax=1)
plt.colorbar(im,label="Average Fidelity")
plt.xlabel("Template"); plt.ylabel("Test"); plt.title("Class Quantum Fidelity Matrix")
plt.xticks(range(len(label_map)))
plt.yticks(range(len(label_map)))
plt.grid(color="white", linestyle="-", linewidth=0.5, alpha=0.3)
for i in range(len(label_map)):
    for j in range(len(label_map)):
        plt.text(j,i,f"{class_softmax[i,j]:.3f}",ha="center",va="center",color="white",fontsize=10)
plt.show()

#-----------------------------------------------------
# Fidelity heatmaps summarized by class to understand what the quantum kernel is actually doing.
# The heatmap will show how strongly each image overlaps with each template (fidelity)
#-----------------------------------------------------
labels_array = np.array(heatmap_labels)
# Sort rows by digit label
sorted_indices = np.argsort(labels_array)
fidelity_matrix_sorted = fidelity_matrix[sorted_indices]
labels_sorted = labels_array[sorted_indices]
# Plot figure with labels, axis etc.
plt.figure(figsize=(10,8))
im = plt.imshow(fidelity_matrix_sorted,cmap="pink",aspect="auto",vmin=0,vmax=1)  # magma
plt.colorbar(im, label="Quantum Fidelity")
plt.xlabel("Template fashion", fontsize=12)
plt.ylabel("Test fashion", fontsize=12)
plt.title("Quantum Kernel Fidelity Heatmap", fontsize=14)
plt.xticks(range(len(label_map)))
plt.yticks(range(len(labels_sorted)), labels_sorted)
# Add grid lines
plt.grid(which="both",color="white",linestyle="-",linewidth=0.5,alpha=0.3)
plt.tight_layout()
plt.show()

#-----------------------------------------------------
# Draw quantum circuit combined: train & reversed template
#-----------------------------------------------------
qc_combined_test.draw("mpl")
plt.show()

#-----------------------------------------------------
# Autoencoder test:
# Encode + Decode some test images
#-----------------------------------------------------
n = 10  # number of samples to display
# Pick random test samples
indices = np.random.choice(len(test_features_list_normed), n)
sample_digits = test_features_list_normed[indices] # n x 28x28 x 1
latent_vectors = encoder.predict(sample_digits) # n x 16; decoder.predict(latent_vector) gives the rec. image)
reconstructions = autoencoder.predict(sample_digits) # n x 28x28 x 1; autoencoder.predict(image) does both)
# Plot: Original → Latent → Reconstructed
plt.figure(figsize=(15, 6))
for i in range(n):
    ax = plt.subplot(3, n, i + 1)
    # Original image of digit
    plt.imshow(sample_digits[i])
    plt.title("Original")
    plt.axis('off')
    ax = plt.subplot(3, n, i + 1 + n)
    # Latent (QBITS into 4x4 grid)
    if QBITS ** 0.5 % 1 == 0:
        plt.imshow(latent_vectors[i].reshape(int(QBITS**0.5),int(QBITS**0.5)), cmap='viridis', vmin=np.min(latent_vectors), vmax=np.max(latent_vectors))
    else:
        plt.imshow(latent_vectors[i].reshape(1, QBITS), cmap='viridis', vmin=np.min(latent_vectors), vmax=np.max(latent_vectors))
    plt.title(f"Latent ({int(QBITS**0.5)}x{int(QBITS**0.5)})")
    plt.colorbar(fraction=0.046, pad=0.04)
    plt.axis('off')
    ax = plt.subplot(3, n, i + 1 + 2 * n)
    # Decode - Reconstruction of digit
    plt.imshow(reconstructions[i])
    plt.title("Reconstructed")
    plt.axis('off')
plt.tight_layout()
plt.show()

#-----------------------------------------------------
# Correlation matrices of autoencoder features by class:
# features: z_test: shape (N, 16)
#-----------------------------------------------------
vmin, vmax = -1, 1
fig, axes = plt.subplots(2, n, figsize=(3 * n, 6))
# 1st row with sample images
for col in range(n):
    img = sample_digits[col]
    # remove trailing channel dimension if needed
    if len(img.shape) == 3 and img.shape[-1] == 1:img = img.squeeze(-1)
    axes[0, col].imshow(img, cmap='gray')
    axes[0, col].set_title(f"Sample {col}", fontsize=8)
    axes[0, col].axis("off")
# 2nd row with latent outer-product correlation matrices
for col in range(n):
    z = latent_vectors[col]
    corr = np.outer(z, z)
    im = axes[1, col].imshow(corr,cmap="viridis",vmin=vmin,vmax=vmax)
    axes[1, col].set_title("Latent Correlation", fontsize=8)
    axes[1, col].axis("off")
fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.6)
plt.tight_layout()
plt.show()

#-----------------------------------------------------
# PathMNIST class overview:
# - 6 random sample Path MNIST images per class
# - bottom row: z-feature correlation matrix
#-----------------------------------------------------
NUM_CLASSES = len(label_map)
# +1 extra row for correlation matrix
SAMPLES_PER_CLASS = 6
ROWS = SAMPLES_PER_CLASS + 1
fig, axes = plt.subplots(ROWS, NUM_CLASSES, figsize=(2.2 * NUM_CLASSES, 2.2 * ROWS))
plt.suptitle("PathMNIST Classes with Latent Feature Correlation Matrices",fontsize=16)
# Loop through classes
for class_idx in range(NUM_CLASSES):
    # Random sample images for this class
    class_indices = np.where(train_labels.flatten() == class_idx)[0]
    random_indices = np.random.choice(class_indices, SAMPLES_PER_CLASS, replace=False)
    for row, idx in enumerate(random_indices):
        img = train_images[idx]
        # CHW -> HWC
        img = np.transpose(img, (1, 2, 0))
        ax = axes[row, class_idx]
        # plt.imshow(train_images[idx])
        ax.imshow(img)
        # Title only on first row
        if row == 0:
            ax.set_title( label_map[str(class_idx)], fontsize=9)
        ax.axis("off")
    # Bottom row with z-features correlation matrix for that class
    corr = corr_matrix_class_dict[class_idx]
    ax_corr = axes[SAMPLES_PER_CLASS, class_idx]
    im = ax_corr.imshow(corr, cmap="viridis", vmin=-1, vmax=1)
    ax_corr.set_xticks([])
    ax_corr.set_yticks([])
    ax_corr.set_xlabel(f"corr(z)\nclass {class_idx}", fontsize=7)
# Shared colorbar
cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.7)
cbar.set_label("Correlation")
plt.tight_layout()
plt.show()

# -----------------------------------------------------
# End of program
# -----------------------------------------------------







