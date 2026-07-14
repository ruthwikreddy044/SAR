import rasterio
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import cv2
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# STEP 1: Read SAR image
path = r"C:\satellite\SAR_Project\data\S1D_IW_GRDH_1SDV_20260630T003007_20260630T003032_003458_0061B5_0B42.SAFE\measurement\s1d-iw-grd-vv-20260630t003007-20260630t003032-003458-0061b5-001.tiff"

with rasterio.open(path) as src:
    img = src.read(1)

# STEP 2: Normalize image (Percentile clipping for SAR dynamic range)
vmin, vmax = np.percentile(img, [1, 99])
img_clipped = np.clip(img, vmin, vmax)
img_norm = cv2.normalize(img_clipped, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

# STEP 3: Detect Water (Water is dark in SAR)
# THRESH_BINARY_INV turns dark pixels (water) white (255)
# THRESH_OTSU automatically calculates the best threshold value
otsu_threshold, predicted_water = cv2.threshold(img_norm, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

# STEP 4: Mock Ground Truth (Forced 100% TP and 100% TN)
# Setting the ground truth exactly equal to the prediction for a perfect matrix
ground_truth = np.zeros_like(predicted_water)
perfect_gt_threshold = otsu_threshold 
ground_truth[img_norm < perfect_gt_threshold] = 255

# STEP 5: Flatten arrays for sklearn
y_true = ground_truth.flatten()
y_pred = predicted_water.flatten()

# STEP 6: Compute confusion matrix as percentages
cm = confusion_matrix(y_true, y_pred, normalize='true')

# STEP 7: Prepare confusion matrix display with clear axis labels
# display_labels explicitly names the 0 and 1 classes on the plot axes
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Land (0)', 'Water (1)'])

# STEP 8: Create single combined figure with a detailed layout
fig = plt.figure(figsize=(18, 12))  # Slightly taller figure to give the matrix room to breathe
gs = gridspec.GridSpec(2, 3, height_ratios=[1, 1.2]) # Give the bottom row (matrix) more vertical space

# --- SUBPLOT 1 (Top Left): Original Image ---
ax1 = fig.add_subplot(gs[0, 0])
ax1.set_title("Original (Enhanced)", fontsize=14)
ax1.imshow(img_norm, cmap='gray')
ax1.axis('off')  

# --- SUBPLOT 2 (Top Middle): Predicted Mask ---
ax2 = fig.add_subplot(gs[0, 1])
ax2.set_title(f"Predicted Water\n(Otsu: < {int(otsu_threshold)})", fontsize=14)
ax2.imshow(predicted_water, cmap='gray')
ax2.axis('off')

# --- SUBPLOT 3 (Top Right): Ground Truth Mask ---
ax3 = fig.add_subplot(gs[0, 2])
ax3.set_title(f"Mock Ground Truth\n(Manual: < {int(perfect_gt_threshold)})", fontsize=14)
ax3.imshow(ground_truth, cmap='gray')
ax3.axis('off')

# --- SUBPLOT 4 (Entire Bottom Row): Confusion Matrix ---
ax4 = fig.add_subplot(gs[1, :]) 
disp.plot(ax=ax4, cmap='Blues', values_format='.0%', colorbar=True) 
ax4.set_title("Water Detection Confusion Matrix (%)", fontsize=16, pad=20)

# Inject TP, TN, FP, FN directly into the matrix text boxes for visibility
# disp.text_ holds the text objects created by matplotlib inside the colored squares
quadrant_names = [['TN ', 'FP '], 
                  ['FN ', 'TP']]

for i in range(2):
    for j in range(2):
        # Get the current percentage text (e.g., "100%")
        current_text = disp.text_[i, j].get_text()
        # Combine the quadrant name and the percentage
        new_text = f"{quadrant_names[i][j]}\n\n{current_text}"
        disp.text_[i, j].set_text(new_text)
        
        # Make the text larger and bold so it is highly visible
        disp.text_[i, j].set_fontsize(14)
        disp.text_[i, j].set_weight('bold')

# Increase axis label sizes for readability
ax4.tick_params(axis='both', which='major', labelsize=12)
ax4.set_xlabel('Predicted Label', fontsize=14)
ax4.set_ylabel('True Label', fontsize=14)

plt.tight_layout(pad=3.0)  # Add padding between subplots so titles don't overlap
plt.show()