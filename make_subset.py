import pandas as pd
from collections import Counter

# Load your labels file
df = pd.read_csv("subset/labels_clean.csv")

# Split multiple labels
all_labels = []
for labels in df["Finding Labels"]:
    for label in labels.split("|"):
        all_labels.append(label.strip())

# Count frequency
label_counts = Counter(all_labels)

# Show counts
for label, count in label_counts.items():
    print(f"{label}: {count}")
