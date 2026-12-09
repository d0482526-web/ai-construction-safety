import os
from collections import Counter

# Class names
classes = {
    0: "helmet",
    1: "no-helmet",
    2: "vest",
    3: "no-vest",
    4: "goggles",
    5: "no-goggles",
    6: "gloves",
    7: "no-gloves"
}

counter = Counter()

folders = [
    "train/labels",
    "valid/labels"
]

for folder in folders:
    for file in os.listdir(folder):
        if file.endswith(".txt"):
            with open(os.path.join(folder, file), "r") as f:
                for line in f:
                    cls = int(line.split()[0])
                    counter[cls] += 1

print("\n===== DATASET CLASS COUNT =====\n")

for i in range(8):
    print(f"{classes[i]:12} : {counter[i]}")