import os

folders = ["train/labels", "valid/labels", "test/labels"]

for folder in folders:
    if not os.path.exists(folder):
        continue

    print(f"\nChecking {folder}")

    for file in os.listdir(folder):
        if not file.endswith(".txt"):
            continue

        path = os.path.join(folder, file)

        with open(path, "r") as f:
            for line_no, line in enumerate(f, 1):
                parts = line.strip().split()

                if len(parts) < 5:
                    continue

                cls = int(float(parts[0]))

                if cls < 0 or cls > 7:
                    print(f"{path} -> Line {line_no}: Invalid class = {cls}")