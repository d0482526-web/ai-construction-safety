import os

folders = ["train/labels", "valid/labels", "test/labels"]

removed = 0

for folder in folders:

    if not os.path.exists(folder):
        continue

    print("Checking:", folder)

    for root, dirs, files in os.walk(folder):

        for file in files:

            if not file.endswith(".txt"):
                continue

            path = os.path.join(root, file)

            new_lines = []

            with open(path, "r") as f:

                for line in f:

                    parts = line.strip().split()

                    if len(parts) < 5:
                        continue

                    cls = int(float(parts[0]))

                    if 0 <= cls <= 7:
                        new_lines.append(line)
                    else:
                        removed += 1

            with open(path, "w") as f:
                f.writelines(new_lines)

print(f"\nDone! Removed {removed} invalid labels.")