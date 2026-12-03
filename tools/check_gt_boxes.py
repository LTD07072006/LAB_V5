import json
from pathlib import Path

# Check primary box labels for val_276 and val_270
p_276 = Path('datasets/home-fire-dataset/val/labels/val_276.txt')
p_270 = Path('datasets/home-fire-dataset/val/labels/val_270.txt')

for p, name in [(p_276, 'val_276.jpg'), (p_270, 'val_270.jpg')]:
    if p.exists():
        print(f"\n=== {name} GT label lines ===")
        for l in p.read_text().splitlines():
            print(" ", l)
