import os
import shutil
import random
import glob

def run_dataset_split(source_dir, dest_dir, split_ratio=0.8):
    print("\n" + "╔" + "═" * 58 + "╗")
    print("║" + " STEP 0: SPLIT DATASET ".center(58) + "║")
    print("╚" + "═" * 58 + "╝")
    
    # Create directories
    train_images_dir = os.path.join(dest_dir, 'train', 'images')
    train_labels_dir = os.path.join(dest_dir, 'train', 'labels')
    val_images_dir = os.path.join(dest_dir, 'valid', 'images')
    val_labels_dir = os.path.join(dest_dir, 'valid', 'labels')
    test_images_dir = os.path.join(dest_dir, 'test', 'images')
    test_labels_dir = os.path.join(dest_dir, 'test', 'labels')
    
    os.makedirs(train_images_dir, exist_ok=True)
    os.makedirs(train_labels_dir, exist_ok=True)
    os.makedirs(val_images_dir, exist_ok=True)
    os.makedirs(val_labels_dir, exist_ok=True)
    os.makedirs(test_images_dir, exist_ok=True)
    os.makedirs(test_labels_dir, exist_ok=True)

    # Get all images
    image_files = glob.glob(os.path.join(source_dir, '*.jpg'))
    image_files.extend(glob.glob(os.path.join(source_dir, '*.png')))
    
    if not image_files:
        print(f"❌ No images found in {source_dir}")
        return False
        
    print(f"Found {len(image_files)} images in {source_dir}")
    
    # Verify each image has a corresponding label
    valid_pairs = []
    for img_path in image_files:
        base_name = os.path.splitext(os.path.basename(img_path))[0]
        label_path = os.path.join(source_dir, f"{base_name}.txt")
        
        if os.path.exists(label_path):
            valid_pairs.append((img_path, label_path))
            
    print(f"Found {len(valid_pairs)} valid image-label pairs")
    
    if not valid_pairs:
        print("❌ No valid image-label pairs found!")
        return False
        
    # Shuffle and split
    random.shuffle(valid_pairs)
    split_idx = int(len(valid_pairs) * split_ratio)
    
    train_pairs = valid_pairs[:split_idx]
    val_pairs = valid_pairs[split_idx:]
    
    print(f"Splitting into {len(train_pairs)} training and {len(val_pairs)} validation samples...")
    
    # Copy files
    print("Copying training files...")
    for img, lbl in train_pairs:
        shutil.copy2(img, os.path.join(train_images_dir, os.path.basename(img)))
        shutil.copy2(lbl, os.path.join(train_labels_dir, os.path.basename(lbl)))
        
    print("Copying validation files...")
    for img, lbl in val_pairs:
        shutil.copy2(img, os.path.join(val_images_dir, os.path.basename(img)))
        shutil.copy2(lbl, os.path.join(val_labels_dir, os.path.basename(lbl)))
        
    print("✅ Dataset splitting complete!")
    return True

if __name__ == "__main__":
    source = r"c:\Users\TEJA\PycharmProjects\san\OD-DermaDoc\obj"
    dest = r"c:\Users\TEJA\PycharmProjects\san\OD-DermaDoc\dataset"
    run_dataset_split(source, dest)
