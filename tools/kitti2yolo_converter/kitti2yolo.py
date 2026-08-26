import os
import cv2
from tqdm import tqdm

def convert_kitti_to_yolo(img_dir, kitti_label_dir, yolo_output_dir):
    os.makedirs(yolo_output_dir, exist_ok=True)
    
    # 对齐你 BDD100K 的类别映射：0 为车辆，1 为人类
    class_map = {
        "Car": 0, "Van": 0, "Truck": 0, "Tram": 0,  # 归为车辆类
        "Pedestrian": 1, "Person_sitting": 1, "Cyclist": 1 # 归为行人/骑行者类
    }

    label_files = [f for f in os.listdir(kitti_label_dir) if f.endswith('.txt')]
    print(f"📦 正在转换 KITTI 标签，共找到 {len(label_files)} 个文件...")

    for label_file in tqdm(label_files):
        kitti_path = os.path.join(kitti_label_dir, label_file)
        
        # 寻找对应的图片以获取宽高 (KITTI 图片通常是 .png)
        img_name = label_file.replace('.txt', '.png')
        img_path = os.path.join(img_dir, img_name)
        
        if not os.path.exists(img_path):
            continue
            
        # 读取图片尺寸进行归一化
        img = cv2.imread(img_path)
        h, w, _ = img.shape

        yolo_lines = []
        with open(kitti_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
            
        for line in lines:
            parts = line.strip().split(' ')
            category = parts[0]
            
            # 如果是我们需要关心的类别
            if category in class_map:
                class_id = class_map[category]
                
                # 提取 KITTI 的 2D 像素坐标 [xmin, ymin, xmax, ymax]
                xmin = float(parts[4])
                ymin = float(parts[5])
                xmax = float(parts[6])
                ymax = float(parts[7])
                
                # 转换为 YOLO 的 [x_center, y_center, width, height] 归一化坐标
                box_w = xmax - xmin
                box_h = ymax - ymin
                x_center = xmin + box_w / 2.0
                y_center = ymin + box_h / 2.0
                
                # 归一化
                x_center /= w
                y_center /= h
                box_w /= w
                box_h /= h
                
                yolo_lines.append(f"{class_id} {x_center:.6f} {y_center:.6f} {box_w:.6f} {box_h:.6f}\n")
        
        # 如果该图含有目标，写入新的 YOLO 标签文件
        if yolo_lines:
            output_path = os.path.join(yolo_output_dir, label_file)
            with open(output_path, 'w', encoding='utf-8') as f:
                f.writelines(yolo_lines)

if __name__ == '__main__':
    # 🚨 请根据你本地解压的 KITTI 实际路径进行修改
    KITTI_IMG_DIR = "./data/kitti/data_object_image_2/training/image_2/"
    KITTI_LBL_DIR = "./data/kitti/data_object_label_2/training/label_2/"
    YOLO_OUT_DIR = "./data/kitti/yolo_labels/"
    
    convert_kitti_to_yolo(KITTI_IMG_DIR, KITTI_LBL_DIR, YOLO_OUT_DIR)
    print("✨ KITTI 数据集全量转换 YOLO 格式完成！")