import os
import sys

root = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("YOLO_CONFIG_DIR", os.path.join(root, "tmp", "ultralytics"))
os.environ.setdefault("YOLO_NUM_THREADS", "1")
src_path = os.path.join(root, "src")
if src_path not in sys.path:
    sys.path.insert(0, src_path)

from ultralytics import YOLO
import torch
from src.utils.yolo.attention import add_attention
## 配置step1路径
yaml_path = os.path.join(root, "./data/bdd100k/data.yaml")
pretrained_model_path = os.path.join(root, "yolo11n.pt")

## 配置step2路径
step1_train_model_path = os.path.join(root, 'runs/detect/train/weights/best.pt')
step2_constraint_train_model_path = os.path.join(root, "runs/detect/Constraint")

## 配置step3路径
pruning_rate = 0.8
step3_prune_before_model_path = os.path.join(step2_constraint_train_model_path, "weights/last.pt")
step3_prune_after_model_path = os.path.join(step2_constraint_train_model_path, "weights/prune.pt")

## 配置step4路径
step4_finetune_model_path = os.path.join(root, "runs/detect/finetune")

## 配置step5路径
step5_teacher_model_path = step1_train_model_path
step5_student_model_path = os.path.join(step4_finetune_model_path, 'weights/best.pt')
step5_output_model_path = os.path.join(root, "runs/detect/student+ECA")

## 命令行参数配置
import argparse
parser = argparse.ArgumentParser(description="YOLOv11 Training Pipeline")
args = parser.parse_args()

# 粗略训练
def step1_train():
    model = YOLO(pretrained_model_path)
    model.train(data=yaml_path, device="0", imgsz=640, epochs=50, batch=128, workers=0, save_period=1)  # train the model

# 约束训练，通过添加正则化项或其他约束来引导模型学习更稀疏的特征表示，从而为后续的剪枝步骤做好准备
def step2_constraint_train():
    model = YOLO(step1_train_model_path)
    model.train(data=yaml_path, device="0", imgsz=640, epochs=50, batch=128, amp=False, workers=0, save_period=1, name=step2_constraint_train_model_path)  # train the model

# 剪枝，使用剪枝算法对训练好的模型进行剪枝，去掉不重要的权重或通道，从而减少模型的大小和计算量
def step3_pruning():
    # from src.utils.yolo.seg_pruning import do_pruning  use for seg
    from src.utils.yolo.det_pruning import do_pruning  # use for det
    do_pruning(step3_prune_before_model_path, step3_prune_after_model_path, pruning_rate, data_path=yaml_path)

# 微调，使用剪枝后的模型进行微调训练，以恢复剪枝过程中可能损失的性能，并进一步提升模型的准确性
def step4_finetune():
    model = YOLO(step3_prune_after_model_path)  # load a pretrained model (recommended for training)
    for param in model.parameters():
        param.requires_grad = True
    model.train(data=yaml_path, device="0", imgsz=640, epochs=200, batch=128, workers=0, name=step4_finetune_model_path)  # train the model

# 蒸馏，通过知识蒸馏的方法，将训练好的教师模型的知识传递给学生模型，从而提升学生模型的性能和泛化能力
def step5_distillation():
    layers = ["6", "8", "13", "16", "19", "22"]
    model_t = YOLO(step5_teacher_model_path)  # the teacher model
    model_s = YOLO(step5_student_model_path)
    model_s = add_attention(model_s)
    model_s.train(data=yaml_path, Distillation=model_t.model, loss_type='mgd', layers=layers, amp=False, imgsz=1280,
                  epochs=300,
                  batch=16, device="0", workers=20, lr0=0.001, name=step5_output_model_path)
   

if __name__ == '__main__':
    # step1_train()
    # step2_constraint_train()
    # step3_pruning() 
    # step4_finetune()
    step5_distillation()
