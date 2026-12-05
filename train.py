# -*- coding: gbk -*-
import torch
torch.backends.cudnn.enabled = False  # cuDNN 9.2 broken on this system, use native CUDA kernels

from ultralytics import YOLO,RTDETR


# model = YOLO('/home/lu_jing_yi_teacher/lu_jing_yi_teacher_files_local/yolokd/ultralytics_yolo11-main/ultralytics/cfg/models/11/yolo11n_AdaCARAFE_MPDIoU.yaml')  # Load a pretrained model (optional)
# model = RTDETR("/home/lu_jing_yi_teacher/lu_jing_yi_teacher_files_local/yolokd/ultralytics_yolo11-main/ultralytics/cfg/models/rt-detr/rtdetr-l.yaml")
model = YOLO("/home/lu_jing_yi_teacher/lu_jing_yi_teacher_files_local/yolokd/ultralytics_yolo11-main/ultralytics/cfg/models/11/yolo11n_c2f_mala_psagmlca_ciou_optimze.yaml")
# Train the model
results = model.train(
  # data='/mnt/mount_point/lu_jing_yi_teacher_files/.peng_yong_zhen/proj/yolov8_efficientViT/ultralytics-/ultralytics-8.1.0/FireB/FireB.yaml',  # dataset.yaml path
  # data='/mnt/mount_point/lu_jing_yi_teacher_files/yolokd/ultralytics_yolo11-main/data/data.yaml',  # dataset.yaml path
  # data='/mnt/mount_point/lu_jing_yi_teacher_files/yolokd/ultralytics_yolo11-main/data/final/final/data.yaml',  # dataset.yaml path
  data="/home/lu_jing_yi_teacher/lu_jing_yi_teacher_files_local/yolokd/ultralytics_yolo11-main/data/oversample811/data.yaml",
  # data='/mnt/mount_point/lu_jing_yi_teacher_files/yolokd/ultralytics_yolo11-main/data/visdrone2019/visdrone2019.yaml',
  # data='/home/lu_jing_yi_teacher/lu_jing_yi_teacher_files_local/yolokd/ultralytics_yolo11-main/data/kitti_augmented/data.yaml',
  epochs=300, 
  batch=16, 
  imgsz=768,
  scale=0.7,       
  mosaic=1.0,      
  mixup=0.0,       
  copy_paste=0.3,   
  degrees=10.0,     
  translate=0.2,   
  close_mosaic=20,
  device="2",
  amp=False,
  box=10, # (float) box loss gain
  cls=0.5, # (float) cls loss gain (scale with pixels)
  dfl=1.5, # (float) dfl loss gain
  hsv_h=0.03, # (float) image HSV-Hue augmentation (fraction)
  hsv_s=0.5, # (float) image HSV-Saturation augmentation (fraction)
  hsv_v=0.3, # (float) image HSV-Value augmentation (fraction)            
)
