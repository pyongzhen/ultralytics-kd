#-*- coding: gbk -*-
import warnings
warnings.filterwarnings('ignore')
import argparse, yaml, copy
from ultralytics.models.yolo.detect.distill import DetectionDistiller

if __name__ == '__main__':
    param_dict = {
        # student
        'model': './ultralytics/cfg/models/11/yolo11n.yaml',
        # 'model': './ultralytics/cfg/models/11/yaml/yolo11n_CARAFE_DetectDRM_MPDIoU.yaml',
        # 'data':'/mnt/mount_point/lu_jing_yi_teacher_files/.peng_yong_zhen/proj/yolov8_efficientViT/ultralytics-/ultralytics-8.1.0/FireB/FireB.yaml',
        'data':'./data/oversample811/data.yaml',
        'imgsz': 640,
        'epochs': 300,
        'batch': 16,
        'workers': 8,
        'cache': True,
        'optimizer': 'SGD',
        'device': '1',
        'close_mosaic': 20,
        'amp': False, # 如果蒸馏损失为nan，请把amp设置为False
        'project':'runs/distill',
        'name':'exp',
        
        # teacher
        # 'teacher_weights': '/mnt/mount_point/lu_jing_yi_teacher_files/yolokd/ultralytics_yolo11-main/runs/detect/train138/weights/best.pt',
        # 'teacher_weights': '/mnt/mount_point/lu_jing_yi_teacher_files/yolokd/ultralytics_yolo11-main/runs/detect/train9/weights/best.pt',  # YOLO11n
        # 'teacher_weights': '/mnt/mount_point/lu_jing_yi_teacher_files/yolokd/ultralytics_yolo11-main/runs/detect/train12/weights/best.pt',  # YOLO11x
        'teacher_weights':'/home/lu_jing_yi_teacher/lu_jing_yi_teacher_files_local/yolokd/ultralytics_yolo11-main/runs/detect/train198/weights/best.pt',# DCF-YOLO
        # 'teacher_cfg': './ultralytics/cfg/models/11/yaml/yolo11n_C3k2FCA_CARAFE_DetectDRM.yaml',
        'teacher_cfg': './ultralytics/cfg/models/11/yaml/yolo11n_CARAFE_DetectDRM_MPDIoU.yaml',
        # 'teacher_cfg': './ultralytics/cfg/models/11/yolo11x.yaml',
        # 'teacher_cfg': './ultralytics/cfg/models/11/yolo11n.yaml',
        # 'kd_loss_type': 'logical',
        "kd_loss_type": 'logical',
        'kd_loss_decay': 'constant',
        
        'logical_loss_type': 'BCKD',
        'logical_loss_ratio': 0.5,
        
        'teacher_kd_layers': '16,19,22',
        'student_kd_layers': '16,19,22',
        'feature_loss_type': 'mgd',
        'feature_loss_ratio': 0.5,
    }
    
    model = DetectionDistiller(overrides=param_dict)
    model.distill()