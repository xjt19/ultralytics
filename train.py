if __name__ == "__main__":
    from ultralytics import RTDETR
    import warnings
    warnings.filterwarnings('ignore')

    #model = RTDETR(r"ultralytics/cfg/models/rt-detr/rtdetr-resnet18.yaml")
    #model = RTDETR(r"ultralytics/cfg/models/rt-detr/rtdetr-mobilenetv1.yaml")
    #model = RTDETR(r"ultralytics/cfg/models/rt-detr/rtdetr-mobilenetv2.yaml")
    #model = RTDETR(r"ultralytics/cfg/models/rt-detr/rtdetr-mobilenetv3.yaml")
    #model = RTDETR(r"ultralytics/cfg/models/rt-detr/rtdetr-ghostnetv1.yaml")
    model = RTDETR(r"ultralytics/cfg/models/rt-detr/rtdetr-ghostnetv2.yaml")
    #model = RTDETR('runs/detect/sampled_coco_MobileNetV1_24epochs/train/weights/last.pt')
    model.train(data = 'data/FDDB/datasets/datasets.yaml',
                epochs = 72,
                imgsz = 640,
                batch = 4,
                workers = 4,
                device = 0,
                project = 'runs/detect/FDDB_GhostNetV2_72epochs',
                name = 'train',
                optimizer = 'AdamW',
                lr0 = 0.0001,
                lrf = 1,
                momentum = 0.9,
                weight_decay = 0.0001,
                resume = True,
                amp = False)