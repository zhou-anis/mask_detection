import torch
from torchvision.models import EfficientNet_V2_S_Weights
# zhzhzhzhhzhz


class Configuration:
    # model_weights
    weights = EfficientNet_V2_S_Weights.DEFAULT

    # dataset
    data_dir = "./dataset"

    label_dict = {'with_mask': 0, 'without_mask': 1}

    train_ratio = 0.9

    batch_size = 8

    # training
    epochs = 20

    lr = 1e-4

    early_stop_patience = 5

    # optimizer
    weight_decay = 1e-4

    # scheduler
    scheduler_patience = 2

    scheduler_factor = 0.3

    # save
    save_path = "./mask_efficientnet_v2.pth"

    # random seed
    seed = 42

    # device
    device = torch.device(
        "cuda:0" if torch.cuda.is_available() else "cpu"
    )

    #tensorboard
    logs_path = "efficientnetv2_logs"









