import argparse
import logging
import os
import random
import sys

import numpy as np
import torch
import torch.backends.cudnn as cudnn
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import get_config
from datasets.dataset_custom import CustomDataset
from networks.vision_transformer import SwinUnet as ViT_seg

parser = argparse.ArgumentParser()
parser.add_argument('--root_path', type=str,
                    default='./dataset', help='root dir for data')
parser.add_argument('--dataset', type=str,
                    default='custom', help='experiment_name')
parser.add_argument('--num_classes', type=int,
                    default=1, help='output channel of network')
parser.add_argument('--output_dir', type=str, default='./model_out/custom', help='output dir')
parser.add_argument('--max_epochs', type=int, default=150, help='maximum epoch number to train')
parser.add_argument('--batch_size', type=int, default=8, help='batch_size per gpu')
parser.add_argument('--img_size', type=int, default=256, help='input patch size of network input')
parser.add_argument('--deterministic', type=int, default=1, help='whether use deterministic training')
parser.add_argument('--base_lr', type=float, default=0.01, help='learning rate')
parser.add_argument('--seed', type=int, default=1234, help='random seed')
parser.add_argument('--cfg', type=str, default='configs/swin_tiny_patch4_window8_256_custom.yaml', metavar="FILE", help='path to config file')
parser.add_argument(
    "--opts",
    help="Modify config options by adding 'KEY VALUE' pairs. ",
    default=None,
    nargs='+',
)
parser.add_argument('--zip', action='store_true', help='use zipped dataset instead of folder dataset')
parser.add_argument('--cache-mode', type=str, default='part', choices=['no', 'full', 'part'],
                    help='no: no cache, '
                         'full: cache all data, '
                         'part: sharding the dataset into nonoverlapping pieces and only cache one piece')
parser.add_argument('--resume', help='resume from checkpoint')
parser.add_argument('--accumulation-steps', type=int, help="gradient accumulation steps")
parser.add_argument('--use-checkpoint', action='store_true',
                    help="whether to use gradient checkpointing to save memory")
parser.add_argument('--amp-opt-level', type=str, default='O1', choices=['O0', 'O1', 'O2'],
                    help='mixed precision opt level, if O0, no amp is used')
parser.add_argument('--tag', help='tag of experiment')
parser.add_argument('--eval', action='store_true', help='Perform evaluation only')
parser.add_argument('--throughput', action='store_true', help='Test throughput only')
parser.add_argument("--num_workers", default=8, type=int)

args = parser.parse_args()
config = get_config(args)


def inference(args, model):
    db_test = CustomDataset(base_dir=args.root_path, split="val", output_size=[args.img_size, args.img_size])
    testloader = DataLoader(db_test, batch_size=1, shuffle=False, num_workers=1)
    logging.info("{} test iterations".format(len(testloader)))
    model.eval()

    mse_total = 0.0
    mae_total = 0.0
    count = 0

    with torch.no_grad():
        for i_batch, sampled_batch in tqdm(enumerate(testloader)):
            image = sampled_batch['image'].cuda()
            label = sampled_batch['label'].cuda()

            output = model(image)

            pred_np = output.cpu().numpy().flatten()
            label_np = label.cpu().numpy().flatten()

            mse = np.mean((pred_np - label_np) ** 2)
            mae = np.mean(np.abs(pred_np - label_np))
            mse_total += mse
            mae_total += mae
            count += 1

    avg_mse = mse_total / count
    avg_mae = mae_total / count
    avg_rmse = np.sqrt(avg_mse)

    logging.info('Test Results: MSE=%.6f, RMSE=%.6f, MAE=%.6f' % (avg_mse, avg_rmse, avg_mae))
    return avg_mse


if __name__ == "__main__":
    if not args.deterministic:
        cudnn.benchmark = True
        cudnn.deterministic = False
    else:
        cudnn.benchmark = False
        cudnn.deterministic = True
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)

    net = ViT_seg(config, img_size=args.img_size, num_classes=args.num_classes).cuda()

    snapshot = os.path.join(args.output_dir, 'best_model.pth')
    if not os.path.exists(snapshot):
        snapshot = os.path.join(args.output_dir, 'last_model.pth')
    msg = net.load_state_dict(torch.load(snapshot))
    print("Loaded model:", msg)

    log_folder = './test_log'
    os.makedirs(log_folder, exist_ok=True)
    logging.basicConfig(filename=os.path.join(log_folder, 'test_log.txt'), level=logging.INFO,
                        format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S')
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))

    inference(args, net)
