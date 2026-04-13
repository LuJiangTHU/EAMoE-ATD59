import argparse
import importlib as imp
import csv
import numpy as np

from utils import *
from MTMoE_Learning import MTMoE_Learning

df = pd.read_csv('./data/dataset.txt')
endpoint_name_list = list(df.columns.values[2:])

parser = argparse.ArgumentParser()
parser.add_argument('--num_workers', type=int, default=2,
                    help='number of data loading workers')
parser.add_argument('--disp_step', type=int, default=200, help='display step during training')
args_opt = parser.parse_args()

times = 3

exp_config_file = os.path.join('.', 'config', 'cfg_MoETox_ZSL_Women.py')
exp_directory = [os.path.join('/root/fsas/lujiang_data/ZSL_models_on_ATD59/',
                              'experiments',
                              'cfg_MoETox_ZSL_Women_m{0}'.format(i)) for i in range(times)]

pred = []

for i in range(0, times):  # 3 kinds of different training models

    config = imp.machinery.SourceFileLoader('', exp_config_file).load_module().config
    config['disp_step'] = args_opt.disp_step
    config['exp_dir'] = exp_directory[i]

    feature_name = config['feature_name']
    print('This experiment select molecular feature {0}'.format(feature_name))

    # Set the train and test datasets, and their corresponding data loaders
    data_test_opt = config['data_test_opt']
    test_fold_file = config['test_fold_file']

    dataset_test = ToxicityDataset(phase='test',
                                   dataset_file=test_fold_file,
                                   feature_name=feature_name)


    fea_tst = dataset_test[0:][0]
    tar_tst = dataset_test[0:][1]
    tar_mask_tst = dataset_test[0:][2]

    batch_size = 20
    batch_num = round(len(dataset_test)/batch_size)

    Alg = MTMoE_Learning(opt=config)
    Alg.load_to_gpu()
    Alg.load_checkpoint(epoch='*', train=False, suffix='.best')
    MTMoE_net = Alg.learners['MTMoE']
    MTMoE_net.eval()

    prediction = []

    for i in range(batch_num):
        feature = fea_tst[i * batch_size:(i + 1) * batch_size]
        out = MTMoE_net(feature.cuda())
        prediction.append(out.cpu().detach())

    prediction = torch.cat(prediction, dim=0)

    pred.append(prediction)


avg_pred = torch.stack(pred).mean(0)
tar_tst = tar_tst[0:len(avg_pred)]
tar_mask_tst = tar_mask_tst[0:len(avg_pred)]


RMSE, RMSE_avg = calculate_RMSE(pred=avg_pred, target=tar_tst, target_mask=tar_mask_tst)
R2, R2_avg = calculate_R2(pred=avg_pred, target=tar_tst, target_mask=tar_mask_tst)


if (not os.path.isdir('./table_results')):
    os.mkdir('./table_results')

# save the predict result into .csv
np.savetxt("./table_results/pred_ZSL_women.csv", avg_pred, delimiter=",")
# np.savetxt("./table_results/targ_ZSL_women.csv", tar_tst, delimiter=",")
# np.savetxt("./table_results/flag_ZSL_women.csv", tar_mask_tst, delimiter=",")
