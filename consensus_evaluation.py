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

num_fold = 1
times = 3

R2_5CV_list = []
R2_avg_5CV_list = []

RMSE_5CV_list = []
RMSE_avg_5CV_list = []

for fold in range(0, num_fold):

    endname = 'Women'
    exp_config_file = os.path.join('.', 'config', f'cfg_MoETox_ZSL_{endname}.py')
    # exp_directory = [os.path.join('/root/fsas/lujiang_data/ZSL_models_on_ATD59/',
    #                               'experiments',
    #                               f'cfg_MoETox_ZSL_{endname}_m{i}') for i in range(times)]
    exp_directory = [os.path.join(
                                  './experiments',
                                  f'cfg_MoETox_ZSL_{endname}_m{i}') for i in range(times)]

    pred = []
    R2_times = []
    RMSE_times =[]
    name_id = 36
    for i in range(0, times):  # 10 kinds of different training models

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

        Dataloader_test = ToxicityDataloader(
            dataset=dataset_test,
            batch_size=data_test_opt['batch_size'],
            num_workers=args_opt.num_workers,
            epoch_size=data_test_opt['epoch_size']
        )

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

        # compute ZSL performance of each model
        tar_tst = tar_tst[0:len(prediction)]
        tar_mask_tst = tar_mask_tst[0:len(prediction)]
        RMSE, _ = calculate_RMSE(pred=prediction, target=tar_tst, target_mask=tar_mask_tst)
        R2, _ = calculate_R2(pred=prediction, target=tar_tst, target_mask=tar_mask_tst)
        R2_times = R2_times + [R2[name_id].data.cpu().numpy()]
        RMSE_times = RMSE_times + [RMSE[name_id].data.cpu().numpy()]


        pred.append(prediction)


    avg_pred = torch.stack(pred).mean(0)

    tar_tst = tar_tst[0:len(avg_pred)]
    tar_mask_tst = tar_mask_tst[0:len(avg_pred)]
    RMSE, RMSE_avg = calculate_RMSE(pred=avg_pred, target=tar_tst, target_mask=tar_mask_tst)
    R2, R2_avg = calculate_R2(pred=avg_pred, target=tar_tst, target_mask=tar_mask_tst)

    RMSE_5CV_list.append(RMSE)
    RMSE_avg_5CV_list.append(RMSE_avg)

    R2_5CV_list.append(R2)
    R2_avg_5CV_list.append(R2_avg)


    if (not os.path.isdir('./table_results')):
        os.mkdir('./table_results')
    with open('./table_results/output_times.csv', 'w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow([np.round(value, 4) for value in R2_times])
        writer.writerow([np.round(value, 4) for value in RMSE_times])


    print('R2_ZSL:', R2[name_id])
    print('R2_avg:', R2_avg)
    print('RMSE_ZSL:', RMSE[name_id])
    print('RMSE_avg:', RMSE_avg)
