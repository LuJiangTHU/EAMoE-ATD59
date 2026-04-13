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

name_id = 36

exp_config_file = os.path.join('.', 'config', 'cfg_MoETox_ZSL_Women.py')
exp_directory = os.path.join('/root/fsas/lujiang_data/ZSL_models_on_ATD59/', 'experiments', 'cfg_MoETox_ZSL_Women_m1')


config = imp.machinery.SourceFileLoader('', exp_config_file).load_module().config
config['disp_step'] = args_opt.disp_step
config['exp_dir'] = exp_directory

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

compound_id = np.where(tar_mask_tst[:,name_id] == 1)[0]

batch_size = 20
batch_num = round(len(dataset_test)/batch_size)

Alg = MTMoE_Learning(opt=config)
Alg.load_to_gpu()
Alg.load_checkpoint(epoch='*', train=False, suffix='.best')
MTMoE_net = Alg.learners['MTMoE']
MTMoE_net.eval()

embedding = []

for i in range(batch_num):
    feature = fea_tst[i * batch_size : (i + 1) * batch_size]
    out = MTMoE_net.output_embedding(feature.cuda())  # （B,N,100）
    out = out[:,name_id,:] # (B,100)
    embedding.append(out.cpu().detach())

embedding = torch.cat(embedding, dim=0)  #(8w,100)


if (not os.path.isdir('./table_results')):
    os.mkdir('./table_results')

# save the predict result into .csv
np.savetxt("./table_results/out_embedding_ZSL_Women_m1.csv", embedding[compound_id], delimiter=",")

