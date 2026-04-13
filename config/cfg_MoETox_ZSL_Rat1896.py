config = {

    'seed':[20240625,20240624,20240201,20230630,1230630,20300630,20240622,202419,2028,20280101],
    'train_fold_file': 'train_fold.txt',
    'test_fold_file': 'test_fold.txt',

    'feature_name': 'Avalon',


    'max_num_epochs': 60,

    'data_train_opt': {
        'batch_size': 64,
        'epoch_size': 100
    },

    'data_test_opt': {
        'batch_size': 512,
        'epoch_size': 1
    },

    'learners': {

        'MTMoE': {
            'def_file': './models/MTMoE.py',
            'pretrained': None,

            'opt': {
                'compound_input_dim': 1024,
                'endpoint_embedding_dim': 256,
                'output_dim': [360, 180, 100],
                'num_layers': 3,
                'num_experts': [8, 16, 24],
                'num_endpoints': 59,
                'dropout_rate': 0.1

            },

            'optim_params': {
                'optim_type': 'sgd',
                'lr': 0.01,
                'momentum': 0.9,
                'weight_decay': 5e-4,
                'nesterov': True,
                'LUT_lr': [(20, 0.001), (40, 0.0006), (50, 0.00012), (60, 0.000024),
                           (70, 0.000012), (80, 0.000001), (100, 0.0000001), (120, 0.00000001)]

            }

        }

    }
}