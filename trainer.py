import os
import os.path
import sys
import logging
import copy
import time
import torch
import numpy as np
from utils.evaluation_schedule import should_evaluate_task
from utils import factory
from utils.data_manager import DataManager
from utils.toolkit import count_parameters


def train(args):
    args.setdefault('use_gao', args.get('use_flat', False))
    seed_list = copy.deepcopy(args['seed'])
    device = copy.deepcopy(args['device'])
    device = device.split(',')

    for seed in seed_list:
        args['seed'] = seed
        args['device'] = device
        _train(args)

def _train(args):

    if args["ca"]:
        prefix_head = "ca"
    else:
        prefix_head = "standard_head"

    prefix_lora = args["prefix"]
    if prefix_lora != "":
        prefix_lora += "_"

    if args["use_gao"]:
        prefix_lora += ("rho=" + str(args["rho"]) + "_")

    model_name = args['model_name'].lower()
    is_splora = model_name in ('splora', 'moesplora', 'splora_ablation')
    is_sculptlora = model_name.replace('-', '').replace('_', '') in ('sculptlora', 'sculptlora')
    is_kplora_family = model_name in ('kplora', 'kplora_novel')
    if is_splora or is_kplora_family or is_sculptlora:
        prefix_lora += model_name
    elif not args["use_slora"] and not args["use_plora"]:
        prefix_lora += 'seq_lora'
    else:
        if args["use_slora"] and not args["use_plora"]:
            prefix_lora += "slora"
        elif not args["use_slora"] and args["use_plora"]:
            prefix_lora += "plora"
        else:
            prefix_lora += "slora+plora"

    prefix_lora +=\
        "_mg=" + str(args["merge_gamma"]) +\
        "_sg=" + str(args["slora_gamma"]) +\
        "_pg=" + str(args["plora_gamma"])

    logdir = 'logs/{}/{}_tasks/{}/{}'.format(args['dataset'], args['total_sessions'], prefix_head, prefix_lora)
    args['logdir'] = logdir
    print(logdir)
    if not os.path.exists(logdir):
        os.makedirs(logdir)
    if is_splora:
        logname = '{seed}_rank-{rank}_{model_name}_{optim}-{lrate}'.format(**args)
    else:
        logname = '{}_slora:{}_plora:{}_rank:{}_{}_{}_{}-{}'.format(args['seed'], args["use_slora"], args["use_plora"], args['rank'], args.get("lora_type", "qkv"), args['model_name'], args['optim'], args['lrate'])
    logfilename = os.path.join(logdir, logname)
    logging.basicConfig(
        level=logging.INFO,
        force=True,
        format='%(asctime)s [%(filename)s] => %(message)s',
        handlers=[
            logging.FileHandler(filename=logfilename + '.log'),
            logging.StreamHandler(sys.stdout)
        ]
    )
    print(logfilename)
    _set_random(args)
    _set_device(args)
    print_args(args)
    data_manager = DataManager(
        args['dataset'], 
        args['shuffle'], 
        args['seed'], 
        args['init_cls'], 
        args['increment'], 
        args
    )
    if is_splora or is_kplora_family:
        if args['total_sessions'] != data_manager.nb_tasks:
            raise ValueError(
                f"SP-LoRA config declares {args['total_sessions']} tasks, "
                f"but the dataset split has {data_manager.nb_tasks} tasks"
            )
        args['task_sizes'] = [data_manager.get_task_size(i) for i in range(data_manager.nb_tasks)]
    baseline = args.get('baseline_top1', args.get('moe_baseline_top1'))
    if baseline is not None and len(baseline) != data_manager.nb_tasks:
        raise ValueError('Early-stop baseline must have one Top-1 value per task')
    model = factory.get_model(args['model_name'], args)


    cnn_curve, cnn_curve_with_task, nme_curve, cnn_curve_task = {'top1': []}, {'top1': []}, {'top1': []}, {'top1': []}
    for task_id in range(data_manager.nb_tasks):
        logging.info('All params: {}'.format(count_parameters(model._network)))
        time_start = time.time()
        model.incremental_train(data_manager)
        time_end = time.time()
        logging.info('Time:{}'.format(time_end - time_start))
        time_start = time.time()
        if model_name == 'kplora_novel' and not should_evaluate_task(
                task_id + 1, data_manager.nb_tasks, args.get('eval_interval', 1)):
            model.after_task()
            continue
        cnn_accy, cnn_accy_with_task, nme_accy, cnn_accy_task = model.eval_task()
        time_end = time.time()
        logging.info('Time:{}'.format(time_end - time_start))
        # raise Exception
        model.after_task()

        logging.info('CNN: {}'.format(cnn_accy['grouped']))
        cnn_curve['top1'].append(cnn_accy['top1'])
        cnn_curve_with_task['top1'].append(cnn_accy_with_task['top1'])
        cnn_curve_task['top1'].append(cnn_accy_task)
        logging.info('CNN top1 curve: {}'.format(cnn_curve['top1']))
        logging.info('CNN top1 with task curve: {}'.format(cnn_curve_with_task['top1']))
        logging.info('CNN top1 task curve: {}'.format(cnn_curve_task['top1']))

        if task_id > 0:
            diagonal = np.diag(model.acc_matrix)
            forgetting = np.mean((np.max(model.acc_matrix, axis=1) -
                                model.acc_matrix[:, task_id])[:task_id])
            backward = np.mean((model.acc_matrix[:, task_id] - diagonal)[:task_id])

            result_str = "Forgetting: {:.4f}\tBackward: {:.4f}".format(forgetting, backward)
            logging.info(result_str)

        if baseline is not None and 4 <= task_id + 1 < data_manager.nb_tasks:
            gap = float(baseline[task_id]) - float(cnn_accy['top1'])
            if round(gap, 8) >= 1.0:
                marker = 'MOE_EARLY_STOP' if model_name == 'moesplora' else 'SPLORA_EARLY_STOP'
                logging.info('%s task=%d baseline=%.2f top1=%.2f gap_pp=%.2f',
                             marker, task_id + 1, baseline[task_id], cnn_accy['top1'], gap)
                break

    logging.info('Accuracy Matrix: \n {}'.format(model.acc_matrix.T.round(2)))
    logging.info('Average Accuracy: {}'.format(np.mean(cnn_curve['top1'])))
    logging.info('Last Accuracy: {}'.format(cnn_curve['top1'][-1]))

def _set_device(args):
    device_type = args['device']
    gpus = []

    for device in device_type:
        if device_type == -1:
            device = torch.device('cpu')
        else:
            device = torch.device('cuda:{}'.format(device))

        gpus.append(device)

    args['device'] = gpus


def _set_random(args):
    torch.manual_seed(args['seed'])
    torch.cuda.manual_seed(args['seed'])
    torch.cuda.manual_seed_all(args['seed'])
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def print_args(args):
    for key, value in args.items():
        logging.info('{}: {}'.format(key, value))

