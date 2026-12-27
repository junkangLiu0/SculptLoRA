import argparse
import json

from trainer import train


def main():
    cli_args = vars(setup_parser().parse_args())
    args = load_json(cli_args['config'])
    args.update(cli_args)
    train(args)


def load_json(settings_path):
    with open(settings_path) as data_file:
        param = json.load(data_file)

    return param


def parse_bool(value):
    value = value.lower()
    if value == 'true':
        return True
    if value == 'false':
        return False
    raise argparse.ArgumentTypeError('expected true or false')


def setup_parser():
    parser = argparse.ArgumentParser(
        description='Run a continual learning experiment.',
        argument_default=argparse.SUPPRESS,
    )
    parser.add_argument('--config', default='exps/sculptlora/imgr10.json',
                        help='JSON experiment settings.')
    parser.add_argument('--device', help='Comma-separated CUDA device indices.')
    parser.add_argument('--seed', type=int, nargs='+', help='One or more random seeds.')
    parser.add_argument('--ca', action=argparse.BooleanOptionalAction,
                        help='Enable or disable classifier alignment.')
    parser.add_argument('--use_visual_prototypes', type=parse_bool, metavar='{true,false}',
                        help='Enable or disable visual prototype fusion.')
    parser.add_argument('--use_pc', type=parse_bool, metavar='{true,false}',
                        help='Enable or disable polynomial compensation in SculptLoRA.')
    parser.add_argument('--prototype_alpha', type=float,
                        help='Visual prototype fusion weight.')
    parser.add_argument('--use_muon', type=parse_bool, metavar='{true,false}',
                        help='Enable or disable the Muon optimizer in SculptLoRA.')
    parser.add_argument('--use_gao', type=parse_bool, metavar='{true,false}',
                        help='Enable or disable gradient-aligned optimization.')
    parser.add_argument('--sculptlora_init', type=parse_bool, metavar='{true,false}',
                        help='Enable or disable SculptLoRA random/complement initialization.')
    parser.add_argument('--RRS', type=parse_bool, metavar='{true,false}', help='mLoRA whitening initialization.')
    parser.add_argument('--mlora_init_ridge', type=float)
    parser.add_argument('--mlora_p_init', choices=('whitened', 'mapped'))
    parser.add_argument('--mlora_basis', choices=('whitened', 'mapped'))
    parser.add_argument('--eval_interval', type=int,
                        help='Evaluate every N completed tasks during training.')
    return parser


if __name__ == '__main__':
    main()
