import __main__
import argparse
import sys

from yacs.config import CfgNode as CN


def load_config_from_file(filename: str) -> CN:
    """ Create a yacs configuration node from a yaml file """
    cfg = CN(new_allowed=True)
    cfg.merge_from_file(filename)
    return cfg

def convert_config_to_dict(cfg_node: None, key_list=[]) -> dict:
    """ Recursively convert a Yacs config node to a dictionary

    The following function was taken from
    https://github.com/rbgirshick/yacs/issues/19
    """
    if not isinstance(cfg_node, CN):
        return cfg_node
    else:
        cfg_dict = dict(cfg_node)
        for k, v in cfg_dict.items():
            cfg_dict[k] = convert_config_to_dict(v, key_list + [k])
        return cfg_dict

def convert_config_to_flat_dict(cfg_node: None) -> dict:
    """ Recursively convert a Yacs config node to a dictionary

    The following function was taken from
    https://github.com/rbgirshick/yacs/issues/19
    """
    if not isinstance(cfg_node, CN):
        return cfg_node
    else:
        cfg_dict = dict(cfg_node)
        new_cfg_dict = {}
        for k, v in cfg_dict.items():
            v = convert_config_to_flat_dict(v)
            if isinstance(v, dict):
                for kk, vv in v.items():
                    new_cfg_dict[f"{k}.{kk}"] = vv
            else:
                new_cfg_dict[k] = v
        return new_cfg_dict
    
def split_args_and_kwargs(args_and_kwargs: list):
    args = []
    kwargs = []
    args_and_kwargs_iter = iter(args_and_kwargs)
    for arg in args_and_kwargs_iter:
        if arg.endswith(".yaml"):
            args.append(arg)
        else:
            kwargs.append(arg)
            kwargs.append(next(args_and_kwargs_iter))
    return args, kwargs
    
def get_config_from_args() -> CN:
    if len(sys.argv) < 2:
        raise ValueError(
            f"{__main__.__file__} requires at least one argument:"
            " the filename of the configuration file"
        )
    parser = argparse.ArgumentParser()
    parser.add_argument("filename")
    parser.add_argument("config_variables", default=None, nargs=argparse.REMAINDER)
    args = parser.parse_args()
    filename = args.filename
    config = load_config_from_file(filename)
    addn_filenames, kwargs = split_args_and_kwargs(args.config_variables)
    for filename in addn_filenames:
        addn_config = load_config_from_file(filename)
        config.merge_from_other_cfg(addn_config)
    config.merge_from_list(kwargs)
    return config
